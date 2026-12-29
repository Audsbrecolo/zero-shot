"""Sequential, paired run. Ground truth is opened only in the evaluation function."""
import csv
import fcntl
import io
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED

from science_image import checkpoints as ck
from science_image.decision.v9 import ARMS
from science_image.recovery import InvalidReply
from v9_default import DEFAULT

ROOT = Path(__file__).resolve().parent
MODE = os.getenv("V9_MODE", DEFAULT)
ACTIVE = ARMS if MODE == "all" else (MODE,)
OUT = ROOT / "results/v9" / MODE
SMOKE = "scifig125/022.png"


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def path(row, arm):
    return OUT / arm / "reports" / (row["file"] + ".json")


def validate(row, arm, report):
    verdict = report["verdict"]
    if (report["arm"] != arm or report["image"]["sha256"] != row["sha256"]
            or verdict["label"] not in ("real", "ai_generated") or not verdict["evidence_ids"]
            or report["binary_comparison"]["basis"] != "primary"
            or report["binary_comparison"]["label"] != verdict["label"]
            or report["decision"]["policy"] != "v9-1"
            or report["image"]["routing"]["mode"] != {"9.0":"tools","9.1":"fixed"}.get(arm,"dynamic")
            or (arm != "9.3" and report["decision"]["counterfactual"])
            or (arm != "9.0" and not report["decision"]["investigation"]["reports"])
            or (arm == "9.0" and report["calls"])):
        raise ValueError("报告校验失败 " + arm + " " + row["file"])


class Tools:
    model = backend = "tools"
    def ask(self, *args, **kwargs):
        raise AssertionError("工具对照禁止调用语言模型")


class Shared(ck.Checkpoints):
    # Inputs and validated calls share their original parent chain. Decisions
    # and final reports always use separate destinations for each arm.
    def complete(self, report):
        pass

    def commit(self, name, **data):
        if name != "decision":
            super().commit(name, **data)


def investigate(row, image_path, config, model, arm):
    from science_image.pipeline import run
    from science_image.views import ImageViews
    from science_image.decision import DecisionOptions
    views = ImageViews(image_path, profile="paper")
    if views.info["sha256"] != row["sha256"]:
        raise ValueError("输入校验失败")
    cp = Shared(OUT / "checkpoints", row["sha256"], config)
    report = run(views, Tools() if arm == "9.0" else model,
                 progress=lambda s: print(" ", s), binary=True, feedback_rounds=2,
                 policy="render_four", decision_options=DecisionOptions(), checkpoint=cp,
                 v9_arm=arm)
    report["arm"] = arm
    report["config_hash"] = ck.digest(config)
    validate(row, arm, report)
    return report


def measures(rows):
    tp, tn, fp, fn = [sum((r["truth"] != "real") == actual and
                          (r["prediction"] != "real") == pred for r in rows)
                      for actual, pred in [(1, 1), (0, 0), (0, 1), (1, 0)]]
    def ratio(n, d):
        return round(n / d, 6) if d else None
    return dict(n=len(rows), TP=tp, TN=tn, FP=fp, FN=fn,
                accuracy=ratio(tp+tn, len(rows)), recall=ratio(tp, tp+fn),
                precision=ratio(tp, tp+fp), F1=ratio(2*tp, 2*tp+fp+fn),
                FPR=ratio(fp, fp+tn), specificity=ratio(tn, tn+fp),
                balanced_accuracy=round((tp/(tp+fn)+tn/(tn+fp))/2, 6)
                if tp+fn and tn+fp else None,
                weak=sum(r["basis"].startswith("weak_") for r in rows),
                trials=sum(r["trials"] for r in rows), experts=sum(r["experts"] for r in rows),
                partial_ai_n=sum(r["truth"]=="partial_ai" for r in rows),
                partial_ai_recall=ratio(sum(r["truth"]=="partial_ai" and r["correct"] for r in rows),
                                        sum(r["truth"]=="partial_ai" for r in rows)))


def csv_text(rows, columns):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return "\ufeff" + buf.getvalue()


def evaluate(rows, pack=False):
    truth = {}
    for dataset in ("scifig125", "aegis120"):
        with (ROOT / "experiments/rtx3090" / (dataset+".csv")).open(encoding="utf-8-sig") as f:
            for item in csv.DictReader(f):
                if item["truth"] not in ("real", "ai_generated", "partial_ai"):
                    raise ValueError("未知标签")
                truth[dataset, item["sha256"]] = item["truth"]
    config = read(OUT / "config.json")
    found = {arm: {} for arm in ACTIVE}
    reports, detail = [], []
    for row in rows:
        name = row["file"]
        dataset = name.split("/")[0]
        match = {}
        for arm in ACTIVE:
            file = path(row, arm)
            if not file.is_file():
                continue
            doc = read(file)
            validate(row, arm, doc)
            if doc["config_hash"] != ck.digest(config):
                raise ValueError("配置不一致 " + name)
            def same(field, value):
                if match.setdefault(field, value) != value:
                    raise ValueError(f"{name} {field} 配对输入不一致")
            same("numeric", sorted((e["origin_fact"], e["numeric"]["score"])
                                   for e in doc["candidates"] if e.get("numeric", {}).get("score")))
            same("facts", doc["decision"]["facts"])
            same("samples", doc["decision"]["samples"])
            if arm in ("9.2", "9.3"):
                same("investigation", doc["decision"]["investigation"])
            label = truth[dataset, row["sha256"]]
            pred = doc["verdict"]["label"]
            record = dict(file=name, arm=arm, truth=label, prediction=pred,
                          correct=int((label == "real") == (pred == "real")),
                          basis=doc["decision"]["outcome"], score=doc["decision"].get("score"),
                          evidence=" ".join(doc["verdict"]["evidence_ids"]),
                          reason=doc["verdict"]["explanation"],
                          experts=len(doc["decision"]["investigation"]["reports"]),
                          trials=len(doc["decision"]["counterfactual"]),
                          roles=" ".join(doc["image"]["routing"]["roles"]),
                          measured_seconds=doc["seconds"])
            found[arm][name] = record
            detail.append(record)
            reports.append(file)
    common = set.intersection(*(set(v) for v in found.values()))
    summary = dict(expected=len(rows), paired=len(common), arms={}, changes={})
    table = []
    for arm, records in found.items():
        results = {"pending": len(rows)-len(records)}
        for group, prefix in [("overall", ""), ("scifig125", "scifig125/"), ("aegis120", "aegis120/")]:
            for mode in ("available", "paired"):
                data = [v for k,v in records.items() if k.startswith(prefix) and (mode == "available" or k in common)]
                scores = measures(data)
                results[group+"_"+mode] = scores
                table.append(dict(arm=arm, dataset=group, scope=mode, **scores))
        summary["arms"][arm] = results
        s = results["overall_paired"]
        print(f'V{arm} 完成 {len(records)}/{len(rows)}  共同样本 {len(common)}  Acc {s["accuracy"]}  Recall {s["recall"]}  FN {s["FN"]}  FP {s["FP"]}')
    for a, b in itertools.combinations(ACTIVE, 2):
        changes = dict(FN_to_TP=0, TP_to_FN=0, FP_to_TN=0, TN_to_FP=0)
        for name in common:
            x, y = found[a][name], found[b][name]
            if x["prediction"] == y["prediction"]:
                continue
            if x["truth"] == "real":
                changes["TN_to_FP" if x["correct"] else "FP_to_TN"] += 1
            else:
                changes["TP_to_FN" if x["correct"] else "FN_to_TP"] += 1
        summary["changes"][a+"->"+b] = changes
    if "9.2->9.3" in summary["changes"]:
        print("反事实验证前后", summary["changes"]["9.2->9.3"])
    if pack:
        from v9_preview import preview
        html = preview(summary, detail)
        with ck.atomic_text(OUT / "comparison.html") as f:
            f.write(html)
        dest = OUT / f"V9-{MODE}-{len(common)}-paired.zip"
        temp = dest.with_suffix(".part")
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
            z.writestr("comparison.html", html)
            z.writestr("summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
            z.writestr("metrics.csv", csv_text(table, list(table[0])))
            z.writestr("predictions.csv", csv_text(detail, ["file","arm","truth","prediction","correct","basis","score","evidence","reason","experts","trials","roles","measured_seconds"]))
            z.write(OUT / "config.json", "config.json")
            for report in reports:
                z.write(report, report.relative_to(OUT))
        temp.replace(dest)
        print("结果包", dest)
    return summary


def lock(name):
    f = (OUT / name).open("a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def export(rows, pack):
    guard = lock("export.lock")
    if guard is None:
        raise SystemExit("已有导出任务，请稍后查看")
    with guard:
        return evaluate(rows, pack)


def setup(rows):
    import v7_investigate as q
    from science_image.ocr_status import identity
    if identity()["status"] != "ready":
        raise RuntimeError("请检查 tesseract 与 eng.traineddata")
    base = q.v7.inputs()
    for row in rows:
        q.v7.verify(q.v7.image_path(base, row), row)
    config = dict(arms=list(ACTIVE), code=ck.code_hash(), runner=q.digest(Path(__file__)),
                  manifest=ck.digest(rows), ocr=ck.digest(identity()),
                  route="image_only", max_trials=2, counterfactual=["9.3"])
    if MODE != "9.0":
        settings = q.configuration(rows, {})
        for k in ("model", "model_config", "shards", "runner"):
            config["qwen_"+k] = settings[k]
    conf = OUT / "config.json"
    if conf.exists() and read(conf) != config:
        raise RuntimeError("配置已变动，请先归档旧目录 " + str(OUT))
    ck.save_report(config, conf)
    print("输入校验通过", len(rows), "张", "版本", ACTIVE)
    return q, base, config


def worker(rows, smoke):
    q, base, config = setup(rows)
    model = None
    failed = []
    # Alternate corpora so a partial export covers both early.
    by_set = [[r for r in rows if r["file"].startswith(d+"/")] for d in ("scifig125","aegis120")]
    ordered = [r for batch in itertools.zip_longest(*by_set) for r in batch if r]
    assert len(ordered) == len(rows)
    for i, row in enumerate(ordered, 1):
        if smoke and row["file"] != SMOKE:
            continue
        for arm in ACTIVE:
            target = path(row, arm)
            if target.exists():
                report = read(target)
                validate(row, arm, report)
                if report["config_hash"] != ck.digest(config):
                    raise ValueError("配置已改变")
                continue
            print(f'[{i}/{len(rows)}] V{arm} {row["file"]}', flush=True)
            if arm != "9.0" and model is None:
                model = q.LocalModel(str(q.v7.MODEL))
            try:
                report = investigate(row, q.v7.image_path(base, row), config, model, arm)
            except InvalidReply as exc:
                print("待重试", row["file"], arm, exc)
                failed.append((row["file"], arm))
                continue
            ck.save_report(report, target)
            print("  已保存", report["verdict"]["label"], report["decision"]["outcome"])
    export(rows, not smoke)
    if failed:
        print("待重试", failed, "再次执行 go 可补跑")
        raise SystemExit(1)
    print("试跑通过" if smoke else "全部完成")


def main(action):
    if MODE not in (*ARMS, "all"):
        raise SystemExit("未知版本")
    rows = read(ROOT / "v7/inputs.json")
    OUT.mkdir(parents=True, exist_ok=True)
    guard = lock("worker.lock")
    if action == "status":
        print("运行中" if guard is None else "队列空闲", OUT)
        for arm in ACTIVE:
            print(f"V{arm}", sum(path(r, arm).is_file() for r in rows), "/", len(rows))
        if (OUT / "run.log").exists():
            subprocess.run(["tail", "-n", "8", str(OUT / "run.log")])
        return
    if action in ("summary", "pack"):
        if not (OUT / "config.json").is_file():
            raise SystemExit("还没有启动实验")
        export(rows, action == "pack")
        return
    # go passes a locked file descriptor to its child, with no race at launch.
    if guard is None and action != "worker":
        raise SystemExit("已有运行中的 V9 队列")
    if action in ("check", "go"):
        setup(rows)
        if MODE != "9.0":
            import torch
            if torch.cuda.device_count() != 1:
                raise SystemExit("请在命令末尾指定一张可用 GPU 的编号")
            print("GPU", torch.cuda.get_device_name(0))
        if action == "go":
            with (OUT / "run.log").open("a") as log:
                print(time.ctime(), "开始 / 续跑", file=log, flush=True)
                p = subprocess.Popen([sys.executable, "-u", __file__, "worker", str(guard.fileno())],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, pass_fds=(guard.fileno(),))
                print("后台队列 PID", p.pid, "日志", OUT / "run.log")
        return
    if action == "worker":
        fd = int(sys.argv[2])
        if not os.path.samestat(os.fstat(fd), (OUT/"worker.lock").stat()):
            raise RuntimeError("队列锁无效")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    elif action != "smoke":
        raise SystemExit("未知操作")
    worker(rows, action == "smoke")


if __name__ == "__main__":
    main(sys.argv[1])
