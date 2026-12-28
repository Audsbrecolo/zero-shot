"""Run the independent V7 investigator arm and a matched fixed-four control."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from science_image import checkpoints, main_agent, ocr_status
from science_image.decision import DecisionOptions
from science_image.evidence_log import save_evidence
from science_image.model import LocalModel
from science_image.pipeline import run
from science_image.views import ImageViews
from run3090 import metrics, readcsv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "v75"))
from measure import selected, v7, digest

ARM = os.environ.get("V7_ROUTE", "prepared")
if ARM not in ("prepared", "grouped", "fixed"):
    raise ValueError("V7_ROUTE 必须为 prepared、grouped 或 fixed")
JUDGE = os.environ.get("V7_JUDGE", "adaptive")
if JUDGE not in ("adaptive", "evidence"):
    raise ValueError("V7_JUDGE 须为 adaptive 或 evidence")
OUT = ROOT / "results" / ("v7_evidence" if JUDGE == "evidence" else "v7_main") / ARM
SEMANTIC = Path(os.environ.get("V7_REPORTS", v7.OUT / "reports")).expanduser().resolve()


def catalog(row):
    if ARM == "fixed":
        return {}
    source = v7.source(row)
    report = None
    if ARM == "grouped":
        report = v7.read(SEMANTIC / (row["file"] + ".json"))
        if any(c["status"] == "invalid_reply" for c in report["checks"]):
            raise ValueError("请先修复 V7 分组格式错误 " + row["file"])
    groups = selected(row, source, report)
    result = {}
    # Deterministic spatial sampling, independent of the target score and class.
    for p, _, items in groups:
        indices = (0, len(items) // 2, len(items) - 1)
        key = "P" + str(len(result) + 1)
        result[key] = dict(
            pool=p["pool"],
            kind=p["kind"],
            source=ARM,
            n=len(items),
            boxes=[items[j]["box"] for j in indices],
        )
    return result


def report_path(row):
    return OUT / "reports" / (row["file"] + ".json")


def configuration(rows, targets):
    m = v7.MODEL
    if not (m / "config.json").is_file():
        raise FileNotFoundError("请将 RENDER_MODEL 设为已有 Qwen3-VL-8B-Instruct 的完整本地目录")
    return dict(
        arm=ARM,
        version=main_agent.VERSION,
        code=checkpoints.code_hash(),
        runner=digest(Path(__file__)),
        model=checkpoints.digest(str(m)),
        model_config=digest(m / "config.json"),
        shards={f.name: f.stat().st_size for f in sorted(m.glob("*.safetensors"))},
        ocr=checkpoints.digest(ocr_status.identity()),
        manifest=checkpoints.digest(rows),
        catalog=checkpoints.digest(targets),
        purification="active",
        judge=JUDGE,
        feedback_rounds=2,
    )


def validate_report(row, report):
    if JUDGE == "evidence":
        verdict = report["verdict"]
        comparison = report["binary_comparison"]
        if (verdict["label"] not in ("real", "ai_generated") or not verdict["evidence_ids"]
                or comparison["basis"] != "primary" or comparison["label"] != verdict["label"]
                or "evidence_judge" not in report["decision"]):
            raise ValueError("不完整的证据裁决 " + row["file"])
    route = report["image"]["routing"]
    if report["image"]["sha256"] != row["sha256"] or route.get("version") != (
        None if ARM == "fixed" else main_agent.VERSION
    ):
        raise ValueError("报告与样本或版本不匹配 " + row["file"])


def investigate(row, path, targets, settings, model):
    views = ImageViews(path, profile="paper")
    if views.info["sha256"] != row["sha256"]:
        raise ValueError("图片已变化")
    cp = checkpoints.Checkpoints(OUT / "checkpoints", row["sha256"], settings)
    report = cp.completed()
    if report is None:
        report = run(
            views,
            model,
            progress=lambda s: print("  " + s, flush=True),
            binary=True,
            purify=True,
            feedback_rounds=2,
            decision_options=DecisionOptions(render_judge=JUDGE),
            policy="render_four",
            checkpoint=cp,
            main_agent=ARM != "fixed",
            main_catalog=targets,
        )
    validate_report(row, report)
    dest = report_path(row)
    save_evidence(report, dest)
    checkpoints.save_report(report, dest)
    return report


def summary(rows):
    # Labels are joined by digest only after inference.
    labels = {}
    folder = ROOT / "experiments/rtx3090"
    for name in ("scifig125", "aegis120"):
        for entry in readcsv(folder / (name + ".csv")):
            labels[(name, entry["sha256"])] = entry["truth"]
    records = []
    for row in rows:
        name = row["file"].split("/")[0]
        dest = report_path(row)
        rec = dict(
            file=row["file"],
            sha256=row["sha256"],
            dataset=name,
            truth=labels[name, row["sha256"]],
            ok=dest.exists(),
            primary="",
            binary="",
            main_calls=0,
            total_calls=0,
            visual_roles="",
            tools_only="",
            tasks="",
            followup="",
            fallback=False,
            format_degraded=False,
        )
        if JUDGE == "evidence":
            rec.update(basis="", confidence="", evidence_ids="", counter_ids="", group_gap="", review_gap="")
        if rec["ok"]:
            r = v7.read(dest)
            validate_report(row, r)
            route = r["image"]["routing"]
            steps = route.get("steps", [])
            rec.update(
                primary=r["verdict"]["label"],
                binary=r["binary_comparison"]["label"],
                main_calls=route.get("calls", 0),
                total_calls=r["calls"],
                visual_roles=" ".join(route["roles"]),
                tools_only=" ".join(route.get("tools_only", [])),
                tasks=" ".join(t["check"] + "@" + t["focus"] for s in steps for t in s["tasks"]),
                followup=steps[1]["basis"] if len(steps) > 1 else "",
                fallback=any(s["fallback"] for s in steps),
                format_degraded=r["format_degraded"],
            )
            if JUDGE == "evidence":
                j = r["decision"]["evidence_judge"]
                rec.update(basis=j["basis"], confidence=j["confidence"],
                           evidence_ids=" ".join(r["verdict"]["evidence_ids"]),
                           counter_ids=" ".join(j["counter_ids"]), group_gap=j["gap"],
                           review_gap=j.get("review_gap", ""))
        records.append(rec)
    v7.writecsv(OUT / "routing.csv", records)
    overview = {}
    for ds in ("scifig125", "aegis120"):
        subset = [r for r in records if r["dataset"] == ds]
        good = [r for r in subset if r["ok"]]
        overview[ds] = dict(
            total=len(subset),
            pending=len(subset) - len(good),
            main_calls=sum(r["main_calls"] for r in good),
            fallback=sum(r["fallback"] for r in good),
            format_degraded=sum(r["format_degraded"] for r in good),
            primary=metrics(subset, "primary"),
            binary=metrics(subset, "binary"),
        )
        if JUDGE == "evidence":
            for field in ("confidence", "basis"):
                overview[ds][field] = {
                    key: metrics([r for r in good if r[field] == key], "primary")
                    for key in sorted({r[field] for r in good})
                }
    v7.save(OUT / "overview.json", overview)
    print(overview)
    return records


def pack(rows):
    records = summary(rows)
    pending = any(not r["ok"] for r in records)
    suffix = (
        "partial" if pending else "degraded" if any(r["format_degraded"] for r in records) else "complete"
    )
    prefix = "V7_evidence" if JUDGE == "evidence" else "V7_main"
    dest = OUT / f"{prefix}_{ARM}_{suffix}_{time.time_ns()}.zip"
    with zipfile.ZipFile(dest, "x", zipfile.ZIP_DEFLATED) as z:
        for f in ("routing.csv", "overview.json", "config.json"):
            if (OUT / f).exists():
                z.write(OUT / f, f)
        for row in rows:
            path = report_path(row)
            if path.exists():
                for f in (path, path.with_suffix(".evidence.jsonl")):
                    z.write(f, f.relative_to(OUT))
    with zipfile.ZipFile(dest) as z:
        if z.testzip():
            raise ValueError("导出损坏")
    print("结果包", dest)


def execute(action):
    rows = v7.samples()
    if action == "pack":
        return pack(rows)
    if action == "summary":
        return summary(rows)
    base = v7.inputs()
    targets = {}
    for row in rows:
        v7.verify(v7.image_path(base, row), row)
        targets[row["sha256"]] = catalog(row)
    settings = configuration(rows, targets)
    conf = OUT / "config.json"
    if conf.exists() and v7.read(conf) != settings:
        raise RuntimeError("配置已变动，请先归档 " + str(OUT))
    print("已核验", len(rows), "张输入。模式", ARM, "本地模型", v7.MODEL, flush=True)
    if action == "check":
        return
    v7.save(conf, settings)
    model = None
    failed = []
    from science_image.recovery import InvalidReply
    for i, row in enumerate(rows, 1):
        if action == "smoke" and row["file"] != "scifig125/022.png":
            continue
        path = report_path(row)
        if path.exists():
            report = v7.read(path)
            validate_report(row, report)
        else:
            print(f"[{i}/{len(rows)}] {row['file']}", flush=True)
            if model is None:
                model = LocalModel(str(v7.MODEL))
            try:
                report = investigate(row, v7.image_path(base, row), targets[row["sha256"]], settings, model)
            except InvalidReply as exc:
                if JUDGE != "evidence" or action == "smoke":
                    raise
                failed.append(row["file"])
                print("格式错误，保留断点待重试", row["file"], str(exc), flush=True)
                continue
        if action == "smoke":
            route = report["image"]["routing"]
            print("调度", route.get("steps", route["roles"]), "主裁决", report["verdict"]["label"], path)
            if any(s["fallback"] for s in route.get("steps", [])):
                raise SystemExit("主调查回复格式失败，已回退固定专家。请先查看报告。")
            return
    summary(rows)
    if failed:
        raise SystemExit("仍有未完成样本，请复查日志并重新 go " + str(failed))
    print("全部处理完毕，请执行 pack。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "smoke", "go", "status", "summary", "pack", "worker"])
    parser.add_argument("--fd", type=int)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.action == "worker":
        os.fstat(args.fd)
        return execute("go")
    with (OUT / ".lock").open("a") as lock:
        busy = False
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            busy = True
        log = OUT / "run.log"
        if args.action == "status":
            rows = v7.samples()
            print(
                ARM,
                "运行中" if busy else "队列空闲",
                sum(report_path(r).exists() for r in rows),
                "/",
                len(rows),
            )
            if log.exists():
                with log.open("rb") as f:
                    f.seek(max(0, log.stat().st_size - 2400))
                    print("\n".join(f.read().decode(errors="replace").splitlines()[-7:]))
            return
        if busy:
            raise SystemExit("该队列已运行。")
        if args.action == "go":
            execute("check")
            with log.open("a") as f:
                p = subprocess.Popen(
                    [sys.executable, "-u", __file__, "worker", "--fd", str(lock.fileno())],
                    pass_fds=(lock.fileno(),),
                    stdin=subprocess.DEVNULL,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print("后台主队列", p.pid, log)
            return
        return execute(args.action)


if __name__ == "__main__":
    main()
