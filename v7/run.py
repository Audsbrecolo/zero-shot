"""V7.1 / V7.2. Independent measurements, no data flow into production verdicts."""

import argparse, csv, fcntl, hashlib, json, os, sys, time, subprocess, zipfile
from pathlib import Path
from collections import Counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "dual245" if (ROOT / "dual245/dual.py").is_file() else ROOT
sys.path.insert(0, str(BASE))
OUT = ROOT / "results" / "v7_consistency"
MODEL = Path(os.environ.get("RENDER_MODEL", BASE / "Qwen/Qwen3-VL-8B-Instruct")).expanduser().resolve()
KINDS = ("glyph", "bar", "node", "arrow", "line")
VERSION = "7.2.1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def writecsv(path, rows, columns=None):
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def samples():
    return read(HERE / "inputs.json")


def image_path(directory, row):
    """Support both the original yyc3090 filenames and the GitHub SHA-named PNGs."""
    old = directory / row["file"]
    return old if old.is_file() else old.with_name(row["sha256"] + ".png")


def inputs():
    explicit = os.getenv("V7_INPUTS")
    if explicit:
        return Path(explicit).resolve()
    for name in ["investigator_v1", "agents", "v7_source"]:
        path = ROOT / "results" / name / "inputs"
        if all(image_path(path, r).is_file() for r in samples()):
            return path
    if BASE == ROOT:
        raise SystemExit("未找到完整的 245 张输入。请运行 bash run3090.sh data 或设置 V7_INPUTS。")
    print("从原有两个压缩包准备图片。", flush=True)
    d = ROOT / "results" / "v7_source"
    subprocess.run(
        [sys.executable, str(BASE / "dual.py"), "data"],
        check=True,
        env=dict(os.environ, DUAL_OUT=str(d), RERUN_DINO="0"),
    )
    return d / "inputs"


def verify(path, row):
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("图片与既有清单不匹配 " + row["file"])


def baseline(doc, im):
    import numpy as np
    from consistency.measure import measure, select

    pools = doc["pools"]
    gray = np.asarray(im.convert("L"))
    selected = {p["pool"] for p in select(pools)}
    for p in pools:
        p["selected"] = p["pool"] in selected
        p["before"] = measure(p, gray, [item["id"] for item in p["items"]])
    return doc


def source(row):
    path = HERE / "prepared" / (row["file"] + ".json")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["candidate_sha256"]:
        raise ValueError("候选数据已变化，请检查升级包")
    doc = read(path)
    if doc["sha256"] != row["sha256"]:
        raise ValueError("候选与原图不符")
    return doc


def run_one(row, path, model, out, retry=False):
    import numpy as np
    from consistency.objects import read_image
    from consistency.measure import measure
    from consistency.semantic import investigate, TASKS

    doc = source(row)
    im = read_image(path)
    gray = np.asarray(im.convert("L"))
    report = dict(version=VERSION, sha256=doc["sha256"], file=row["file"], checks=[])
    for p in doc["pools"]:
        if not p["selected"]:
            continue
        key = p["pool"]
        dest = out / "calls" / row["sha256"] / (key + ".json")
        result = read(dest) if dest.is_file() else None
        if not result or (retry and result["status"] == "invalid_reply"):
            result = investigate(model, im, p)
            save(dest, result)
        for group in result["groups"]:
            group["after"] = measure(p, gray, group["ids"])
        report["checks"].append(
            dict(
                pool=key,
                kind=p["kind"],
                family=p["family"],
                role=TASKS[p["kind"]][0],
                before=p["before"],
                items=p["items"],
                **result,
            )
        )
        print(key, p["kind"], result["status"], result.get("reason", ""), flush=True)
    report["status"] = (
        "not_applicable"
        if not report["checks"]
        else "degraded" if any(c["status"] == "invalid_reply" for c in report["checks"]) else "ok"
    )
    save(out / "reports" / (row["file"] + ".json"), report)
    return report


COLUMNS = [
    "image",
    "pool",
    "kind",
    "group",
    "role",
    "support",
    "target",
    "metric",
    "before",
    "after",
    "delta",
]


def comparisons(name, checks):
    for check in checks:
        pre = {item["target"]: item for item in check["before"]["tests"]}
        for j, group in enumerate(check["groups"], 1):
            for item in group["after"]["tests"]:
                target = item["target"]
                orig = pre[target]
                if check["kind"] == "glyph":
                    pairs = [("distance", orig["distance"], item["distance"])]
                else:
                    pairs = [
                        (k + "_deviation", orig["metrics"][k]["deviation"], v["deviation"])
                        for k, v in item["metrics"].items()
                    ]
                for k, a, b in pairs:
                    yield dict(
                        image=name,
                        pool=check["pool"],
                        kind=check["kind"],
                        group=j,
                        role=group["role"],
                        support=group["after"]["support"],
                        target=target,
                        metric=k,
                        before=a,
                        after=b,
                        delta=b - a,
                    )


def summary(out, write=False):
    counts = Counter()
    table = []
    changes = []
    totals = {}
    for row in samples():
        name = row["file"]
        path = out / "reports" / (name + ".json")
        state = read(path) if path.is_file() else {"status": "pending", "checks": []}
        if path.is_file() and (state["sha256"] != row["sha256"] or state["version"] != VERSION):
            raise ValueError("记录与原图版本不符")
        rec = dict(
            image=name,
            status=state["status"],
            calls=sum(c["calls"] for c in state["checks"]),
            invalid=sum(c["status"] == "invalid_reply" for c in state["checks"]),
        )
        if write:
            changes.extend(comparisons(name, state["checks"]))
        rec["any_group"] = int(any(c["groups"] for c in state["checks"]))
        rec["any_four_plus"] = int(
            any(g["after"]["n"] >= 4 for c in state["checks"] for g in c["groups"])
        )
        counts[state["status"]] += 1
        for k in KINDS:
            checks = [c for c in state["checks"] if c["kind"] == k]
            rec[k + "_sent"] = len(checks)
            rec[k + "_groups"] = sum(len(c["groups"]) for c in checks)
            rec[k + "_four_plus"] = sum(g["after"]["n"] >= 4 for c in checks for g in c["groups"])
        table.append(rec)
    for d in ["scifig125", "aegis120"]:
        rows = [r for r in table if r["image"].startswith(d + "/")]
        totals[d] = dict(
            status=dict(Counter(r["status"] for r in rows)),
            calls=sum(r["calls"] for r in rows),
            any_group=sum(r["any_group"] for r in rows),
            any_four_plus=sum(r["any_four_plus"] for r in rows),
            geom_only=sum(r["any_group"] and not r["glyph_groups"] for r in rows),
            images_with_groups={k: sum(r[k + "_groups"] > 0 for r in rows) for k in KINDS},
        )
    print("调度进度", dict(counts), "模型分组统计", totals, flush=True)
    if write:
        writecsv(out / "summary.csv", table)
        writecsv(out / "comparisons.csv", changes, COLUMNS)
        save(out / "overview.json", totals)
    return counts


def pack(out):
    counts = summary(out, True)
    grade = "partial" if counts["pending"] else "degraded" if counts["degraded"] else "complete"
    target = out / f"V7_{grade}_{time.time_ns()}.zip"
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        for f in ["summary.csv", "overview.json", "config.json", "comparisons.csv"]:
            if (out / f).is_file():
                z.write(out / f, f)
        for r in samples():
            rel = "reports/" + r["file"] + ".json"
            if (out / rel).exists():
                z.write(out / rel, rel)
        for f in ["inputs.json", "cpu_summary.csv", "cpu_metrics.json"]:
            z.write(HERE / f, "cpu/" + f)
    with zipfile.ZipFile(target) as z:
        if z.testzip():
            raise ValueError("打包校验失败")
    print("结果包", target)


def execute(action):
    from science_image.model import LocalModel

    rows = samples()
    base = inputs()
    for r in rows:
        verify(image_path(base, r), r)
        source(r)
    print("245 张原图及 CPU 候选哈希通过。", flush=True)
    if action == "check":
        from consistency import objects, semantic, measure

        print(
            "本地模型路径",
            MODEL,
            (
                "配置存在"
                if (MODEL / "config.json").is_file()
                else "未发现 config.json，运行前请设置 RENDER_MODEL"
            ),
        )
        return
    if not (MODEL / "config.json").is_file():
        raise SystemExit("找不到本地 Qwen，请设置 RENDER_MODEL 为模型目录")
    if action == "smoke":
        rows = [r for r in rows if r["file"] == "scifig125/022.png"]
    config = dict(
        version=VERSION,
        model=str(MODEL),
        model_config=hashlib.sha256((MODEL / "config.json").read_bytes()).hexdigest(),
        weights={f.name: f.stat().st_size for f in sorted(MODEL.glob("*.safetensors"))},
        manifest=hashlib.sha256((HERE / "inputs.json").read_bytes()).hexdigest(),
        code=hashlib.sha256(
            b"".join(
                p.read_bytes()
                for p in [
                    HERE / "run.py",
                    *sorted((HERE / "consistency").glob("*.py")),
                    BASE / "science_image/model.py",
                    BASE / "core/common.py",
                ]
            )
        ).hexdigest(),
    )
    if (OUT / "config.json").exists() and read(OUT / "config.json") != config:
        raise ValueError("代码或模型路径变化，请先归档旧 results/v7_consistency")
    save(OUT / "config.json", config)
    if action == "retry":
        rows = [r for r in rows if (OUT / "reports" / (r["file"] + ".json")).exists()]
    model = None
    for i, r in enumerate(rows, 1):
        f = OUT / "reports" / (r["file"] + ".json")
        if f.exists() and not (action in ("retry", "smoke") and read(f)["status"] == "degraded"):
            if action == "smoke":
                result = read(f)
                print("已完成", result["status"], f)
            continue
        print(f'[{i}/{len(rows)}] {r["file"]}', flush=True)
        if model is None and any(p["selected"] for p in source(r)["pools"]):
            model = LocalModel(str(MODEL))
        result = run_one(r, image_path(base, r), model, OUT, action in ("retry", "smoke"))
        if action == "smoke":
            print("试跑", result["status"], f)
    summary(OUT, True)
    if action == "smoke" and result["status"] == "degraded":
        raise SystemExit("试跑回复格式有误，检查报告后可再次运行 smoke")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action", choices=["check", "smoke", "go", "retry", "status", "summary", "pack", "worker"]
    )
    ap.add_argument("--fd", type=int)
    args = ap.parse_args()
    out = OUT
    out.mkdir(exist_ok=True, parents=True)
    if args.action == "worker":
        os.fstat(args.fd)
        return execute("go")
    with (out / ".lock").open("a") as lock:
        busy = False
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            busy = True
        if args.action == "status":
            print("运行中" if busy else "队列空闲")
            summary(out)
            if (out / "run.log").exists():
                with (out / "run.log").open("rb") as f:
                    f.seek(max(0, (out / "run.log").stat().st_size - 3000))
                    print("\n".join(f.read().decode(errors="replace").splitlines()[-6:]))
            return
        if busy:
            raise SystemExit("同一队列已在运行")
        if args.action == "summary":
            return summary(out, True)
        if args.action == "pack":
            return pack(out)
        if args.action == "go":
            with (out / "run.log").open("a") as f:
                pid = subprocess.Popen(
                    [sys.executable, "-u", __file__, "worker", "--fd", str(lock.fileno())],
                    pass_fds=(lock.fileno(),),
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                ).pid
            print("已提交后台进程", pid, "请执行 bash run_v7.sh status 核对实际进度")
            return
        execute(args.action)


if __name__ == "__main__":
    main()
