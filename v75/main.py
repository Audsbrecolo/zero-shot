"""One queue for all V7 ablations. Never changes an existing detector's verdicts."""

import argparse, os, sys, time, fcntl, subprocess, zipfile, hashlib
from pathlib import Path
from measure import ROOT, v7, digest, compute
from fusion import fuse
from evaluate import export
import numpy as np, cv2, skimage, PIL

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results/v75_compare"


def fingerprint():
    files = [
        *sorted(HERE.glob("*.py")),
        HERE / "templates.npz",
        v7.HERE / "inputs.json",
        v7.HERE / "run.py",
        *sorted((v7.HERE / "consistency").glob("*.py")),
    ]
    return dict(
        source=hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest(),
        templates=digest(HERE / "templates.npz"),
        python=sys.version.split()[0],
        numpy=np.__version__,
        opencv=cv2.__version__,
        skimage=skimage.__version__,
        pillow=PIL.__version__,
    )


def original(row):
    return v7.OUT / "reports" / (row["file"] + ".json")


def dst(mode, row):
    return OUT / mode / "reports" / (row["file"] + ".json")


def key(mode, row):
    return digest(original(row)) if mode == "grouped" else row["candidate_sha256"]


def sweep(mode, smoke=False):
    rows = v7.samples()
    if smoke:
        rows = [r for r in rows if r["file"] == "scifig125/022.png"]
    folder = OUT / mode
    folder.mkdir(exist_ok=True, parents=True)
    config = fingerprint()
    tag = folder / "config.json"
    if tag.is_file() and v7.read(tag) != config:
        raise RuntimeError("软件环境或算法有变化，请归档已有 results/v75_compare 后重新运行")
    v7.save(tag, config)
    if not smoke:
        (folder / "done.json").unlink(missing_ok=True)
        (OUT / "grouping_delta.csv").unlink(missing_ok=True)
    base = v7.inputs()
    docs = []
    for i, row in enumerate(rows, 1):
        if mode == "grouped" and not original(row).exists():
            raise RuntimeError("请先运行 go 生成 Qwen 分组 " + row["file"])
        dest = dst(mode, row)
        previous = v7.read(dest) if dest.exists() else {}
        ident = key(mode, row)
        path = v7.image_path(base, row)
        v7.verify(path, row)
        if (
            previous.get("input_digest") == ident
            and previous.get("sha256") == row["sha256"]
            and previous.get("file") == row["file"]
            and previous.get("mode") == mode
        ):
            doc = previous
        else:
            (folder / "done.json").unlink(missing_ok=True)
            (OUT / "grouping_delta.csv").unlink(missing_ok=True)
            report = v7.read(original(row)) if mode == "grouped" else None
            doc = compute(row, path, report)
            doc["fusion"] = fuse(doc)
            doc["input_digest"] = ident
            v7.save(dest, doc)
        docs.append(doc)
        if smoke:
            print(mode, row["file"], "可比组", len(doc["groups"]), doc["fusion"]["scores"])
        if i % 25 == 0:
            print(mode, i, "/", len(rows), flush=True)
    if not smoke:
        print(mode, "开发集评估。依次显示数据集、分数、可测数、真实数、AUROC、AP、FPR@80%TPR")
        export(folder, docs)
        v7.save(
            folder / "done.json", dict(images=len(docs), unusable=sum(d["invalid_pools"] > 0 for d in docs))
        )
    return docs


def check_mode(mode):
    rows = v7.samples()
    base = OUT / mode
    valid = 0
    for row in rows:
        f = dst(mode, row)
        if not f.exists() or (mode == "grouped" and not original(row).exists()):
            continue
        d = v7.read(f)
        if (
            d["input_digest"] == key(mode, row)
            and d["sha256"] == row["sha256"]
            and d["file"] == row["file"]
        ):
            valid += 1
    complete = (
        valid == len(rows)
        and all((base / f).exists() for f in ("metrics.csv", "paired.csv", "scores.csv", "done.json"))
        and v7.read(base / "config.json") == fingerprint()
    )
    return valid, complete


def pack():
    ok = [mode for mode in ("cpu", "grouped") if check_mode(mode)[1]]
    if not ok:
        raise SystemExit("还没有完整实验，请先运行 cpu 或 go")
    state = "grouped" if "grouped" in ok else "cpu_only"
    if "grouped" in ok and v7.read(OUT / "grouped/done.json")["unusable"]:
        state = "degraded"
    target = OUT / f"V75_{state}_{time.time_ns()}.zip"
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as z:
        for mode in ok:
            folder = OUT / mode
            for name in ["scores.csv", "metrics.csv", "paired.csv", "config.json", "done.json"]:
                z.write(folder / name, mode + "/" + name)
            for r in v7.samples():
                z.write(dst(mode, r), mode + "/reports/" + r["file"] + ".json")
                if mode == "grouped":
                    z.write(original(r), "semantic/reports/" + r["file"] + ".json")
        if "grouped" in ok and (v7.OUT / "config.json").exists():
            z.write(v7.OUT / "config.json", "semantic/config.json")
        if len(ok) == 2 and (OUT / "grouping_delta.csv").exists():
            z.write(OUT / "grouping_delta.csv", "grouping_delta.csv")
        z.write(v7.HERE / "inputs.json", "inputs.json")
        z.write(HERE / "README.md", "README.md")
    with zipfile.ZipFile(target) as z:
        if z.testzip():
            raise RuntimeError("结果包损坏")
    print("结果包", target)


def execute(action):
    if action == "status":
        print("V7 图片报告", sum(original(r).exists() for r in v7.samples()), "/ 245")
        for mode in ("cpu", "grouped"):
            count, done = check_mode(mode)
            print(mode, count, "/ 245", "已汇总" if done else "待汇总")
        log = OUT / "run.log"
        if log.exists():
            with open(log, "rb") as f:
                f.seek(max(log.stat().st_size - 2200, 0))
                print("\n".join(f.read().decode(errors="replace").splitlines()[-7:]))
        return
    if action == "pack":
        return pack()
    if action == "check":
        return v7.execute("check")
    if action == "cpu":
        sweep("cpu")
        return
    if action in ("smoke", "go", "retry"):
        v7.execute(action)
    if action == "smoke":
        sweep("cpu", True)
        sweep("grouped", True)
        return
    a = sweep("cpu")
    b = sweep("grouped")
    from evaluate import grouping

    grouping(OUT, a, b)
    print("对比完成，可运行 bash run_v75.sh pack")


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument(
        "action", choices=["check", "smoke", "cpu", "go", "compare", "status", "pack", "retry"]
    )
    arg.add_argument("--locks", nargs=2, type=int)
    args = arg.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    v7.OUT.mkdir(parents=True, exist_ok=True)
    if args.locks:
        for fd in args.locks:
            os.fstat(fd)
        return execute(args.action)
    with (OUT / ".lock").open("a") as lock, (v7.OUT / ".lock").open("a") as old:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if args.action == "status":
                print("V7.5 正在运行")
                return execute("status")
            raise SystemExit("V7.5 队列正在运行")
        if args.action == "status":
            print("V7.5 队列空闲")
            return execute("status")
        if args.action != "cpu":
            try:
                fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("V7 原队列仍在运行，请等它结束")
        if args.action == "go":
            if not (v7.MODEL / "config.json").exists():
                raise SystemExit("找不到 Qwen，请设置 RENDER_MODEL 或使用 compare 复用已完成的分组")
            fds = (lock.fileno(), old.fileno())
            with (OUT / "run.log").open("a") as log:
                proc = subprocess.Popen(
                    [sys.executable, "-u", __file__, "go", "--locks", *map(str, fds)],
                    pass_fds=fds,
                    start_new_session=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
            print("后台进程", proc.pid, "请用 bash run_v75.sh status 核对进度")
            return
        return execute(args.action)


if __name__ == "__main__":
    main()
