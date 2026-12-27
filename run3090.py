"""Sequential development run. Inference uses only the bundled, pinned repository entry points."""

import csv, fcntl, hashlib, json, os, re, subprocess, sys, time, traceback, zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE
OUT = Path(os.getenv("DUAL_OUT", ROOT / "results/dual245_v1")).resolve()
DATA = OUT / "inputs"
V = "81be28b532a3c23d83d1c910d4f1f3736851873e"
S = "b2f2aa2e4e609e30c32d2a089357663b432ad2d2"
DINO = os.getenv("DINO_MODEL", "facebook/dinov2-large")
QWEN = os.getenv("RENDER_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
SETS = {"scifig125": 125, "aegis120": 120}
LOG = OUT / "run.log"
PYTHON = sys.executable


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def load(p):
    return json.loads(p.read_text(encoding="utf8"))


def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    t.replace(p)


def readcsv(p):
    if not p.is_file():
        return []
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(p, rows):
    t = p.with_suffix(".tmp")
    with t.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    t.replace(p)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pinned(p, obj):
    if p.exists():
        check(load(p) == obj, f"数据或配置与 {p.name} 不一致，请用新的 DUAL_OUT 目录。")
    else:
        save(p, obj)


def fetch_image(key, row):
    import tempfile

    url = row["url"]
    check(
        url.startswith(
            (
                "https://raw.githubusercontent.com/",
                "https://huggingface.co/datasets/BUPT-Reasoning-Lab/AEGIS/resolve/",
            )
        ),
        "未知图片来源",
    )
    dest = DATA / key / row["image"]
    if dest.is_file() and digest(dest.read_bytes()) == row["sha256"]:
        return
    # Stop partial transfers from becoming valid input. Only download the missing files.
    with tempfile.TemporaryDirectory(dir=DATA) as tmp:
        part = Path(tmp) / "image"
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--retry",
                "4",
                "--connect-timeout",
                "20",
                "--max-time",
                "150",
                "-o",
                str(part),
                url,
            ],
            check=True,
        )
        check(digest(part.read_bytes()) == row["sha256"], "下载哈希不符 " + row["id"])
        part.replace(dest)


def prepare():
    from concurrent.futures import ThreadPoolExecutor
    import v6_probe as v

    source = HERE / "experiments/rtx3090"
    sets = {}
    for k, n in SETS.items():
        rows = readcsv(source / (k + ".csv"))
        check(
            len(rows) == n and len({r["sha256"] for r in rows}) == n, k + " 清单不完整"
        )
        check(
            Counter(r["truth"] for r in rows)
            == (
                {"real": 22, "ai_generated": 103}
                if k == "scifig125"
                else {"real": 40, "ai_generated": 40, "partial_ai": 40}
            ),
            k + " 标签分布异常",
        )
        for r in rows:
            check(re.fullmatch(r"[0-9a-f]{64}", r["sha256"]), "哈希格式无效")
            r["image"] = r["sha256"] + ".png"
            if "with_text" in r:
                r["with_text"] = int(r["with_text"])
        (DATA / k).mkdir(exist_ok=True, parents=True)
        print(k, "下载并核验原图，已通过校验的文件会复用")
        with ThreadPoolExecutor(4) as pool:
            for i, _ in enumerate(pool.map(lambda row: fetch_image(k, row), rows), 1):
                if i % 10 == 0 or i == n:
                    print(k, i, "/", n)
        check(
            {x.name for x in (DATA / k).iterdir()} == {r["image"] for r in rows},
            "输入目录混入额外文件 " + k,
        )
        v.preflight(DATA / k, rows)
        sets[k] = rows
        table(OUT / (k + ".csv"), rows)
        if os.getenv("RERUN_DINO", "0") != "1":
            refs = readcsv(source / (k + "-dino.csv"))
            scores = {r["sha256"]: r for r in refs}
            check(
                len(refs) == len(scores) == n
                and {(r["id"], r["sha256"], r["truth"]) for r in refs}
                == {(r["id"], r["sha256"], r["truth"]) for r in rows},
                "DINO 分数与清单不匹配",
            )
            combined = [
                dict(
                    r,
                    variant="original",
                    rigid=float(scores[r["sha256"]]["rigid"]),
                    warpad=float(scores[r["sha256"]]["warpad"]),
                )
                for r in rows
            ]
            dst = OUT / "v6" / k
            (dst / "original").mkdir(parents=True, exist_ok=True)
            v.evaluate(dst / "original", combined, k == "aegis120", {})
            save(
                dst / "settings.json",
                dict(
                    source="https://github.com/Audsbrecolo/zero-shot/actions/runs/51905688003",
                    variant="original",
                    grid=4,
                    seed=2026,
                    model="facebook/dinov2-large",
                    device="cpu",
                ),
            )
            save(dst / "complete.json", dict(images=n, variants=["original"]))
            print(k, "已匹配 GitHub Actions DINO 结果", n)
    pinned(OUT / "manifest.json", sets)
    print("245 张原图校验完成")
    return sets


def environment():
    import torch, torchvision, accelerate, transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Dinov2Model
    from science_image import probes, rendering, notation, connections, panels
    from science_image.ocr_status import identity
    from science_image.views import measure_text_edges
    from PIL import Image

    check(torch.cuda.is_available(), "需要 CUDA GPU。")
    free, total = torch.cuda.mem_get_info()
    print("当前可用显存 %.1f / %.1f GiB" % (free / 2**30, total / 2**30))
    check(
        free > 16 * 2**30,
        "显存余量不足，先用 nvidia-smi 查看 3090 使用情况，确认卡号或等空闲后重试。",
    )
    x = torch.randn(256, 256, device="cuda")
    (x @ x).mean().item()
    print(
        "GPU", torch.cuda.get_device_name(0), torch.__version__, torchvision.__version__
    )
    check(
        identity()["status"] == "ready"
        and measure_text_edges(Image.new("RGB", (200, 80), "white"))["status"]
        in ("ok", "no_measurable_edge"),
        "请检查 Tesseract 和 eng。可检查 .env3090/share/tessdata",
    )
    print("OCR 和模型依赖通过。权重在对应阶段首次加载。")
    pinned(
        OUT / "config.json",
        dict(
            v6=V,
            skills=S,
            dino=DINO,
            dino_origin=(
                "local"
                if os.getenv("RERUN_DINO") == "1"
                else "GitHub Actions 51905688003"
            ),
            qwen=QWEN,
            variant="original",
            seed=2026,
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            policy="render_four",
            scope="binary",
            purification_mode="active",
            render_judge="adaptive",
            feedback_rounds=2,
        ),
    )


def cmd(*args):
    print(time.ctime(), args[0], flush=True)
    subprocess.run(
        [PYTHON, "-u", *map(str, args)], check=True, cwd=HERE, pass_fds=(LOCK,)
    )


def run_v6(k, resolved):
    p = OUT / "v6" / k
    if (p / "complete.json").is_file():
        print(k, "V6 已完成，跳过")
        return
    if p.exists():
        p.rename(p.with_name(k + ".interrupted-" + str(time.time_ns())))
    args = ["--manifest", OUT / (k + ".csv"), "--images", DATA / k]
    cmd(
        "v6_probe.py",
        *args,
        "--model",
        resolved,
        "--out",
        p,
        "--device",
        "cuda",
        "--variants",
        "original",
    )


def run_skills(k, resolved):
    p = OUT / "skills" / k
    if (p / "complete.json").exists():
        print(k, "Skill 已完成，跳过")
        return
    cmd(
        "batch_detect.py",
        DATA / k,
        "--output-dir",
        p,
        "--model",
        resolved,
        "--backend",
        "local",
        "--profile",
        "paper",
        "--decision",
        "enhanced",
        "--policy",
        "render_four",
        "--purify",
        "--feedback-rounds",
        "2",
        "--purification-mode",
        "active",
        "--render-judge",
        "adaptive",
        "--binary",
    )
    rs = readcsv(p / "summary.csv")
    check(len(rs) == SETS[k] and all(r["status"] == "ok" for r in rs), "部分图片未完成")
    save(p / "complete.json", {"images": len(rs)})


def divide(a, b):
    return a / b if b else None


def metrics(rows, field):
    good = [r for r in rows if r["ok"]]
    d = [r for r in good if r[field] != "uncertain"]

    def n(real, pred):
        return sum((r["truth"] == "real") == real and r[field] == pred for r in d)

    tp, fp = n(False, "ai_generated"), n(True, "ai_generated")
    tn, fn = n(True, "real"), n(False, "real")
    return dict(
        completed=len(good),
        uncertain=len(good) - len(d),
        decided=len(d),
        coverage=divide(len(d), len(good)),
        TP=tp,
        TN=tn,
        FP=fp,
        FN=fn,
        accuracy_decided=divide(tp + tn, len(d)),
        fpr_decided=divide(fp, fp + tn),
        recall_ai_decided=divide(tp, tp + fn),
        real_abstained=sum(
            r["truth"] == "real" and r[field] == "uncertain" for r in good
        ),
        balanced_accuracy=(
            (tp / (tp + fn) + tn / (tn + fp)) / 2 if tp + fn and tn + fp else None
        ),
    )


def summarize():
    sets = load(OUT / "manifest.json")
    overall = {}
    pairs = []
    agents = []
    for k, items in sets.items():
        count = len(items)
        p = OUT / "v6" / k
        s = OUT / "skills" / k
        ready = (p / "complete.json").exists()
        scores = readcsv(p / "original/scores.csv") if ready else []
        v = {r["sha256"]: r for r in scores}
        names = {r["image"] for r in items}
        if ready:
            check(
                len(v) == len(scores) == count
                and set(v) == {r["sha256"] for r in items},
                k + " V6 样本不符",
            )
        rs = readcsv(s / "summary.csv")
        q = {r["image"]: r for r in rs}
        check(len(q) == len(rs) and set(q) <= names, k + " Skill 清单不符")
        joined = []
        for item in items:
            h, name = item["sha256"], item["image"]
            a = q.get(name, {})
            b = v.get(h, {})
            ok = a.get("status") == "ok"
            if b:
                check(b["truth"] == item["truth"], "V6 标签不符 " + name)
            if ok:
                check(
                    a["image_sha256"] == h
                    and a["label"] in ("ai_generated", "real", "uncertain")
                    and a["binary_label"] in ("ai_generated", "real"),
                    "Skill 输出不符 " + name,
                )
                rep = load(s / "reports" / (name + ".json"))
                check(
                    rep.get("skill_version") == "four-observe-v1"
                    and rep["image"]["sha256"] == h,
                    "报告版本或图片哈希不符 " + name,
                )
                reviews = {r["id"]: r.get("status") for r in rep["reviews"]}
                cited = set(rep["verdict"]["evidence_ids"])
                for role in rep["agent_names"]:
                    candidates = [c for c in rep["candidates"] if c["role"] == role]
                    proposed = [c["id"] for c in candidates if not c.get("origin_fact")]
                    agents.append(
                        dict(
                            dataset=k,
                            image=name,
                            sha256=h,
                            role=role,
                            tool_candidates=len(candidates) - len(proposed),
                            agent_candidates=len(proposed),
                            agent_keep=sum(reviews.get(i) == "keep" for i in proposed),
                            agent_drop=sum(reviews.get(i) == "drop" for i in proposed),
                            agent_unsure=sum(
                                reviews.get(i) == "unsure" for i in proposed
                            ),
                            agent_cited=sum(i in cited for i in proposed),
                        )
                    )
            r = dict(
                dataset=k,
                image=name,
                sha256=h,
                truth=item["truth"],
                source=item.get("category", ""),
                source_id=item.get("source_id", ""),
                ok=ok,
                status=a.get("status", "pending"),
                rigid=b.get("rigid", ""),
                warpad=b.get("warpad", ""),
                primary=a.get("label", ""),
                binary=a.get("binary_label", ""),
                basis=a.get("binary_basis", ""),
                matched=bool(b and ok),
            )
            joined.append(r)
        pairs.extend(joined)
        info = dict(
            total=count,
            v6_complete=ready,
            paired=sum(r["matched"] for r in joined),
            statuses=dict(Counter(r["status"] for r in joined)),
            primary=metrics(joined, "primary"),
            binary=metrics(joined, "binary"),
        )
        if ready:
            info["v6"] = load(p / "original/metrics.json")["metrics"]["all"]
        overall[k] = info
        print(k, json.dumps(info, ensure_ascii=False))
    table(OUT / "paired.csv", pairs)
    if agents:
        table(OUT / "agents.csv", agents)
    elif (OUT / "agents.csv").exists():
        (OUT / "agents.csv").unlink()
    save(OUT / "overview.json", overall)
    return sum(i["paired"] for i in overall.values())


def model_path(model, vision):
    # Pin a complete local snapshot; do not make one Hub request per image.
    from huggingface_hub import snapshot_download

    if Path(model).is_dir():
        return str(Path(model).resolve())
    for local in (True, False):
        try:
            folder = Path(
                snapshot_download(
                    repo_id=model,
                    local_files_only=local,
                    allow_patterns=[
                        "*.json",
                        "*.safetensors",
                        "merges.txt",
                        "*.jinja",
                        "tokenizer.model",
                    ],
                    max_workers=2,
                )
            )
            index = folder / "model.safetensors.index.json"
            weights = (
                set(load(index)["weight_map"].values())
                if index.is_file()
                else {"model.safetensors"}
            )
            needed = {"config.json"} | weights
            if vision:
                needed.update(
                    [
                        "tokenizer_config.json",
                        "preprocessor_config.json",
                        "tokenizer.json",
                    ]
                )
            if all((folder / n).is_file() for n in needed):
                return str(folder.resolve())
        except Exception:
            if not local:
                raise
    raise RuntimeError("模型缓存缺少配置或权重 " + model)


def status():
    print("结果目录", OUT)
    for k, n in SETS.items():
        p = OUT / "v6" / k
        pred = p / "original/predictions.jsonl"
        got = (
            sum(1 for line in pred.open("rb") if line.endswith(b"\n"))
            if pred.exists()
            else 0
        )
        if (p / "complete.json").exists():
            got = n
        print(
            k,
            "V6",
            f"{got}/{n}",
            "已完成" if (p / "complete.json").exists() else "待完成",
        )
        rs = readcsv(OUT / "skills" / k / "summary.csv")
        c = Counter(r.get("status") for r in rs)
        print(k, "Skill", f"成功 {c['ok']}/{n}，失败 {c['error']}，待处理 {n-len(rs)}")
    if LOG.exists():
        with LOG.open("rb") as f:
            f.seek(max(0, LOG.stat().st_size - 4096))
            print("\n".join(f.read().decode("utf8", "replace").splitlines()[-7:]))


def pack():
    n = summarize()
    name = f"dual245_{'complete' if n==245 else 'partial'}_{time.time_ns()}.zip"
    result = OUT / name
    with zipfile.ZipFile(
        result, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5
    ) as z:
        for file in [
            "manifest.json",
            "overview.json",
            "config.json",
            "paired.csv",
            "agents.csv",
            "scifig125.csv",
            "aegis120.csv",
            "state.json",
        ]:
            if (OUT / file).is_file():
                z.write(OUT / file, file)
        for k in SETS:
            for part in ("v6", "skills"):
                d = OUT / part / k
                for rel in (
                    "complete.json",
                    "summary.csv",
                    "settings.json",
                    "inputs.json",
                    "original/metrics.json",
                    "original/scores.csv",
                    "original/predictions.jsonl",
                ):
                    if (d / rel).is_file():
                        z.write(d / rel, (d / rel).relative_to(OUT))
            for r in readcsv(OUT / "skills" / k / "summary.csv"):
                if r["status"] != "ok":
                    continue
                for suffix in (".json", ".evidence.jsonl"):
                    f = OUT / "skills" / k / "reports" / (r["image"] + suffix)
                    check(f.is_file(), "缺少逐图报告 " + str(f))
                    z.write(f, f.relative_to(OUT))
    with zipfile.ZipFile(result) as z:
        check(z.testzip() is None, "结果包损坏")
    print(
        f"完整配对 {n}/245，已校验结果包 {result}（{result.stat().st_size/2**20:.1f} MiB）"
    )


def work():
    failures = []
    for key, entry, model in [("v6", run_v6, DINO), ("skills", run_skills, QWEN)]:
        pending = [k for k in SETS if not (OUT / key / k / "complete.json").exists()]
        if not pending:
            continue
        try:
            print(time.ctime(), "正在检查权重", model, flush=True)
            save(OUT / "state.json", dict(stage="weights/" + key, failures=failures))
            resolved = model_path(model, key == "skills")
            pinned(OUT / (key + "_snapshot.json"), {"path": resolved})
        except Exception:
            traceback.print_exc()
            failures.append(key + " 模型加载准备失败")
            continue
        for k in pending:
            stage = key + "/" + k
            print(time.ctime(), "开始", stage, flush=True)
            save(OUT / "state.json", dict(stage=stage, failures=failures))
            try:
                entry(k, resolved)
            except Exception:
                traceback.print_exc()
                failures.append(stage)
    n = summarize()
    save(OUT / "state.json", dict(stage="finished", paired=n, failures=failures))
    print(f"队列结束，完整配对 {n}/245，未完成阶段 {failures}", flush=True)
    return int(bool(failures) or n != 245)


def main():
    action = sys.argv[1] if len(sys.argv) > 1 else "help"
    if action == "_work":
        global LOCK
        LOCK = int(sys.argv[2])
        return work()
    if action not in ("data", "check", "start", "status", "summary", "pack"):
        print("bash run3090.sh setup|data|check|start|status|summary|pack")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".lock").open("a") as lock:
        busy = False
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            busy = True
        if action == "status":
            print("队列运行中" if busy else "当前没有运行进程")
            status()
            return
        check(not busy, "已有任务在运行，请用 status 查看。")
        if action in ("pack", "summary"):
            check((OUT / "manifest.json").exists(), "请先运行 start。")
            if action == "pack":
                pack()
            else:
                summarize()
            return
        prepare()
        if action == "data":
            return
        environment()
        if action == "check":
            return
        with LOG.open("a", encoding="utf8") as log:
            p = subprocess.Popen(
                [PYTHON, "-u", str(HERE / "dual.py"), "_work", str(lock.fileno())],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=HERE,
                pass_fds=(lock.fileno(),),
                start_new_session=True,
            )
        print("已提交后台进程", p.pid, "日志", LOG)
        print("请用 bash run3090.sh status 确认进度。")


if __name__ == "__main__":
    raise SystemExit(main())
