"""Portable launcher for the existing 245-image Ubuntu experiment."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent
NAME = "Qwen3-VL-8B-Instruct"
FOLDERS = {"scifig125": ("run125.zip", ""), "aegis120": ("AEGIS_V4.zip", "images/")}


def old_root():
    if os.getenv("YYC_HOME"):
        return Path(os.environ["YYC_HOME"]).expanduser().resolve()
    for d in (ROOT.parent, ROOT.parent / "yyc3090", ROOT.parent.parent / "yyc3090", ROOT):
        if (d / ".env3090/bin/python").is_file():
            return d
    raise SystemExit("未找到 .env3090。请解压到上次跑完实验的 yyc3090 目录中，或设置 export YYC_HOME=/完整路径/yyc3090")


def attach_env(old):
    env = old / ".env3090"
    if not os.access(env / "bin/python", os.X_OK):
        raise SystemExit(f"缺少原实验的 Python 环境 {env}。如需重建，请在原 yyc3090 目录执行 bash run.sh setup")
    dest = ROOT / ".env3090"
    if not dest.exists() and not dest.is_symlink():
        dest.symlink_to(env, target_is_directory=True)
    if dest.resolve() != env.resolve():
        raise SystemExit(f"{dest} 已指向另一个环境，请检查 YYC_HOME。不会覆盖。")


def ready(path):
    if not all((path / x).is_file() for x in ["config.json", "tokenizer_config.json", "preprocessor_config.json"]):
        return False
    idx = path / "model.safetensors.index.json"
    if idx.is_file():
        try:
            weights = set(json.loads(idx.read_text())["weight_map"].values())
        except (ValueError, KeyError, TypeError, AttributeError):
            return False
    else:
        weights = {"model.safetensors"}
    return bool(weights) and all((path / w).is_file() and (path / w).stat().st_size > 1024 for w in weights)


def model_path(old):
    custom = os.getenv("RENDER_MODEL")
    if custom and custom != "Qwen/" + NAME:
        d = Path(custom).expanduser().resolve()
        if not ready(d):
            raise SystemExit(f"请核对 RENDER_MODEL，模型配置、分词器或权重未找到完整文件 {d}")
        return d
    paths = [old / "dual245/Qwen" / NAME, old / "Qwen" / NAME, old / NAME]
    for cache in (old / ".cache/huggingface/hub", Path.home() / ".cache/huggingface/hub"):
        repo = cache / ("models--Qwen--" + NAME)
        ref = repo / "refs/main"
        if ref.is_file():
            paths.append(repo / "snapshots" / ref.read_text().strip())
        paths.extend(sorted((repo / "snapshots").glob("*")))
    for d in paths:
        if ready(d):
            return d.resolve()
    raise SystemExit("未找到本地 Qwen3-VL-8B-Instruct。请将 RENDER_MODEL 设为存放 config.json 和全部权重的目录。")


def valid(path, row):
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]


def inputs(old):
    rows = json.loads((ROOT / "v7/inputs.json").read_text())
    local = ROOT / "results/recovered_inputs"
    if os.getenv("V7_INPUTS"):
        return Path(os.environ["V7_INPUTS"]).expanduser().resolve()
    for folder in (old / "v8-compare/results/recovered_inputs", old / "v7-fix/results/recovered_inputs", old / "results/agents/inputs", old / "results/rerun/inputs", old / "v7-judge/results/recovered_inputs", local):
        if all(valid(folder / r["file"], r) or valid((folder / r["file"]).with_name(r["sha256"] + ".png"), r)
               for r in rows):
            return folder
    print("正在从原实验压缩包恢复本次所需图片，仅写入新目录。", flush=True)
    for dataset, (archive, prefix) in FOLDERS.items():
        src = old / archive
        if not src.is_file():
            raise SystemExit(f"缺少完整输入和 {src}。可用 V7_INPUTS 指向含 scifig125 和 aegis120 的原图根目录。")
        with zipfile.ZipFile(src) as z:
            for r in rows:
                path = Path(r["file"])
                if path.parent != Path(dataset):
                    continue
                out = local / path
                if valid(out, r):
                    continue
                data = z.read(prefix + path.name)
                if hashlib.sha256(data).hexdigest() != r["sha256"]:
                    raise SystemExit("原图校验失败 " + path.name)
                out.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
                    tmp.write(data)
                os.replace(tmp.name, out)
    return local


def main():
    from v9_default import DEFAULT
    ARMS = ("9.0", "9.1", "9.2", "9.3")
    action = sys.argv[1] if len(sys.argv) > 1 else "help"
    mode = os.environ.get("V9_MODE", DEFAULT)
    if mode not in (*ARMS, "all"):
        raise SystemExit("V9_MODE 只能选 all、9.0、9.1、9.2 或 9.3")
    if action not in ("check", "smoke", "go", "status", "pack", "summary", "test"):
        raise SystemExit("bash run_v9.sh check|smoke|go|status|summary|pack|test [GPU编号]")
    os.environ.update(V9_MODE=mode, V7_ROUTE="prepared", V7_JUDGE="adaptive")
    if action in ("status", "summary", "pack"):
        os.execv(sys.executable, [sys.executable, "-u", "v9_run.py", action])
    old = old_root()
    attach_env(old)
    env = old / ".env3090"
    os.environ["PATH"] = str(env / "bin") + os.pathsep + os.environ["PATH"]
    for p in (env / "share/tessdata", env / "share/tesseract-ocr/5/tessdata"):
        if (p / "eng.traineddata").is_file():
            os.environ["TESSDATA_PREFIX"] = str(p)
            break
    os.environ["V7_INPUTS"] = str(inputs(old))
    if mode != "9.0" and action != "test":
        os.environ["RENDER_MODEL"] = str(model_path(old))
        if len(sys.argv) > 2:
            if not sys.argv[2].isdigit():
                raise SystemExit("GPU 编号须为非负整数")
            os.environ["CUDA_VISIBLE_DEVICES"] = sys.argv[2]
    python = str(env / "bin/python")
    args = ["-m", "unittest", "-v", "test_v9", "test_repair"] if action == "test" else ["-u", "v9_run.py", action]
    os.execv(python, [python, *args])


if __name__ == "__main__":
    main()
