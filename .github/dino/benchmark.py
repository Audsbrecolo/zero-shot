"""Run V6-A on public images. Only the aggregation step uses labels for final metrics."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import v6_probe as probe

SIZES = {"scifig125": 125, "aegis120": 120}
SHARDS = 8
MODEL = "facebook/dinov2-large"


def samples():
    rows = []
    for dataset, n in SIZES.items():
        with (HERE / (dataset + ".csv")).open() as f:
            group = list(csv.DictReader(f))
        if len(group) != n or len({r["sha256"] for r in group}) != n:
            raise ValueError("Missing or repeated images: " + dataset)
        for r in group:
            r.update(dataset=dataset, image=r["sha256"] + ".png")
            if "with_text" in r:
                r["with_text"] = int(r["with_text"])
        rows.extend(group)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("IDs are not unique")
    return rows


def fetch(row):
    dest = Path("images") / row["image"]
    if not row["url"].startswith(("https://huggingface.co/datasets/BUPT-Reasoning-Lab/AEGIS/resolve/",
                                  "https://raw.githubusercontent.com/")):
        raise ValueError("Unexpected host")
    subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "4", "--connect-timeout",
                    "15", "--max-time", "120", "-o", str(dest), row["url"]], check=True)
    if probe.file_sha(dest) != row["sha256"]:
        raise ValueError("SHA-256 mismatch for " + row["id"])


def prepare(shard):
    rows = samples()[shard::SHARDS]
    Path("images").mkdir()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, rows))
    with open("manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "image", "truth", "category", "sha256"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified downloads:", len(rows))


def merge():
    rows = samples()
    results = {}
    settings = None
    for i in range(SHARDS):
        folder = Path("parts") / f"dino-part-{i}"
        config = json.loads((folder / "settings.json").read_text())
        n = config.pop("n")
        if settings is None:
            settings = config
        if config != settings or config["model"] != MODEL or config["variants"] != ["original"]:
            raise ValueError("Incompatible model, code, or environment")
        expected = rows[i::SHARDS]
        lines = (folder / "original/predictions.jsonl").read_text().splitlines()
        if n != len(expected) or len(lines) != n or not (folder / "complete.json").is_file():
            raise ValueError(f"Incomplete shard {i}")
        for row, line in zip(expected, lines, strict=True):
            p = json.loads(line)
            if (p["id"], p["sha256"], p["variant"]) != (row["id"], row["sha256"], "original"):
                raise ValueError("Mismatched prediction: " + row["id"])
            results[p["id"]] = p
    out = Path("results")
    out.mkdir()
    summary = ["## DINOv2-L/14 · V6-A · original · 4×4",
               "", "| Dataset | N | Probe | AUROC | AP |", "|---|---:|---|---:|---:|"]
    for dataset, n in SIZES.items():
        inputs = [r for r in rows if r["dataset"] == dataset]
        folder = out / dataset
        original = folder / "original"
        original.mkdir(parents=True)
        probe.write_json(folder / "inputs.json", inputs)
        probe.write_json(folder / "settings.json", dict(settings, dataset=dataset, n=n))
        with (original / "predictions.jsonl").open("w") as f:
            for r in inputs:
                print(json.dumps(results[r["id"]], allow_nan=False), file=f)
        scores = [{**r, **results[r["id"]]} for r in inputs]
        info = probe.evaluate(original, scores, dataset == "aegis120", {})
        for method, m in info["metrics"]["all"].items():
            summary.append(f"| {dataset} | {n} | {method} | {m['auroc']:.4f} | {m['ap']:.4f} |")
        probe.write_json(folder / "complete.json", dict(images=n, variants=["original"]))
    summary.extend(["", "Development sets. Higher scores indicate greater perturbation sensitivity.",
                    "AEGIS: 40 matched sources, partial and entire forgeries treated as positive.",
                    "Data: [AEGIS](https://huggingface.co/datasets/BUPT-Reasoning-Lab/AEGIS) by BUPT-Reasoning-Lab (CC BY 4.0), [SciFigDetect](https://github.com/Joyce-yoyo/SciFigDetect) and two repository samples."])
    report = "\n".join(summary) + "\n"
    print(report)
    (out / "README.md").write_text(report)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(report)


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        prepare(int(sys.argv[1]))
