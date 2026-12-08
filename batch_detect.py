"""放在 detect.py 旁边。直接运行扫描项目，或用位置参数指定图片目录。"""
import argparse
import csv
import os
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from detect import save_report
from science_image.model import MODEL, HttpModel, LocalModel
from science_image.pipeline import run
from science_image.views import ImageViews

PROJECT = Path(__file__).resolve().parent
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
COLUMNS = [
    "image", "status", "label", "explanation", "edge_status", "measured_edges",
    "edges_over_5px", "report", "error",
]


def find_images(root, output):
    paths = []
    for folder, dirs, files in os.walk(root):
        current = Path(folder)
        dirs[:] = sorted(
            d for d in dirs
            if not d.startswith(".") and d not in {"__pycache__", "node_modules"}
            and not (current / d / "pyvenv.cfg").is_file()
            and (current / d).resolve() != output
        )
        paths.extend(
            current / name for name in sorted(files)
            if not name.startswith(".") and Path(name).suffix.lower() in EXTENSIONS
        )
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=PROJECT)
    parser.add_argument("--backend", choices=("local", "api"), default="local")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--profile", choices=("paper", "microscopy"), default="paper")
    args = parser.parse_args()
    root = args.folder.resolve()
    output = PROJECT / "results"
    if not root.is_dir():
        parser.error(f"图片目录不存在：{root}")
    images = find_images(root, output)
    print(f"扫描目录：{root}\n找到图片：{len(images)} 张", flush=True)
    if not images:
        return 1

    print("正在准备模型……", flush=True)
    model = LocalModel(args.model) if args.backend == "local" else HttpModel(args.model, args.base_url)
    output.mkdir(exist_ok=True)
    prefix = datetime.now().strftime("batch_%Y%m%d_%H%M%S_")
    dest = Path(tempfile.mkdtemp(dir=output, prefix=prefix))
    print(f"输出目录：{dest}", flush=True)
    counts = Counter()
    with (dest / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        for index, image in enumerate(images, 1):
            relative = image.relative_to(root)
            row = {"image": str(relative), "status": "ok"}
            print(f"[{index}/{len(images)}] {relative}", flush=True)
            try:
                views = ImageViews(image, profile=args.profile)
                report = run(views, model, progress=lambda stage: print("  " + stage, flush=True))
                verdict = report["verdict"]
                path = dest / "reports" / relative.parent / (relative.name + ".json")
                save_report(report, path)
                edge = report["image"].get("text_edge_measurement", {})
                row.update(label=verdict["label"], explanation=verdict["explanation"],
                           report=str(path.relative_to(dest)), edge_status=edge.get("status", "not_recorded"))
                if edge.get("status") == "ok":
                    edges = edge["edges"]
                    row.update(measured_edges=len(edges),
                               edges_over_5px=sum(e["width_px"] > 5 for e in edges))
                counts[verdict["label"]] += 1
            except Exception as exc:
                row.update(status="error", error=f"{type(exc).__name__}: {exc}")
                counts["error"] += 1
                print("  失败：" + row["error"], file=sys.stderr, flush=True)
            writer.writerow(row)
            file.flush()
    print(f"倾向 AI：{counts['ai_generated']}，倾向真实：{counts['real']}，"
          f"证据不足：{counts['uncertain']}，失败：{counts['error']}")
    print(f"汇总：{dest / 'summary.csv'}")
    return int(counts["error"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
