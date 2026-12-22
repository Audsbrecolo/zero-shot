"""Pre-review instrument ablation on a run125 archive or directory. Does not run the VLM."""

import argparse
import csv
import io
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from science_image import instruments, probes
from science_image.checkpoints import digest
from science_image.render_four import render_facts


def screen(render, scan):
    seeds = [dict(origin_fact=k, finding="") for k, _ in render_facts(render)]
    seeds.extend(probes.leads(scan, "encoding", all_matches=True))
    instruments.annotate(seeds, dict(rendering=render, probes=scan))
    values = {e["numeric"]["kind"]: e["numeric"]["score"] for e in seeds}
    # Prior to visual review the two rendering measurements share one group.
    family = [values[k] for k in ("edge", "repeat") if values.get(k)]
    votes = ([mean(family)] if family else []) + ([values["bar_count"]] if values.get("bar_count") else [])
    score = round(mean(votes), 6) if votes else None
    return dict(
        values, score=score, prediction=("ai_generated" if score > 0 else "real") if score else "uncertain"
    )


def replay(path):
    with ZipFile(path) if path.is_file() else nullcontext(None) as z:

        def read(name):
            return z.read(name) if z else (path / name).read_bytes()

        def checkpoint(name):
            data = json.loads(read(name))
            if data.pop("_sha256") != digest(data):
                raise ValueError(f"检查点校验失败 {name}")
            return data

        names = (
            z.namelist()
            if z
            else [
                p.relative_to(path).as_posix()
                for p in path.glob("part*/reports/*.checkpoints/*/rendering.json")
            ]
        )
        scores = {}
        for name in names:
            if not name.endswith("/rendering.json") or ".checkpoints/" not in name:
                continue
            peer = name[: -len("rendering.json")] + "pixel_probes.json"
            if (z is None and not (path / peer).is_file()) or (z is not None and peer not in names):
                continue
            image = Path(name).parts[-3].removesuffix(".json.checkpoints")
            r, s = checkpoint(name), checkpoint(peer)
            if r["image_sha256"] != s["image_sha256"]:
                raise ValueError(f"检查点图像不一致 {image}")
            if image in scores:
                raise ValueError(f"同一图像有多份检查点，请使用单一配置的结果目录 {image}")
            scores[image] = screen(r["data"], s["probes"])
        if not scores:
            raise ValueError("未找到 run125 的渲染和像素检查点。")
        # Truth is read only after all scores are fixed.
        rows = list(csv.DictReader(io.StringIO(read("summary.csv").decode("utf-8-sig"))))
        if len(set(r["image"] for r in rows)) != len(rows) or not scores.keys() <= {
            r["image"] for r in rows
        }:
            raise ValueError("汇总表与检查点文件名冲突。")
        return [
            dict(image=r["image"], **scores.get(r["image"], dict(prediction="missing")), truth=r["truth"])
            for r in rows
        ]


def main():
    parser = argparse.ArgumentParser(description="只按初始工具测量复算，独立于最终分类结果。")
    parser.add_argument("input", type=Path)
    parser.add_argument("--csv", type=Path, help="可选的新 CSV 文件，不覆盖原始报告")
    args = parser.parse_args()
    rows = replay(args.input)
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["image", "repeat", "edge", "bar_count", "score", "prediction", "truth"]
            )
            writer.writeheader()
            writer.writerows(rows)
    counts = Counter((r["truth"], r["prediction"]) for r in rows)
    print("仅工具消融，无模型复核或来源裁决。输入", len(rows))
    for label in ("real", "ai_generated"):
        print(label, {k: counts[label, k] for k in ("real", "ai_generated", "uncertain", "missing")})
    covered = [r for r in rows if r["prediction"] in ("real", "ai_generated")]
    print("有方向", len(covered), "其中与真值一致", sum(r["truth"] == r["prediction"] for r in covered))


if __name__ == "__main__":
    main()
