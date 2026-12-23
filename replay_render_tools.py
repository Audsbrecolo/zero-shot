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


def replay(path, *, compare=False):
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
        hashes = {}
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
            hashes[image] = r["image_sha256"]
            scores[image] = screen(r["data"], s["probes"])
        if not scores:
            raise ValueError("未找到 run125 的渲染和像素检查点。")
        # Truth is read only after all scores are fixed.
        rows = list(csv.DictReader(io.StringIO(read("summary.csv").decode("utf-8-sig"))))
        if len(set(r["image"] for r in rows)) != len(rows) or not scores.keys() <= {
            r["image"] for r in rows
        }:
            raise ValueError("汇总表与检查点文件名冲突。")
        result = []
        for row in rows:
            image = row["image"]
            outcome = dict(image=image, **scores.get(image, dict(prediction="missing")), truth=row["truth"])
            if compare:
                if row.get("image_sha256") and image in hashes and row["image_sha256"] != hashes[image]:
                    raise ValueError(f"报告和工具检查点图像不同 {image}")
                for key in ("label", "binary_label"):
                    value = row.get(key) if row.get("status") == "ok" else None
                    outcome[key] = value or "missing"
                    outcome[key + "_change"] = change(outcome["prediction"], outcome[key], row["truth"])
                outcome["judge_level"] = row.get("judge_level", "")
                outcome["binary_basis"] = row.get("binary_basis", "")
            result.append(outcome)
        return result


def change(before, after, truth):
    """Compare fixed predictions, keeping abstentions out of correct/error flips."""
    if "missing" in (before, after):
        return "缺结果"
    if after == "uncertain":
        if before == "uncertain":
            return "均弃判"
        return "正确转弃判" if before == truth else "错误转弃判"
    if before == "uncertain":
        return "补对" if after == truth else "补错"
    if before != after:
        return "纠正" if after == truth else "改错"
    return "保持正确" if after == truth else "仍错"


def main():
    parser = argparse.ArgumentParser(description="只按初始工具测量复算，独立于最终分类结果。")
    parser.add_argument("input", type=Path)
    parser.add_argument("--csv", type=Path, help="可选的新 CSV 文件，不覆盖原始报告")
    parser.add_argument(
        "--compare", action="store_true", help="逐图对照主裁决与二选一，分别统计改错、纠正、弃判"
    )
    args = parser.parse_args()
    rows = replay(args.input, compare=args.compare)
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["image", "repeat", "edge", "bar_count", "score", "prediction", "truth"]
                + (
                    [
                        "label",
                        "label_change",
                        "binary_label",
                        "binary_label_change",
                        "judge_level",
                        "binary_basis",
                    ]
                    if args.compare
                    else []
                ),
            )
            writer.writeheader()
            writer.writerows(rows)
    counts = Counter((r["truth"], r["prediction"]) for r in rows)
    print("仅工具消融，无模型复核或来源裁决。输入", len(rows))
    for label in ("real", "ai_generated"):
        print(label, {k: counts[label, k] for k in ("real", "ai_generated", "uncertain", "missing")})
    covered = [r for r in rows if r["prediction"] in ("real", "ai_generated")]
    print("有方向", len(covered), "其中与真值一致", sum(r["truth"] == r["prediction"] for r in covered))

    if args.compare:
        for key, name in (("label", "主裁决"), ("binary_label", "二选一")):
            for group in ("all", "real", "ai_generated"):
                subset = [r for r in rows if group == "all" or r["truth"] == group]
                decided = [r for r in subset if r[key] in ("real", "ai_generated")]
                correct = sum(r[key] == r["truth"] for r in decided)
                print(
                    name,
                    group,
                    "总数",
                    len(subset),
                    "有方向",
                    len(decided),
                    "正确",
                    correct,
                    "相对初始工具",
                    dict(Counter(r[key + "_change"] for r in subset)),
                )


if __name__ == "__main__":
    main()
