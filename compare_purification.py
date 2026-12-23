"""Compare two completed run125 outputs. Truth stays in the offline evaluator."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from replay_render_tools import change

LABELS = {"real", "ai_generated"}


def load(root, mode):
    with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_name = {}
    for r in rows:
        name = r["image"]
        if name in by_name or not name or r["truth"] not in LABELS:
            raise ValueError(f"图像名或真值冲突 {name}")
        if r["status"] == "ok":
            if (
                r["purification_mode"] != mode
                or not r["image_sha256"]
                or r["label"] not in LABELS | {"uncertain"}
                or r["binary_label"] not in LABELS
            ):
                raise ValueError(f"实验设置或预测不完整 {name}")
        by_name[name] = r
    if not by_name:
        raise ValueError("汇总表为空")
    return by_name


def compare(before, after):
    if before.keys() != after.keys():
        raise ValueError("两次实验的输入清单不同")
    result = []
    for name, a in before.items():
        b = after[name]
        if a["truth"] != b["truth"]:
            raise ValueError(f"真值不一致 {name}")
        ok = a["status"] == b["status"] == "ok"
        if ok and any(a[k] != b[k] for k in ("image_sha256", "render_judge")):
            raise ValueError(f"图像或裁决模式不一致 {name}")
        row = dict(
            image=name,
            truth=a["truth"],
            standard_status=a["status"],
            active_status=b["status"],
            supplement_calls=b.get("supplement_calls"),
            feedback_resolved=b.get("feedback_resolved"),
        )
        for field in ("label", "binary_label"):
            x, y = (a[field], b[field]) if ok else ("missing", "missing")
            row.update(
                {"standard_" + field: x, "active_" + field: y, field + "_change": change(x, y, a["truth"])}
            )
        result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("standard", type=Path)
    parser.add_argument("active", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = compare(load(args.standard, "standard"), load(args.active, "active"))
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for label in ("all", "real", "ai_generated"):
        part = [r for r in rows if label == "all" or r["truth"] == label]
        for field in ("label", "binary_label"):
            print(label, field, "总数", len(part), dict(Counter(r[field + "_change"] for r in part)))
            for mode in ("standard", "active"):
                key = mode + "_" + field
                decided = [r for r in part if r[key] in LABELS]
                print(
                    mode,
                    "共同成功样本中有方向",
                    len(decided),
                    "正确",
                    sum(r[key] == r["truth"] for r in decided),
                )


if __name__ == "__main__":
    main()
