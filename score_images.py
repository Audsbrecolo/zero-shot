"""从带真实标签的清单核对报告，按图像、类别与生成器统计结果。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean


def evidence_metrics(annotations, reports):
    """Human annotations are joined after inference and pinned to a specific report."""
    seen, samples = set(), []
    with annotations.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["report_sha256"], row["id"])
            verdict = row["annotation"]
            if key in seen or key not in reports or verdict not in ("false", "context", "useful"):
                raise ValueError("人工标注重复、报告或证据不匹配、或标签无效。")
            seen.add(key)
            samples.append((verdict, reports[key]))
    if not samples:
        raise ValueError("没有可统计的人工标注。")

    def rate(rows, condition):
        return sum(condition(v, s) for v, s in rows) / len(rows) if rows else None

    false = [pair for pair in samples if pair[0] == "false"]
    kept = [pair for pair in samples if pair[1] == "keep"]
    useful = [pair for pair in samples if pair[0] == "useful"]
    return dict(annotated=len(samples), candidates=len(reports), retained=len(kept),
                false=len(false), useful=len(useful),
                hallucination_before=rate(samples, lambda v, s: v == "false"),
                hallucination_kept=rate(kept, lambda v, s: v == "false"),
                false_drop_rate=rate(false, lambda v, s: s == "drop"),
                false_quarantine_rate=rate(false, lambda v, s: s == "unsure"),
                useful_retention=rate(useful, lambda v, s: s == "keep"))


def score(manifest, binary=False, annotations=None):
    reports = {}
    pairs, groups, seen = [], {}, set()
    settings = None
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"image", "label", "report", "source"} <= set(reader.fieldnames or []):
            raise ValueError("CSV 必须有 image,label,report,source 四列。")
        for n, row in enumerate(reader, 2):
            label = row["label"]
            if label not in ("real", "ai_generated", "partial_ai"):
                raise ValueError(f"第 {n} 行来源标签无效。")
            digest = hashlib.sha256((manifest.parent / row["image"]).read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"第 {n} 行图片重复。")
            seen.add(digest)
            payload = (manifest.parent / row["report"]).read_bytes()
            report = json.loads(payload)
            if annotations is not None:
                report_sha = hashlib.sha256(payload).hexdigest()
                for item in report["reviews"]:
                    reports[report_sha, item["id"]] = item["status"]
            if report["image"]["sha256"] != digest:
                raise ValueError(f"第 {n} 行报告与图片的 SHA-256 不一致。")
            if report.get("mode") == "trace_only":
                raise ValueError(f"第 {n} 行只有痕迹测量，没有来源预测，不能统计准确率。")
            config = {k: report[k] for k in ("model", "backend", "mode")}
            config["profile"] = report.get("profile", "microscopy")
            if "purification" in report:
                config["purification"] = report["purification"]["settings"]
                config["role_tools"] = [
                    role
                    for role in ("encoding", "connections", "notation", "panels")
                    if role in report["image"]
                ]
                # Adaptive routing changes executed roles per image, not the experimental setup.
                requested = config["purification"].get("requested_tools")
                if requested is not None:
                    config["role_tools"] = [r for r, enabled in requested.items() if enabled]
            if "decision" in report:
                config["decision"] = report["decision"]["settings"]
                config["adapters"] = {
                    role: report["image"].get(role, {}).get("adapter") for role in config.get("role_tools", [])
                }
            if "generation_trace" in report["image"]:
                config["trace_tools"] = True
                ae = report["image"]["generation_trace"].get("aeroblade")
                if ae:
                    config["aeroblade"] = {
                        "metric": ae["metric"],
                        "max_side": ae["max_side"],
                        "seed": ae["seed"],
                        "models": [
                            {k: v for k, v in model.items() if k not in ("padded_size", "error")}
                            for model in ae["models"]
                        ],
                    }
            if settings is not None and config != settings:
                raise ValueError(f"第 {n} 行的模型、后端或运行模式不同，请分开统计。")
            settings = config
            scope = config.get("decision", {}).get("scope", "binary")
            if scope not in ("binary", "aegis"):
                raise ValueError(f"第 {n} 行的裁决范围无效。")
            labels = (
                ("real", "ai_generated", "partial_ai")
                if scope == "aegis" and not binary
                else ("real", "ai_generated")
            )
            if label == "partial_ai" and binary:
                label = "ai_generated"
            if label not in labels:
                raise ValueError(f"第 {n} 行含局部编辑标签，请使用 aegis 裁决或显式 --binary 合并。")
            result = report.get("binary_comparison" if binary else "verdict")
            if not isinstance(result, dict):
                raise ValueError(f"第 {n} 行缺少所选模式的预测。")
            answer = result["label"]
            if answer not in (*labels, "uncertain"):
                raise ValueError(f"第 {n} 行报告标签无效。")
            checks = report.get("decision", {}).get("counterfactual") or {}
            pair = (label, answer, report.get("calls"), checks)
            pairs.append(pair)
            groups.setdefault(row["source"].strip() or "unknown", []).append(pair)
    if not pairs:
        raise ValueError("清单没有样本。")

    def summarize(items):
        # Strict metrics count abstentions as misses. Do not average over absent classes.
        total = len(items)
        correct = sum(y == pred for y, pred, _, _ in items)
        abstained = sum(pred == "uncertain" for _, pred, _, _ in items)
        decided = total - abstained
        recalls, f1 = {}, {}
        for name in labels:
            tp = sum(y == name and pred == name for y, pred, _, _ in items)
            support = sum(y == name for y, _, _, _ in items)
            predicted = sum(pred == name for _, pred, _, _ in items)
            recalls[name] = tp / support if support else None
            f1[name] = 2 * tp / (support + predicted) if support + predicted else None
        calls = [n for _, _, n, _ in items if n is not None]
        diagnostics = {}
        for check in ("comparable", "sufficient", "sensitive", "control_stable"):
            values = [r[check] for _, _, _, r in items if isinstance(r.get(check), bool)]
            if values:
                diagnostics[check] = dict(n=len(values), rate=mean(values))
        return dict(
            n=total,
            uncertain=abstained,
            coverage=decided / total,
            accuracy_all=correct / total,
            accuracy_decided=correct / decided if decided else None,
            ai_recall_all=recalls["ai_generated"],
            real_recall_all=recalls["real"],
            recall_by_class=recalls,
            f1_by_class=f1,
            balanced_accuracy=mean(recalls.values()) if None not in recalls.values() else None,
            macro_f1=mean(f1.values()) if None not in recalls.values() else None,
            average_calls=mean(calls) if len(calls) == total else None,
            primary_counterfactual=diagnostics,
        )

    return {
        **({"evidence": evidence_metrics(annotations, reports)} if annotations is not None else {}),
        "settings": settings,
        "overall": summarize(pairs),
        "by_source": {k: summarize(v) for k, v in groups.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--binary", action="store_true", help="统计实验二选一")
    parser.add_argument("--annotations", type=Path, help="人工证据核验 CSV，仅在推理后使用")
    args = parser.parse_args()
    try:
        print(json.dumps(score(args.manifest, binary=args.binary, annotations=args.annotations), ensure_ascii=False, indent=2))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(1, f"统计失败：{exc}\n")
