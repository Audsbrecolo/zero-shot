"""放在 detect.py 旁边。直接运行扫描项目，或用位置参数指定图片目录。"""
import argparse
import csv
import os
import sys
from collections import Counter
from pathlib import Path

from science_image import checkpoints, policy
from science_image.checkpoints import save_report
from science_image.decision import DecisionOptions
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
    parser.add_argument("--output-dir", type=Path, help="固定的批量输出目录，重复运行自动续跑")
    parser.add_argument("--purify", action="store_true")
    parser.add_argument("--binary", action="store_true", help="另存二选一结果，保留主裁决及弃判")
    parser.add_argument("--feedback-rounds", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--purification-mode", choices=("active", "standard"),
                        default=os.environ.get("RENDER_PURIFICATION", "active"),
                        help="render_four 使用主动补证或旧版反馈对照")
    parser.add_argument("--render-judge", choices=("adaptive","strict"), default="adaptive",
                        help="render_four 二分类使用主动裁决或旧门槛对照")
    parser.add_argument("--decision", choices=("baseline", "enhanced"), default="baseline")
    for role in ("encoding", "connections", "notation", "panels", "trace"):
        parser.add_argument(f"--{role}-tools", action="store_true")
    parser.add_argument("--main-agent", action="store_true", help="启用主调查员的首轮调度与一次补查决策")
    policy.add_policy(parser)
    checkpoints.add_arguments(parser)
    args = parser.parse_args()
    if args.purification_mode not in ("active", "standard"):
        parser.error("RENDER_PURIFICATION 仅支持 active 或 standard")
    try:
        args.policy = policy.resolve(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.main_agent and args.policy != "render_four":
        parser.error("--main-agent 仅用于 --policy render_four")
    enhanced = args.decision == "enhanced"
    tools = {k: v for k, v in vars(args).items() if k.endswith("_tools")}
    if (enhanced or args.purify or any(tools.values())) and args.profile != "paper":
        parser.error("图表工具、自净化和增强裁决仅用于 paper。")
    root = args.folder.resolve()
    output = PROJECT / "results"
    if not root.is_dir():
        parser.error(f"图片目录不存在：{root}")
    images = find_images(root, output)
    print(f"扫描目录：{root}\n找到图片：{len(images)} 张", flush=True)
    if not images:
        return 1

    model = None
    settings = [str(root), args.backend, args.model, args.base_url, args.profile,
                enhanced, args.purify, args.feedback_rounds, args.policy, tools]
    if args.policy == "render_four":
        settings.extend([args.render_judge, args.purification_mode])
        if args.main_agent:
            from science_image.main_agent import VERSION
            settings.append(VERSION)
    if args.binary:
        settings.append("binary")
    batch_id = checkpoints.digest(settings)[:16]
    dest = args.output_dir.resolve() if args.output_dir else output / f"batch_{batch_id}"
    dest.mkdir(parents=True, exist_ok=True)
    print(f"输出目录：{dest}", flush=True)
    counts = Counter()
    with (dest / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        columns = list(COLUMNS)
        if args.policy == "render_four":
            columns += ["repeat_score_x1000", "repeat_status", "comparable_regions", "edge_std",
                        "edge_count", "candidates", "keep", "drop", "unsure", "cited", "evidence_file",
                        "instrument_score", "instrument_groups", "primary_tool_votes", "decision_outcome",
                        "format_degraded", "purification_rounds", "checkpoint_dir",
                        "image_sha256", "judge_eligible", "render_judge", "judge_level", "judge_score", "judge_reward", "judge_failed",
                        "judge_focus", "previous_screen", "judge_proposal", "purification_mode",
                        "supplement_calls", "supplement_confirmed", "supplement_unstable", "supplement_missing",
                        "supplement_located", "supplement_measured", "feedback_resolved",
                        "supplement_neutral", "supplement_reversed", "blind_deduplicated", "blind_missing"]
        if args.binary:
            columns += ["binary_label", "binary_basis"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for index, image in enumerate(images, 1):
            relative = image.relative_to(root)
            row = {"image": str(relative), "status": "ok"}
            print(f"[{index}/{len(images)}] {relative}", flush=True)
            try:
                views = ImageViews(image, profile=args.profile)
                path = dest / "reports" / relative.parent / (relative.name + ".json")
                checkpoint = checkpoints.for_image(views, args, path)
                if args.policy=="render_four":
                    row["checkpoint_dir"] = os.path.relpath(checkpoint.path, dest)
                report = checkpoint.completed()
                if report is None:
                    if model is None:
                        model = LocalModel(args.model) if args.backend == "local" else HttpModel(args.model, args.base_url)
                    report = run(views, model, progress=lambda stage: print("  " + stage, flush=True),
                                 checkpoint=checkpoint, binary=args.binary, purify=args.purify, feedback_rounds=args.feedback_rounds,
                                 decision_options=DecisionOptions(render_judge=args.render_judge, purification_mode=args.purification_mode) if enhanced else None, policy=args.policy, main_agent=args.main_agent, **tools)
                else:
                    print("  已完成，跳过推理。", flush=True)
                verdict = report["verdict"]
                save_report(report, path)
                if args.policy == "render_four":
                    from science_image.evidence_log import save_evidence
                    row["evidence_file"] = str(save_evidence(report, path).relative_to(dest))
                    audit = report["decision"]
                    panel = audit["instruments"]
                    state = audit.get("adaptive", {})
                    turns = report["purification"]["rounds"]
                    stats = Counter(s for t in turns for s in t.get("supplement_status", {}).values())
                    history = report["purification"]["history"]
                    events = [e for group in history.values() for e in group]
                    row.update(purification_mode=args.purification_mode, supplement_calls=sum(stats.values()),
                               supplement_neutral=stats["neutral"],
                               supplement_reversed=sum(p["tool"] in ("repeat", "edge") and p["status"] == "unstable"
                                                       for e in events if (p := e.get("supplement"))),
                               blind_deduplicated=sum("duplicates_removed" in e["reading"] for e in events),
                               blind_missing=sum(bool(e["reading"].get("unavailable")) for e in events),
                               supplement_confirmed=stats["confirmed"], supplement_unstable=stats["unstable"],
                               supplement_missing=stats["unavailable"]+stats["inconclusive"],
                               supplement_located=stats["located"], supplement_measured=stats["measured"],
                               feedback_resolved=sum(sum(t.get("resolved_from_unsure", {}).values()) for t in turns))
                    row.update(image_sha256=report["image"]["sha256"],
                               judge_eligible=len(state.get("eligible_ids", [])) if state else None,
                               render_judge=args.render_judge, judge_level=state.get("level"),
                               judge_score=state.get("fusion", {}).get("score"),
                               judge_reward=(audit.get("reward") or {}).get("score"),
                               judge_failed=",".join(state.get("failed", [])),
                               judge_focus=state.get("focus"), previous_screen=state.get("previous_screen"),
                               judge_proposal=(audit.get("initial") or {}).get("label"))
                    row.update(instrument_score=panel["score"],instrument_groups=len(panel["groups"]),
                               primary_tool_votes=sum(bool(c.get("vote") and c.get("instrument_weight"))
                                                      for c in audit["assessments"].values()),
                               decision_outcome=audit["outcome"],format_degraded=int(report["format_degraded"]),
                               purification_rounds=len(report["purification"]["rounds"]))
                    for src in (report["image"]["rendering"], report["evidence_stats"]):
                        row.update({k:src[k] for k in columns if k in src})
                if args.binary:
                    choice = report["binary_comparison"]
                    row.update(binary_label=choice["label"], binary_basis=choice["basis"])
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
