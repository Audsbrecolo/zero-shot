"""命令行入口。例：python detect.py "real/experiment figure/2308.14409_fig4.png" --out results/chart.json"""

import argparse
import sys
from pathlib import Path

from science_image import checkpoints, policy
from science_image.checkpoints import save_report
from science_image.decision import add_arguments, from_args
from science_image.model import MODEL, HttpModel, LocalModel

LABELS = {"real": "倾向真实来源", "ai_generated": "倾向 AI 生成", "partial_ai": "倾向局部 AI 编辑", "uncertain": "证据不足"}


def print_evidence(report, show_all):
    stats = report.get("evidence_stats")
    if stats:
        roles = {"encoding": "数据与视觉编码", "connections": "流程与连接", "notation": "文字与符号",
                 "panels": "面板与对应关系", "generation_trace": "生成痕迹"}
        roles = report.get("agent_names", roles)
        counts = "，".join(f"{roles.get(k, k)} {n}" for k, n in stats["by_role"].items())
        print(f"候选 {stats['candidates']} 条（{counts}）")
        print(f"保留 {stats['keep']}，存疑 {stats['unsure']}，剔除 {stats['drop']}"
              f"（含合并重复 {stats['duplicates']}），裁决引用 {stats['cited']}。")
    cited = set(report["verdict"]["evidence_ids"])
    reviews = {r["id"]: r for r in report["reviews"]}
    labels = {"keep": "保留", "unsure": "存疑", "drop": "剔除"}
    for e in report["candidates"]:
        key = e["id"]
        if show_all:
            row = reviews[key]
            status = labels[row["status"]] + ("，已引用" if key in cited else "")
            score = f" 评分 {row['reward']:.3f}" if "reward" in row else ""
            if "fact_reward" in row:
                score = f" 事实 {row['fact_reward']:.3f} 来源 {row['source_reward']:.3f}"
            print(f"  {key} [{status}]{score} · {e['location']} · {e['finding']} · {row['reason']}")
        elif key in cited:
            print(f"  {key} · {e['location']} · {e['finding']}")


def main():
    parser = argparse.ArgumentParser(description="判断单张科学图片的来源，并给出可复核的证据。")
    parser.add_argument("image", type=Path, help="一张 PNG、JPEG 或单页 TIFF 等图片的路径")
    parser.add_argument("--backend", choices=("local", "api"), default="local", help="默认直接在 GPU 上加载模型")
    parser.add_argument("--mode", choices=("agents", "direct"), default="agents", help="五角色流程或单次看图对照")
    parser.add_argument("--profile", choices=("paper", "microscopy"), default="paper",
                        help="默认识别论文图表、示意图与总览图；显微原图可选 microscopy")
    parser.add_argument("--binary", action="store_true", help="附加实验性真实/AI 二选一；保留原裁决")
    parser.add_argument("--model", default=MODEL, help="模型 ID、本地权重目录，或服务设置的模型别名")
    parser.add_argument("--encoding-tools", action="store_true", help="启用数据与视觉编码角色的图表规划和测量")
    parser.add_argument("--encoding-lora", help="仅用于数据与视觉编码的本地 PEFT 目录或 API 服务端 LoRA 别名，自动启用工具")
    parser.add_argument("--encoding-ocr", choices=("tesseract", "paddle"), default="tesseract")
    parser.add_argument("--pp-chart2table", action="store_true", help="在几何还原表外增加 PP-Chart2Table 读数")
    parser.add_argument("--connections-tools", action="store_true", help="启用流程与连接关系角色的路径规划和测量")
    parser.add_argument("--connections-lora", help="流程角色专属的本地 PEFT 目录或 API 服务端别名，自动启用连接工具")
    parser.add_argument("--connections-ocr", choices=("tesseract", "paddle"), default="tesseract")
    parser.add_argument("--notation-tools", action="store_true", help="启用文字与符号的局部规划和测量")
    parser.add_argument("--notation-lora", help="文字角色专属的本地 PEFT 目录或 API 别名，自动启用文字工具")
    parser.add_argument("--notation-ocr", choices=("tesseract", "paddle"), default="tesseract")
    parser.add_argument("--pp-formula", action="store_true", help="对选中的公式区域增加 PP-FormulaNet-S 读数")
    parser.add_argument("--panels-tools", action="store_true", help="启用面板定位、对应关系和局部匹配")
    parser.add_argument("--panels-lora", help="面板角色的本地 PEFT 目录或 API 别名，自动启用面板工具")
    parser.add_argument("--panels-ocr", choices=("tesseract", "paddle"), default="tesseract")
    parser.add_argument("--purify", action="store_true", help="启用论文插图的零样本证据自净化")
    parser.add_argument("--feedback-rounds", type=int, choices=(0, 1, 2),
                        help="自净化初次核验后最多追加的复查轮数，默认 2")
    parser.add_argument("--show-evidence", action="store_true", help="显示全部候选及复核结论，包括未引用的观察")
    add_arguments(parser)
    trace = parser.add_mutually_exclusive_group()
    trace.add_argument("--trace-tools", action="store_true", help="向论文插图复核流程加入中性的生成痕迹线索")
    trace.add_argument("--trace-only", action="store_true", help="仅测量生成痕迹，不加载多模态大模型、不判断来源")
    parser.add_argument("--trace-ocr", action="store_true", help="仅配合 --trace-only，用 Tesseract 定位并遮挡文字")
    parser.add_argument("--aeroblade", action="store_true", help="启用生成痕迹分支及 AEROBLADE，默认使用 SD1")
    parser.add_argument("--aeroblade-ae", action="append", metavar="MODEL",
                        help="指定 sd1、sd2、kd21 或本地自编码器目录，可重复指定，自动启用 AEROBLADE")
    parser.add_argument("--aeroblade-device", choices=("cpu", "cuda"), help="自编码器设备，默认 CPU")
    parser.add_argument("--aeroblade-max-side", type=int, help="重建图像长边上限，默认 512 像素")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="API 服务的 /v1 地址")
    parser.add_argument("--out", type=Path, help="保存完整 JSON 报告的路径")
    policy.add_policy(parser)
    checkpoints.add_arguments(parser)
    args = parser.parse_args()
    try:
        args.policy = policy.resolve(args)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        from science_image.pipeline import run
        from science_image.views import ImageViews

        decision_options = from_args(args)
        if decision_options is not None:
            args.purify = True
        if args.out and args.out.resolve() == args.image.resolve():
            raise ValueError("报告和输入图片需要使用不同路径。")
        enabled = bool(args.encoding_tools or args.encoding_lora or args.pp_chart2table or args.encoding_ocr == "paddle")
        links = bool(args.connections_tools or args.connections_lora or args.connections_ocr == "paddle")
        notes = bool(args.notation_tools or args.notation_lora or args.notation_ocr == "paddle" or args.pp_formula)
        panel_tools = bool(args.panels_tools or args.panels_lora or args.panels_ocr == "paddle")
        agent_tools = enabled or links or notes or panel_tools
        use_ae = args.aeroblade or bool(args.aeroblade_ae)
        if args.feedback_rounds is not None and not args.purify:
            raise ValueError("--feedback-rounds 需要 --purify。")
        if args.purify and (args.mode != "agents" or args.profile != "paper" or args.trace_only):
            raise ValueError("--purify 仅用于 paper + agents，不能与 --trace-only 同用。")
        if args.show_evidence and (args.trace_only or args.mode != "agents"):
            raise ValueError("--show-evidence 需要多角色取证流程。")
        if not use_ae and (args.aeroblade_device or args.aeroblade_max_side is not None):
            raise ValueError("指定重建设备或尺寸时请启用 --aeroblade。")
        if args.trace_ocr and not args.trace_only:
            raise ValueError("--trace-ocr 仅用于 --trace-only，联合检测时会复用已启用角色的定位结果。")
        if args.trace_only and (agent_tools or args.binary):
            raise ValueError("--trace-only 只做像素测量，不能与角色工具、LoRA 或 --binary 同用。")
        if (agent_tools or args.trace_tools or args.trace_only or use_ae) and (args.mode != "agents" or args.profile != "paper"):
            raise ValueError("论文插图工具和专属 LoRA 仅用于 paper + agents。")
        if enabled:
            from science_image import encoding  # Check tool dependencies before loading the model.
        if links:
            from science_image import connections
        if notes:
            from science_image import notation
        if panel_tools:
            from science_image import panels
        if args.policy == "render_four" and args.out is None:
            args.out = Path("results/render_four") / (args.image.name + ".json")
        views = ImageViews(args.image, profile=args.profile)
        checkpoint = None
        if not args.trace_only:
            checkpoint = checkpoints.for_image(views, args, args.out)
            print(f"断点目录：{checkpoint.path}", file=sys.stderr, flush=True)
            previous = checkpoint.completed()
            if previous is not None:
                print("恢复已完成的检测，跳过模型加载。", file=sys.stderr)
                return show_report(previous, args)
        aeroblade = None
        if use_ae:
            from science_image.generation_trace.aeroblade_tool import AeroBlade
            print("正在准备 AEROBLADE 自编码器与 LPIPS 权重…", file=sys.stderr, flush=True)
            aeroblade = AeroBlade(models=args.aeroblade_ae or ["sd1"], device=args.aeroblade_device or "cpu",
                                  max_side=512 if args.aeroblade_max_side is None else args.aeroblade_max_side)
        if args.trace_only:
            from science_image.generation_trace import measure
            if args.trace_ocr:
                from science_image import encoding
                plan = dict(chart="other", x_scale="none", y_scale="none", plot=[0, 0, 1000, 1000],
                            colorbar=None, tools=["ocr"])
                text_regions = encoding.measure(views.image, plan)
                if text_regions["warnings"]:
                    raise RuntimeError("文字遮罩测量失败，" + "，".join(text_regions["warnings"]))
                views.info["encoding"] = text_regions
                if not text_regions.get("ocr"):
                    print("未定位到文字框，本图只做像素测量。", file=sys.stderr)
            result = measure(views.image, views.info, aeroblade=aeroblade)
            views.info["generation_trace"] = result
            counts = result["summary"]
            if "aeroblade" in result:
                for row in result["aeroblade"]["models"]:
                    print(f"AEROBLADE {row['name']} 的 LPIPS-VGG 第二层重建误差为 {row['error']:.7g}")
            print(f"纹理状态 {result.get('texture_status', result['status'])}，有效图块 {counts['measured']}/{counts['sampled']}，"
                  f"待复核线索 {counts['candidates']} 条。未调用多模态大模型，未判断来源。")
            if args.out:
                save_report({"mode": "trace_only", "calls": 0, "image": views.info}, args.out)
                print(f"完整报告：{args.out}")
            return 0
        print("正在准备视觉模型…", file=sys.stderr, flush=True)
        adapters = dict(encoding_lora=args.encoding_lora, connections_lora=args.connections_lora,
                        notation_lora=args.notation_lora, panels_lora=args.panels_lora)
        if args.backend == "local":
            model = LocalModel(args.model, **adapters)
        else:
            model = HttpModel(args.model, args.base_url, **adapters)
        report = run(views, model, lambda stage: print("正在执行：" + stage, file=sys.stderr, flush=True), mode=args.mode,
                     binary=args.binary, encoding_tools=enabled, encoding_ocr=args.encoding_ocr,
                     pp_table=args.pp_chart2table, connections_tools=links, connections_ocr=args.connections_ocr,
                     notation_tools=notes, notation_ocr=args.notation_ocr, pp_formula=args.pp_formula,
                     panels_tools=panel_tools, panels_ocr=args.panels_ocr, trace_tools=args.trace_tools,
                     aeroblade=aeroblade, purify=args.purify,
                     feedback_rounds=2 if args.feedback_rounds is None else args.feedback_rounds,
                     decision_options=decision_options, checkpoint=checkpoint, policy=args.policy)
        return show_report(report, args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"检测失败：{exc}", file=sys.stderr)
        return 1


def show_report(report, args):
    if args.out:
        save_report(report, args.out)
        if report.get("policy") == "render_four":
            from science_image.evidence_log import save_evidence
            print(f"逐条记录 {save_evidence(report, args.out)}")
            r = report["image"]["rendering"]
            print(f"可比区域 {r['comparable_regions']}，Q10×1000 {r['repeat_score_x1000']}，"
                  f"边缘窗口 {r['edge_count']}，波动中位数 {r['edge_std']}")
    verdict = report["verdict"]
    print(f"判断：{LABELS[verdict['label']]}\n依据：{verdict['explanation']}")
    print_evidence(report, args.show_evidence)
    if "decision" in report:
        audit = report["decision"]
        if "adaptive" in audit:
            print("主动裁决 · 复测后方向分（非概率）", audit["adaptive"].get("fusion", {}).get("score"),
                  audit["outcome"])
        else:
            print(f"增强裁决 · 来源支持分（非概率） {audit['fusion']['support']}")
        if audit["reward"]:
            reward = audit["reward"]
            print(f"裁决检查通过比例 {reward['score']:.1%}，未通过项 {reward['failed']}")
    if args.binary:
        choice = report["binary_comparison"]
        print(f"实验二选一：{LABELS[choice['label']]}。{choice['explanation']}")
    if args.out:
        print(f"完整报告：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
