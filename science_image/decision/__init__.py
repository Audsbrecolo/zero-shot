"""Opt-in, inference-only adjudication for scientific figures."""

import argparse
from dataclasses import dataclass

FEATURES = {
    "evidence_fusion": "按证据组融合可靠性、适用性与来源判别力",
    "hypothesis_reasoning": "在各自独立的上下文中检查竞争假设",
    "conflict_resolution": "区分关键冲突和外围冲突，允许定向复测",
    "counterfactual": "只用证据记录做保留、移除对照",
    "decision_reward": "使用可审计的裁决质量检查约束主输出",
    "stability_check": "在困难样本中检查顺序与弱证据扰动",
}


@dataclass(frozen=True)
class DecisionOptions:
    scope: str = "binary"
    rounds: int = 1
    evidence_fusion: bool = True
    hypothesis_reasoning: bool = True
    conflict_resolution: bool = True
    counterfactual: bool = True
    decision_reward: bool = True
    stability_check: bool = True
    render_judge: str = "adaptive"
    purification_mode: str = "active"

    def __post_init__(self):
        if self.purification_mode not in ("active", "standard"):
            raise ValueError("未知自净化模式。")
        if self.render_judge not in ("strict", "adaptive", "evidence"):
            raise ValueError("未知的渲染裁决模式。")
        if self.scope not in ("binary", "aegis"):
            raise ValueError("裁决范围只能为 binary 或 aegis。")
        if type(self.rounds) is not int or self.rounds not in (0, 1):
            raise ValueError("裁决额外复查轮数只能为 0 或 1。")
        if any(type(getattr(self, key)) is not bool for key in FEATURES):
            raise ValueError("裁决功能开关必须使用布尔值。")

    @property
    def labels(self):
        return ("real", "ai_generated") + (("partial_ai",) if self.scope == "aegis" else ())


def add_arguments(parser):
    group = parser.add_argument_group("裁决实验")
    group.add_argument(
        "--decision",
        choices=("baseline", "enhanced"),
        help="默认 baseline。enhanced 开启完整裁决并自动启用自净化",
    )
    group.add_argument("--purification-mode", choices=("active", "standard"), default="active",
                       help="render_four 使用主动补证或旧版反馈对照")
    group.add_argument("--render-judge", choices=("strict", "adaptive"), default="adaptive",
                       help="仅 render_four 二分类生效。adaptive 主动裁决，strict 对照旧门槛。")
    group.add_argument("--decision-scope", choices=("binary", "aegis"), help="aegis 单列局部 AI 编辑")
    group.add_argument(
        "--decision-rounds", type=int, choices=(0, 1), help="在自净化之外追加的定向复查上限，默认 1"
    )
    for key, help_text in FEATURES.items():
        group.add_argument(
            "--" + key.replace("_", "-"), action=argparse.BooleanOptionalAction, default=None, help=help_text
        )


def from_args(args):
    overrides = {key: getattr(args, key) for key in FEATURES if getattr(args, key) is not None}
    if (
        args.decision != "enhanced"
        and not overrides
        and args.decision_scope is None
        and args.decision_rounds is None
    ):
        return None
    if args.decision == "baseline" or args.mode != "agents" or args.profile != "paper" or args.trace_only:
        raise ValueError("增强裁决仅适用于 paper + agents，不兼容 baseline 和 --trace-only。")
    # Named preset enables all. Bare positive switches select only the requested ablation.
    default = args.decision == "enhanced" or not any(overrides.values())
    flags = {k: overrides.get(k, default) for k in FEATURES}
    if args.decision_rounds is not None:
        if overrides.get("conflict_resolution") is False:
            raise ValueError("--decision-rounds 需要开启冲突仲裁。")
        flags["conflict_resolution"] = True
    return DecisionOptions(
        scope=args.decision_scope or "binary",
        purification_mode=getattr(args, "purification_mode", "active"),
        render_judge=getattr(args,"render_judge","adaptive"),
        rounds=1 if args.decision_rounds is None else args.decision_rounds,
        **flags,
    )
