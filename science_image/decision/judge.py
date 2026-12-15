"""Coordinate the enhanced decision, keeping model suggestions and enforced outcomes separate."""

from dataclasses import asdict

from ..evidence import pack
from ..prompts import ENHANCED_VERDICT
from . import (
    applicability_tool,
    counterfactual_tool,
    decision_reward,
    hypothesis_agent,
    stability_tool,
)
from .decision_schema import abstain, parse_decision
from .evidence_fusion import fuse, present, sufficient, summarize


def adjudicate(views, candidates, reviews, log, ask, resolver):
    options = resolver.options
    assessed = applicability_tool.assess(views, candidates, reviews, log, ask, options)
    cards = fuse(assessed, log, options)
    summary = summarize(cards, options.labels)
    blocked = resolver.blocking(log["unresolved_conflicts"], cards)
    audit = dict(
        settings=asdict(options),
        assessments=assessed,
        eligible_ids=list(cards),
        fusion=summary,
        conflicts=resolver.cases,
        blocking=blocked,
        hypotheses=[],
        counterfactual=None,
        stability=None,
        reward=None,
    )

    def finish(result, reason):
        audit["outcome"] = reason
        return {k: result[k] for k in ("label", "evidence_ids", "explanation")}, audit

    if blocked:
        return finish(abstain("仍有可能改变来源判断的事实冲突。"), "critical_conflict")

    def decide(stage, subset, images, arguments):
        totals = summarize(subset, options.labels)
        if not any(totals["support"].values()):
            return abstain("缺少可独立支持来源的证据组。")
        payload = dict(
            labels=[*options.labels, "uncertain"],
            evidence=present(subset, options, evidence_only=not images),
            hypotheses=arguments,
        )
        if options.evidence_fusion:
            payload["support"] = totals["support"]
        prompt = ENHANCED_VERDICT + (
            " 本轮仅可依据给出的文字记录，不得想象图片或遗漏内容。" if not images else ""
        )
        response = ask(
            stage, prompt + pack(payload), images, lambda obj: parse_decision(obj, subset, options.labels)
        )
        if response["label"] != "uncertain" and not sufficient(
            subset, response["evidence_ids"], response["label"], totals
        ):
            return abstain("引用依据不足，需要一组适用且有较强判别力的证据或两组独立方向性依据。")
        return response

    images = [views.overview]
    if options.hypothesis_reasoning and summary["groups"]:
        audit["hypotheses"] = hypothesis_agent.examine(ask, cards, images, options)
    if not any(summary["support"].values()):
        return finish(abstain("仅有中性线索、归因有争议或缺少符合范围的证据。"), "no_support")
    initial = decide("增强来源裁决", cards, images, audit["hypotheses"])
    audit["initial"] = initial
    if initial["label"] == "uncertain":
        return finish(initial, "insufficient")
    if options.counterfactual:
        audit["counterfactual"] = counterfactual_tool.check(cards, initial, decide)
    if options.stability_check and stability_tool.difficult(cards, summary, resolver.cases, initial):
        audit["stability"] = stability_tool.check(cards, audit["hypotheses"], images, initial, decide)
    if options.decision_reward:
        reward = decision_reward.evaluate(
            initial, cards, summary, blocked, audit["counterfactual"], audit["stability"], options
        )
        audit["reward"] = reward
        if reward["failed"]:
            failed = "、".join(reward["failed"])
            return finish(
                abstain(f"裁决未通过以下证据质量检查（{failed}），暂不判定来源。"), "reward_rejected"
            )
    return finish(initial, "accepted")
