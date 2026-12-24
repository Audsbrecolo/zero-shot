"""Image-local checks, independent of labels and of the wording of model explanations."""

import re

from .evidence_schema import relevance
from .reliability_tool import MIN_CONTEXT, MIN_RELIABILITY, assess, available_mean, fact_tier

VERIFY_EXTRA = (
    "\n逐条增加 basis 字段，选 artifact（有局部生成痕迹及同图参照）、"
    "provenance（有常规采集或绘图机制的正面特征）、ordinary（正常或无异常）、"
    "unknown（不能归因）。仅凭排版正常、内容正确、OCR 正确或自然纹理选 ordinary。"
    "单一科学错误、人工制图也可能出现的错字不能单独归因。"
    "按每条的 candidate_ids 核对工具数值，只引用直接验证该事实的记录，位置重叠不等于支持。"
    "文字位置核验只检查位置，不能据此断定字形异常或来源。"
)
# Compatibility with saved observations that predate the explicit, verbatim anchor.
QUOTED = re.compile(r"""['"“‘「]([A-Za-z][A-Za-z0-9_-]{3,})['"”’」]""")


def location_check(item, info):
    """Cross-role text check. Outside-only hits flag uncertainty, never prove absence."""
    anchor = item.get("anchor")
    words = list(dict.fromkeys(([anchor] if anchor else []) + QUOTED.findall(item["finding"])))
    if not words:
        return {}
    result = {}
    for word in words:
        hits = []
        for source, tokens in (
            ("encoding.ocr", info.get("encoding", {}).get("ocr", [])),
            ("text_edge_measurement.words", info.get("text_edge_measurement", {}).get("words", [])),
        ):
            for n, token in enumerate(tokens):
                if token.get("text") != word or token.get("confidence", 0) < 0.8:
                    continue
                x, y, u, v = token["box"]
                if x >= u or y >= v:
                    continue
                inside = any(a < u and c > x and b < v and d > y
                             for a, b, c, d in item["boxes_xyxy"])
                hits.append(dict(ref=f"{source}[{n}]", box=token["box"], inside=inside))
        if hits:
            status = "overlap" if any(hit["inside"] for hit in hits) else "outside_only"
            result[word] = dict(status=status, hits=hits)
    return result


def candidates_for(item, facts):
    ranked = [(relevance(item, f), k) for k, f in facts.items() if item["role"] == f["role"]]
    return [k for score, k in sorted(ranked, key=lambda x: (
        x[1] != item.get("origin_fact"), not facts[x[1]]["reliable"], -x[0]
    )) if score >= 0]


def evaluate(item, reading, raw, history, facts, positions, *, graded=False):
    """Return effective review and assessment. Never mutate a cached model response."""
    review = dict(raw)
    original = raw["direction"]
    basis = raw.get("basis", "unknown")
    expected = {"provenance": "real", "artifact": "ai_generated"}.get(basis)
    if original != expected or raw["alternative_status"] != "ruled_out":
        review["direction"] = "neutral"
    if item["role"] == "generation_trace":
        review["direction"] = "neutral"
    result = assess(item, reading, review, history, facts, graded=graded)
    issues, parts = result["issues"], result["components"]
    conflict = any(v["status"] == "outside_only" for v in positions.values())
    refs = review["source_ids"]
    # OCR existence, a hint, an axis type or an entire panel cannot certify an anomaly.
    matched = [k for k in refs if facts[k]["reliable"] and relevance(item, facts[k]) > 0]
    supported = bool(matched) and len(matched) == len(refs) and review["tool"] == "supports"
    origin = item.get("origin_fact") or ""
    aggregate = ".render." in origin or any(".render." in ref for ref in refs)
    if ".probe." in origin or ".render." in origin or ".trace." in origin:
        # Different tools may overlap spatially. A nearby OCR result cannot confirm
        # a count or endpoint. A probe alone is at most one weak source of support.
        supported = supported and origin in matched
    if not supported and (aggregate or ".probe." in origin):
        review["direction"] = "neutral"
    if review["tool"] == "supports" and not supported and "tool" not in issues:
        issues.append("tool")
    if conflict:
        issues.append("location")
    full = item["boxes_xyxy"] == [[0, 0, *item["original_size"]]]
    if item.get("comparison_boxes") and reading["visible"]:
        parts["localization"] = 1.0
    precise = parts["localization"] == 1 and not full
    if review["direction"] != "neutral" and not precise and not supported:
        if graded:
            review["direction"] = "neutral"
        else:
            issues.append("localize")
    parts["localization"] = 0.0 if conflict or full else parts["localization"]
    parts["tool"] = None if graded and review["tool"] == "na" else float(supported)
    if graded:
        reliability = round(available_mean(parts.values()), 4)
        # A visual observation without a supporting measurement needs two
        # consecutive independent reads, even if the first one scored 1.0.
        if review["tool"] == "na" and review["status"] == "keep" and not (
            history and history[-1]["reading"]["visible"]
            and history[-1]["review"]["visual"] == "agree"
            and history[-1]["review"]["status"] != "drop"
            and not history[-1].get("assessment", {}).get("refuted")
        ):
            issues.append("repeat_read")
    else:
        reliability = round(sum(v or 0.0 for v in parts.values()) / 4, 4)
    if result["refuted"]:
        reliability = 0.0
    tier = fact_tier(reliability)
    threshold = MIN_CONTEXT if graded else MIN_RELIABILITY
    if reliability < threshold and "reliability" not in issues:
        issues.append("reliability")
    if issues and result["status"] != "drop":
        result["status"] = "unsure"
    if graded:
        result["fact_tier"] = tier if result["status"] == "keep" else result["status"]
        if tier in ("context", "unsure") or result["status"] != "keep":
            review["direction"] = "neutral"
    # A strong claim needs a measured discrepancy. The final applicability audit
    # may lower this cap. It cannot promote ordinary observations to source votes.
    # A single numerical inconsistency may be a plotting mistake. Only the
    # measured glyph comparison can qualify here, with a corroborating review.
    strong = not aggregate and ".probe." not in origin and basis == "artifact" and any(
        (".glyph." in k and facts[k]["value"].get("contour_changed"))
        for k in matched
    )
    disc = 0.0
    if review["direction"] != "neutral" and result["status"] == "keep":
        disc = 1.0 if supported and strong and precise and (not graded or tier == "strong") else 0.5
    result.update(reliability=reliability, discrimination=disc, reward=round(reliability * disc, 4),
                  proposed_direction=original, direction=review["direction"], location_check=positions,
                  matched_sources=matched, origin_fact=item.get("origin_fact"))
    return review, result


def finalize(decisions):
    """A graph suppression overrides all prior positive source rewards."""
    for d in decisions.values():
        if d["status"] != "keep":
            d.update(reward=0.0, discrimination=0.0)
            if "fact_tier" in d:
                d.update(fact_tier=d["status"], direction="neutral", instrument_vote=False)


def stop_reason(events, decision):
    """Ignore changed phrasing, turn numbering and repeated model agreement."""
    def signature(e):
        v = e["review"]
        return (e["reading"]["visible"], v["visual"], v["tool"], v["alternative_status"],
                v["direction"], v.get("basis"), tuple(e["after_graph"]["issues"]),
                bool(e["assessment"].get("matched_sources")))

    if "conflict" in decision["issues"]:
        return None
    if len(events) > 1 and signature(events[-1]) == signature(events[-2]):
        return "no_new_information"
    last = events[-1]["review"]
    if (last["direction"] == "neutral" and last["alternative_status"] == "na"
            and not set(decision["issues"]).intersection({"location", "tool", "reading"})):
        return "no_source_basis"
    return None
