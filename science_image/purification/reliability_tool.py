"""Fixed process feedback for this image only. No labels or learned state."""

from statistics import mean

MIN_RELIABILITY = 0.75
MIN_WEAK = 0.50
MIN_CONTEXT = 0.30
DUPLICATE_PENALTY = 0.2
REFUTATION_PENALTY = 0.5


def fact_tier(score):
    if score >= MIN_RELIABILITY:
        return "strong"
    if score >= MIN_WEAK:
        return "weak"
    return "context" if score >= MIN_CONTEXT else "unsure"


def available_mean(parts):
    # A measured zero is informative. An inapplicable check has no denominator.
    return mean(v for v in parts if v is not None)


def assess(item, reading, review, history, facts, *, graded=False):
    visible = reading["visible"]
    localized = "box1000" in item or item["region"].startswith(("TEXT", "CONNECT", "FOCUS", "GAP"))
    loc = (1.0 if localized else 0.5) if visible else 0.0
    comparisons = [h["review"]["visual"] for h in history if h["reading"]["visible"]]
    if visible:
        comparisons.append(review["visual"])
    valid = [v for v in comparisons if v != "unclear"]
    stability = valid.count("agree") / len(valid) if valid else None
    refs = review["source_ids"]
    usable = any(facts[k]["reliable"] for k in refs)
    tool = review["tool"]
    tool_score = None
    if tool != "na" and refs:
        tool_score = {"supports": 1.0, "contradicts": 0.0, "unclear": 0.5}[tool] if usable else 0.5
    alt = review["alternative_status"]
    scientific = {"ruled_out": 1.0, "unresolved": 0.5, "explains": 0.0, "na": None}[alt]
    parts = dict(localization=loc, tool=tool_score, stability=stability, scientific=scientific)
    score = available_mean(parts.values())
    # In graded mode a normal explanation affects attribution, not fact validity.
    # Grounding evaluates the score after verifying locations and references.
    refuted = visible and review["visual"] == "disagree" and usable and tool == "contradicts"
    penalty = REFUTATION_PENALTY if refuted else 0.0
    issues = []
    if not visible or review["visual"] != "agree":
        issues.append("reading")
    if tool in ("contradicts", "unclear") or (tool == "supports" and not usable):
        issues.append("tool")
    if not graded and (alt == "unresolved" or (alt == "na" and review["direction"] != "neutral")):
        issues.append("alternative")
    if (not graded and score < MIN_RELIABILITY) or review["status"] == "unsure":
        issues.append("reliability")
    status = review["status"]
    if refuted or (not graded and alt == "explains"):
        status = "drop"
    elif status != "drop" and issues:
        status = "unsure"
    return dict(
        status=status,
        issues=issues,
        components=parts,
        refuted=refuted,
        penalties={"duplicate": 0.0, "refutation": penalty},
        reward=round(score - penalty, 4),
    )


def merged(result, representative):
    result["status"] = "drop"
    result["duplicate_of"] = representative
    result["penalties"]["duplicate"] = DUPLICATE_PENALTY
    result["reward"] = round(result["reward"] - DUPLICATE_PENALTY, 4)
