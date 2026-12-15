"""Process checks, not trained probabilities. No target labels or dataset statistics."""

from .evidence_fusion import sufficient


def evaluate(result, cards, summary, blocked, cf, stability, options):
    ids, label = result["evidence_ids"], result["label"]
    opponents = {k for k, v in summary["groups"].items() if len(v) == 1 and label not in v}
    addressed = {cards[i]["group"] for i in result["counter_ids"]}
    # Check that the strongest alternative has been considered, not the length of the explanation.
    strongest = max((max(summary["groups"][g].values()) for g in opponents), default=0)
    considered = any(g in addressed and max(summary["groups"][g].values()) == strongest for g in opponents)
    checks = {
        "grounding": bool(ids) and all(cards[i]["vote"] == label for i in ids),
        "sufficiency": sufficient(cards, ids, label, summary),
        "independence": len({cards[i]["group"] for i in ids}) == len(ids),
        "conflict": not blocked and (not opponents or considered),
        "alternatives": bool(result.get("alternative_analysis"))
        and all(cards[i]["alternative_status"] == "ruled_out" for i in ids),
        "weighted_support": summary["support"][label] >= max(summary["support"].values())
        if options.evidence_fusion
        else None,
        "faithfulness": cf["sufficient"] if cf else None,
        "text_agreement": cf["comparable"]
        if cf and cf["tests"]["reference"]["result"]["label"] != "uncertain"
        else None,
        "neutral_control": cf["control_stable"] if cf else None,
        "order_stable": stability["order_stable"] if stability else None,
    }
    available = [value for value in checks.values() if value is not None]
    return dict(
        checks=checks,
        score=round(sum(available) / len(available), 4),
        failed=[name for name, passed in checks.items() if passed is False],
    )
