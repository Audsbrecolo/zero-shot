"""One-factor-at-a-time perturbations. Never pass the first verdict to the model."""


def difficult(cards, summary, cases, initial):
    return bool(
        cases
        or summary["disputed"]
        or len([s for s in summary["support"].values() if s]) > 1
        or len(initial["evidence_ids"]) <= 1
        or any(
            c["vote"] and (c["discrimination"] == "weak" or c["applicability"] == "limited")
            for c in cards.values()
        )
    )


def check(cards, reports, images, initial, decide):
    tests = {}
    if len(cards) > 1:
        tests["record_order"] = decide(
            "稳定性 证据顺序", dict(reversed(list(cards.items()))), images, reports
        )
    if len(reports) > 1:
        tests["hypothesis_order"] = decide("稳定性 假设顺序", cards, images, list(reversed(reports)))
    # Never leave an old hypothesis summary in the context when changing the available evidence.
    reduced = {
        i: c
        for i, c in cards.items()
        if c["applicability"] == "applicable" and c["discrimination"] == "strong"
    }
    if reduced and len(reduced) != len(cards):
        control = decide("稳定性 无假设对照", cards, images, []) if reports else initial
        test = decide("稳定性 弱证据移除", reduced, images, [])
        weak = dict(reference=control, result=test, changed=test["label"] != control["label"])
    else:
        weak = None
    return dict(
        tests=tests,
        weak_removal=weak,
        order_stable=all(r["label"] == initial["label"] for r in tests.values()) if tests else None,
    )
