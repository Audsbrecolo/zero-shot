"""Evidence-only comparisons. Exclude pixels, prior verdicts, full-set scores and hypothesis reports."""


def check(cards, initial, decide):
    cited = {cards[key]["group"] for key in initial["evidence_ids"]}
    other = {c["group"] for c in cards.values()} - cited
    # For the control never suppress contrary evidence. Remove only wholly neutral groups.
    neutral = other - {c["group"] for c in cards.values() if c["vote"]}
    variants = {
        "reference": cards,
        "only_cited": {k: c for k, c in cards.items() if c["group"] in cited},
        "without_cited": {k: c for k, c in cards.items() if c["group"] not in cited},
    }
    if neutral:
        variants["without_neutral"] = {k: c for k, c in cards.items() if c["group"] not in neutral}
    cache, tests = {}, {}
    for name, subset in variants.items():
        keys = tuple(subset)
        reused = keys in cache
        if not reused:
            cache[keys] = decide("证据对照 " + name, subset, [], [])
        tests[name] = dict(ids=list(subset), result=cache[keys], reused=reused)
    base = tests["reference"]["result"]["label"]
    comparable = base == initial["label"]
    return dict(
        tests=tests,
        comparable=comparable,
        sufficient=tests["only_cited"]["result"]["label"] == base if comparable and other else None,
        sensitive=tests["without_cited"]["result"]["label"] != base if comparable else None,
        control_stable=tests["without_neutral"]["result"]["label"] == base
        if comparable and neutral
        else None,
    )
