"""Measure support once per dependency component. The resulting utilities are not probabilities."""

from collections import defaultdict

APPLICABILITY = {"applicable": 1.0, "limited": 0.5, "unusable": 0.0}
DISCRIMINATION = {"strong": 1.0, "weak": 0.5, "none": 0.0}


def components(log):
    # Include suppressed duplicates as bridges. Reuse of an actual reading is still a
    # dependency if the references differ in a later verification round.
    parent = {key: key for key in log["history"]}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[root(a)] = root(b)

    for edge in log["relations"]:
        if edge["kind"] in ("duplicate", "dependency", "interpretation"):
            union(edge["left"], edge["right"])
    seen = {}

    def link(i, source):
        # Native shape and edge statistics share a rasterization process.
        # Neither the two summaries nor their sensitivity controls get two votes.
        group = "notation.0.render" if source.startswith("notation.0.render.") else source
        union(i, seen.setdefault(group, i))

    for i, events in log["history"].items():
        for event in events:
            source = event.get("assessment", {}).get("origin_fact")
            if source:
                link(i, source)
            for source in event["review"]["source_ids"]:
                link(i, source)
    groups = defaultdict(list)
    for i in parent:
        groups[root(i)].append(i)
    return {i: members for members in groups.values() for i in members}


def direction(card, options):
    if card["applicability"] == "unusable" or card["discrimination"] == "none":
        return None
    vote = card["direction"]
    if vote not in ("real", "ai_generated"):
        return None
    if options.scope == "aegis":
        if card["scope"] == "local":
            return "partial_ai" if vote == "ai_generated" else None
        if card["scope"] != "global":
            return None
    return vote


def fuse(cards, log, options):
    linked = components(log)
    relations = defaultdict(list)
    for edge in log["relations"]:
        a, b, kind = edge["left"], edge["right"], edge["kind"]
        relations[a].append(dict(other=b, kind=kind))
        relations[b].append(dict(other=a, kind=kind))
    for i, c in cards.items():
        related = linked.get(i, [i])
        c.update(
            related_ids=related, relations=relations[i], group="G_" + related[0], vote=direction(c, options)
        )
        c["weight"] = 0.0
        if c["vote"]:
            c["weight"] = (
                round(
                    c["reliability"]
                    * APPLICABILITY[c["applicability"]]
                    * DISCRIMINATION[c["discrimination"]]
                    * c.get("instrument_weight", 1.0),
                    4,
                )
                if options.evidence_fusion
                else 1.0
            )
    return {i: c for i, c in cards.items() if c["applicability"] != "unusable"}


def summarize(cards, labels):
    groups = {}
    for c in cards.values():
        if not c["vote"]:
            continue
        g = groups.setdefault(c["group"], {})
        g[c["vote"]] = max(g.get(c["vote"], 0.0), c["weight"])
    # Opposed interpretations of one observation are explicitly disputed and never count twice.
    totals = {
        label: round(sum(g.get(label, 0) for g in groups.values() if len(g) == 1), 4) for label in labels
    }
    return dict(groups=groups, support=totals, disputed=[k for k, v in groups.items() if len(v) > 1])


def sufficient(cards, ids, label, summary):
    # No isolated weak observation or contested group can establish provenance on its own.
    support = [
        cards[i]
        for i in ids
        if cards[i]["vote"] == label
        and cards[i]["group"] not in summary["disputed"]
        and cards[i]["weight"] > 0
    ]
    return (
        any(c["discrimination"] == "strong" and c["applicability"] == "applicable" for c in support)
        or len({c["group"] for c in support}) >= 2
    )


def present(cards, options, *, evidence_only=False):
    """Only show local IDs, with no links to omitted, unreviewed or disputed facts outside the subset."""
    names = {key: f"G{n}" for n, key in enumerate(sorted({c["group"] for c in cards.values()}), 1)}
    rows = []
    for c in cards.values():
        row = {k: v for k, v in c.items() if k not in ("related_ids", "direction", "source_ids")}
        row["group"] = names[c["group"]]
        row["relations"] = [link for link in c["relations"] if link["other"] in cards]
        if evidence_only:
            # Free-form cross-item assessments can summarize a removed observation.
            for key in ("review_reason", "limitations", "reading"):
                row.pop(key, None)
        if not options.evidence_fusion:
            row.pop("reliability")
            row.pop("weight")
        rows.append(row)
    return rows
