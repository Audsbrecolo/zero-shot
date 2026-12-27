"""V7.5 evidence hierarchy. Unitless anomaly indicators, never probabilities."""

from statistics import median, mean
from collections import defaultdict
from consistency.objects import overlap
from glyphs import FEATURES

SCORES = ["v72_pixel", "v73_multi", "v74_error", "v74_excess", "v75_flat", "v75_fused", "v75_cf"]
FAMILIES = {
    "appearance": ["pixel", "ssim_loss", "antialias"],
    "topology": ["holes", "components"],
    "shape": ["outline", "skeleton", "stroke"],
}


def avg(entries):
    denom = sum(w for w, x in entries)
    return sum(x * w for w, x in entries) / denom if denom > 0 else None


def middle(seq):
    return median(seq) if seq else None


def within(g):
    # One object, one record. Metrics of the same object are dependent.
    dedup = {}
    for t in g["tests"]:
        dedup.setdefault(tuple(t["box"]), t)
    obs = list(dedup.values())
    limits = []
    if len(obs) < 4:
        limits.append("few_references")
    if g["role"] == "unverified":
        limits.append("no_semantic_check")
    if g["kind"] == "glyph":
        limits.append("ocr_conditioned")
        families = FAMILIES
    else:
        families = {"geometry": list(obs[0]["metrics"])}
    records = []
    for t in obs:
        metrics = t["metrics"]
        family_scores = {name: mean(metrics[k] for k in keys) for name, keys in families.items()}
        score = mean(family_scores.values())
        obj = dict(target=t["target"], families=family_scores, score=score, cf_score=score)
        if g["kind"] == "glyph":
            # Experimental variant only. A residual never gets an independent vote.
            cf = t["cf"]
            w = max(0.0, 1.0 - cf["ref_fit"])
            obj.update(
                cf_score=(score + w * max(0.0, cf["excess"])) / (1 + w),
                cf_quality=w,
                cf_check="above_reference" if cf["excess"] > 0 else "explained_or_equal",
            )
        records.append(obj)
    n = len(obs)
    quality = min(1.0, (n - 1) / 3)
    return dict(
        id=g["id"],
        kind=g["kind"],
        role=g["role"],
        boxes=list(dedup),
        objects=records,
        dependencies=families,
        measurement_quality=quality,
        applicability=int(n >= 3),
        independence=1.0,
        limitations=limits,
        score=median(r["score"] for r in records),
        cf_score=median(r["cf_score"] for r in records),
    )


def fuse(doc):
    src = doc["groups"]
    evidence = [within(g) for g in src]
    relations = []
    for i, a in enumerate(evidence):
        for b in evidence[:i]:
            same = a["kind"] == b["kind"]
            common = any(overlap(x, y) >= 0.70 for x in a["boxes"] for y in b["boxes"])
            edge = None
            if common and not same or common and a["role"] != b["role"]:
                edge = "interpretation_conflict"
                for r in (a, b):
                    r["applicability"] = 0
                    if edge not in r["limitations"]:
                        r["limitations"].append(edge)
            elif common:
                edge = "duplicate"
                # Only one representative retained, independent of its anomaly score.
                loser = a if a["measurement_quality"] <= b["measurement_quality"] else b
                loser["independence"] = 0.0
                loser["limitations"].append("duplicate")
            elif same:
                edge = "dependency"
            if edge:
                relations.append(dict(left=a["id"], right=b["id"], type=edge))
    channels = defaultdict(list)
    for e in evidence:
        e["weight"] = e["measurement_quality"] * e["applicability"] * e["independence"]
        if e["weight"] > 0:
            channels[e["kind"]].append(e)
    votes = {}
    for kind, rows in channels.items():
        votes[kind] = dict(
            members=[e["id"] for e in rows],
            weight=max(e["weight"] for e in rows),
            **{field: avg([(e["weight"], e[field]) for e in rows]) for field in ("score", "cf_score")}
        )

    def combine(field):
        return avg([(v["weight"], v[field]) for v in votes.values()])

    glyph = [g for g in src if g["kind"] == "glyph"]

    def grouped(func):
        return middle([median(func(t) for t in g["tests"]) for g in glyph])

    flat = [x for g in src for t in g["tests"] for x in t["metrics"].values()]
    results = dict(
        v72_pixel=grouped(lambda t: t["metrics"]["pixel"]),
        v73_multi=grouped(lambda t: mean(t["metrics"][k] for k in FEATURES)),
        v74_error=grouped(lambda t: t["cf"]["error"]),
        v74_excess=grouped(lambda t: t["cf"]["excess"]),
        v75_flat=mean(flat) if flat else None,
        v75_fused=combine("score"),
        v75_cf=combine("cf_score"),
    )
    return dict(scores=results, evidence=evidence, relations=relations, votes=votes)
