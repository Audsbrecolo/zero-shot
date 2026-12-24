"""Image-only audits. A local reading and a population statistic are separate claims."""

from collections import defaultdict
from statistics import mean

import numpy as np
from PIL import Image

from .. import rendering, instruments, probes
from ..views import contact_sheet


def direction(score):
    if not score:
        return "uncertain"
    return "ai_generated" if score > 0 else "real"


def measurement_panel(records, reviews, log):
    """Rebuild the screen from unique instrument origins, not the visual status alone."""
    groups = defaultdict(list)
    seen = set()
    ledger = []
    for record in records:
        row = dict(record)
        ledger.append(row)
        key = row["id"]
        reading = log["history"][key][-1]
        review = reviews[key]
        score = row["check"].get("score")
        kind = row["check"].get("kind")
        reason = row["reason"]
        row["visual_filter"] = reason
        if not score or kind not in ("repeat", "edge", "bar_count"):
            continue
        # A retained contextual fact must not re-enter through the numeric screen.
        if reason == "context_only":
            continue
        if review.get("supplement_unstable"):
            row["reason"] = "supplement_unstable"
            continue
        if row["origin"] in seen or review.get("duplicate_of"):
            row["reason"] = "duplicate"
            continue
        if (
            set(review["issues"]) & {"conflict", "location"}
            or reading["after_graph"].get("refuted")
            or reading["review"]["tool"] == "contradicts"
        ):
            row["reason"] = "contradicted"
            continue
        # A changed population must be shown to suppress a global statistic. A local
        # obstruction may invalidate a *count*, which is a claim about this one scene.
        if kind == "bar_count" and reason:
            continue
        seen.add(row["origin"])
        row["reason"] = None
        groups[row["group"]].append(row)
    totals = {
        k: dict(ids=[r["id"] for r in rows], score=round(mean(r["check"]["score"] for r in rows), 6))
        for k, rows in groups.items()
    }
    return dict(
        version=3,
        records=ledger,
        groups=totals,
        score=round(mean(g["score"] for g in totals.values()), 6) if totals else None,
    )


def quadrant_check(render):
    """Remove pairs touching each populated quadrant, holding reference scores fixed.

    This is a sensitivity test of stored nearest-neighbour distances, not four
    independent votes. Do not count a reciprocal pair as spatial replication.
    """
    w, h = render["size"]

    def quadrant(box):
        x, y, u, v = box
        return int(x + u >= w) + 2 * int(y + v >= h)

    pairs = [({quadrant(p["first"]), quadrant(p["second"])}, p["distance"]) for p in render["pairs"]]
    tests = []
    for q in range(4):
        distances = [d for regions, d in pairs if q not in regions]
        if len(distances) == len(pairs):
            continue
        value = float(np.quantile(distances, 0.1) * 1000) if len(distances) >= 10 else None
        k = "repeat_score_x1000"
        score, rule = instruments.contrast({k: value}, render["controls"], k)
        tests.append(dict(omitted=q, remaining=len(distances), q10_x1000=value, score=score, rule=rule))
    return tests


def retest(image, render, records):
    """Fresh intermediate scale, measured before consulting any model verdict."""
    import cv2

    kinds = {r["check"].get("kind") for r in records}
    results = {}
    if not kinds.intersection({"repeat", "edge", "bar_count"}):
        return results
    rgb = (
        cv2.resize(np.asarray(image.convert("RGB")), None, fx=0.85, fy=0.85, interpolation=cv2.INTER_AREA)
        if min(image.size) > 1
        else np.asarray(image.convert("RGB"))
    )
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for kind, metric, measure in (
        ("repeat", "repeat_score_x1000", rendering._repeat),
        ("edge", "edge_std", rendering._edges),
    ):
        if kind not in kinds:
            continue
        extra = measure(g, None)
        value, rule = instruments.contrast_values(
            render[metric], [extra[metric]], render["controls"]["white248"][metric]
        )
        results[kind] = dict(scale=0.85, measurement=extra, score=value, rule=rule)
        if kind == "repeat":
            results[kind]["spatial"] = quadrant_check(render)
    if "bar_count" in kinds:
        bars = probes.scan(Image.fromarray(rgb))["bars"]
        results["bar_count"] = dict(
            scale=0.85,
            counts=bars["counts"] if bars else None,
            legend=len(bars["legend"]) if bars else None,
            status=bars["status"] if bars else "missing",
        )
    return results


def replication(check, test):
    """Keep the weaker supported magnitude. A sign change cannot create the opposite claim."""
    score = check.get("score")
    if not score or not test:
        return None
    if check["kind"] == "bar_count":
        return (
            score
            if (
                test["status"] == "review"
                and test["counts"] == check["counts"]
                and test["legend"] == check["legend"]
            )
            else None
        )
    values = [score, test["score"]]
    if check["kind"] == "repeat":
        holdouts = [t["score"] for t in test["spatial"] if t["score"] is not None]
        if len(holdouts) < 2:
            return None
        values += holdouts
    if any(not v or v * score <= 0 for v in values):
        return None
    return min(values, key=abs)


def context(image, boxes):
    """Show unmarked context for a judge-selected region, not just a 2px strip."""
    w, h = image.size
    regions = []
    for x, y, u, v in boxes[:2]:
        dx = max(48, (u - x) // 2)
        dy = max(48, (v - y) // 2)
        regions.append([max(0, x - dx), max(0, y - dy), min(w, u + dx), min(h, v + dy)])
    return regions


def inspect_regions(views, focus, log, render, items):
    """Add a second location on the same image when a whole population is in question."""
    patches = []
    measurements = []
    ids = list(dict.fromkeys([focus] + [k for k, r in items.items() if r["kind"] == "repeat"]))
    for key in ids:
        kind = items[key]["kind"]
        targets = list(log["boxes_xyxy"][key][:2])
        regions = context(views.image, targets)
        pool = render["windows"] if kind == "edge" else render["pairs"] if kind == "repeat" else []
        if pool and regions:
            x, y, u, v = regions[0]

            def box(p):
                return p["box"] if kind == "edge" else p["first"]

            def offset(p):
                l, t, r, b = box(p)
                return (l + r - x - u) ** 2 + (t + b - y - v) ** 2

            far = max(pool, key=offset)
            other = [box(far)] if kind == "edge" else [box(far), far["second"]]
            targets.extend(other)
            regions += context(views.image, other)
        for n, rect in enumerate(regions, 1):
            if any(a["target"] == targets[n - 1] and a["id"] == key for a in measurements):
                continue
            patch = views.image.crop(rect)
            gray = np.asarray(patch.convert("L"))
            measurements.append(
                dict(
                    id=key,
                    crop=f"{key}/{n}",
                    target=targets[n - 1],
                    box=rect,
                    gray_std=round(float(gray.std()), 4),
                    foreground_fraction=round(float((gray < 160).mean()), 5),
                )
            )
            patches.append((f"{key}/{n}", patch))
    return measurements, contact_sheet(patches, side=384, labels=False) if patches else None
