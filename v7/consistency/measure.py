"""Descriptive values only. Never turns consistency into a provenance vote."""

from statistics import median
import numpy as np
from . import glyph


def measure(pool, gray, ids):
    group = [obj for obj in pool["items"] if obj["id"] in ids]
    if len(group) != len(ids) or len(group) < 3:
        raise ValueError("need unique local IDs, n>=3")
    result = []
    if pool["kind"] == "glyph":
        h, w = [max(obj[k] for obj in group) for k in ("h", "w")]
        blocks = np.stack([glyph.canvas(glyph.ink(gray, c), h, w) for c in group])
    for i, obj in enumerate(group):
        refs = [r for j, r in enumerate(group) if i != j]
        row = dict(target=obj["id"], references=[r["id"] for r in refs])
        if pool["kind"] == "glyph":
            template = np.median(np.delete(blocks, i, axis=0), axis=0)
            row.update(distance=float(glyph.loss(blocks[i], template)))
        else:
            values = {}
            for k, value in obj["features"].items():
                other = [c["features"][k] for c in refs]
                mid = median(other)
                mad = median(abs(v - mid) for v in other)
                # One original pixel or 2 degrees, not fitted to class labels.
                floor = 2.0 if k.endswith("_deg") else 1.0
                values[k] = dict(
                    value=value,
                    reference=mid,
                    mad=mad,
                    deviation=abs(value - mid) / max(floor, 1.4826 * mad),
                )
            row["metrics"] = values
        result.append(row)
    if pool["kind"] == "glyph":
        summary = {"median_distance": median(r["distance"] for r in result)}
    else:
        summary = {k: median(r["metrics"][k]["deviation"] for r in result) for k in result[0]["metrics"]}
    return dict(
        n=len(ids), support="exploratory" if len(ids) == 3 else "four_plus", summary=summary, tests=result
    )


def select(pools):
    # Bounded per-image work. No labels or measured residuals used for selection.
    picked = []
    for kind in ("glyph", "bar", "node", "arrow", "line"):
        candidates = [p for p in pools if p["kind"] == kind]
        candidates.sort(
            key=lambda p: (
                0 if kind == "glyph" and p["family"].isdigit() else 1,
                -len(p["items"]),
                p["family"],
            )
        )
        picked.extend(candidates[: 2 if kind == "glyph" else 1])
    return picked
