"""Estimate within-line spacing and script candidates in original pixel units."""

from itertools import pairwise
from statistics import median


def measure(segments):
    boxes = [s["box"] for s in segments]
    if len(boxes) < 2:
        return dict(status="insufficient")
    heights = [d - b for _, b, _, d in boxes]
    height = median(heights)
    baseline = median(b[3] for b in boxes if b[3] - b[1] >= 0.8 * height)
    gaps = [right[0] - left[2] for left, right in pairwise(boxes)]
    gap_threshold = max(0.45 * height, 2.5 * median(gaps))
    candidates = []
    for i, ((_, _, _, v), h) in enumerate(zip(boxes, heights, strict=True)):
        shift = v - baseline
        label = None
        if h < 0.8 * height and shift < -0.25 * height:
            label = "superscript_or_mark"
        elif h < 0.8 * height and shift > 0.12 * height:
            label = "subscript_or_descender"
        elif abs(shift) > 0.3 * height:
            label = "baseline_shift"
        elif h > 1.5 * height or h < 0.55 * height:
            label = "size_change"
        if label:
            candidates.append(dict(index=i, kind=label, dy_px=shift))
        if i and gaps[i - 1] > gap_threshold:
            candidates.append(dict(index=i, kind="wide_gap_before", gap_px=gaps[i - 1]))
    return dict(
        status="measured", baseline_y=baseline, median_height_px=height, gaps_px=gaps, candidates=candidates
    )
