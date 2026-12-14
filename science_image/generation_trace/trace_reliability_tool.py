"""Conservative screening for review. Fixed heuristics, never a source classifier."""

from math import hypot

# These thresholds describe measurement quality and repeatability, not likelihood of AI.
LIMITS = {
    "min_entropy_bits": 2.0,
    "max_dominant_fraction": 0.60,
    "max_line_fraction": 0.65,
    "min_residual_std": 0.8,
    "min_peak_ratio": 12,
    "min_correlation": 0.22,
    "frequency_tolerance_bins": 1.5,
    "max_candidates": 3,
}


def exclude(stats):
    if (
        stats["dominant_fraction"] > LIMITS["max_dominant_fraction"]
        or stats["entropy_bits"] < LIMITS["min_entropy_bits"]
    ):
        return "low_texture"
    if stats["line_fraction"] > LIMITS["max_line_fraction"]:
        return "straight_transition"
    return None


def prominent(patch):
    return (
        patch["frequency"]["peak_ratio"] >= LIMITS["min_peak_ratio"]
        and patch["autocorrelation"]["peak"] >= LIMITS["min_correlation"]
    )


def shifted(box, size):
    """Move by 1/8 side where possible. Never verify a patch against itself."""
    x, y, u, v = box
    step = (u - x) // 8

    def delta(start, end, limit):
        if limit - end >= step:
            return step
        if start >= step:
            return -step
        return 0

    dx, dy = delta(x, u, size[0]), delta(y, v, size[1])
    if dx or dy:
        return [x + dx, y + dy, u + dx, v + dy]
    return None


def same_peak(a, b):
    # Real-valued images have conjugate peaks. Frequencies wrap at the Nyquist boundary.
    f, g = a["frequency"]["peak_xy"], b["frequency"]["peak_xy"]
    bins = min(p["box"][2] - p["box"][0] for p in (a, b))
    for sign in (1, -1):
        dx, dy = (x - sign * y for x, y in zip(f, g, strict=True))
        if hypot(dx - round(dx), dy - round(dy)) * bins <= LIMITS["frequency_tolerance_bins"]:
            return True
    return False


def select(stable):
    """Prefer larger contexts. Collapse overlapping crops and repeated frequencies."""

    def overlaps(first, second):
        x, y, u, v = first
        a, b, c, d = second
        return max(x, a) < min(u, c) and max(y, b) < min(v, d)

    chosen = []
    for patch in sorted(
        stable, key=lambda p: (p["box"][2] - p["box"][0], p["frequency"]["peak_ratio"]), reverse=True
    ):
        if any(overlaps(patch["box"], prev["box"]) or same_peak(patch, prev) for prev in chosen):
            continue
        chosen.append(patch)
        if len(chosen) == LIMITS["max_candidates"]:
            break
    return chosen
