"""Find arrowhead candidates from two wings and an aligned shaft."""

import cv2
import numpy as np


def _on(mask, pt, radius=1):
    x, y = np.rint(pt).astype(int)
    h, w = mask.shape
    return (
        0 <= x < w
        and 0 <= y < h
        and mask[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1].any()
    )


def _tips(poly):
    for i, p in enumerate(poly):
        a, q = poly[i - 1], poly[(i + 1) % len(poly)]
        yield a, p, q
        # Antialiasing or a touching module can flatten the tip into a short edge.
        b = poly[(i + 2) % len(poly)]
        if np.linalg.norm(p - q) <= min(7, 0.55 * np.linalg.norm(a - b)):
            yield a, (p + q) / 2, b


def detect(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    arrows = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:300]:
        poly = cv2.approxPolyDP(contour, 2.25, True).reshape(-1, 2).astype(float)
        if len(poly) < 3 or len(poly) > 1500:
            continue
        for a, tip, b in _tips(poly):
            base = (a + b) / 2
            length = np.linalg.norm(tip - base)
            width = np.linalg.norm(a - b)
            if not 4 <= length <= 90 or not 0.42 * length <= width <= 2.6 * length:
                continue
            direction = (tip - base) / length
            if abs(float((a - b) @ direction)) > 0.38 * width:
                continue
            # A dot, a corner or a glyph generally has no thin shaft behind the wings.
            r = max(1, round(width * 0.12))
            if not all(_on(mask, base - direction * t, r) for t in (1, 0.25 * length, 0.6 * length)):
                continue
            if _on(mask, tip + direction * max(4, 0.5 * length)):
                continue
            normal = np.array([-direction[1], direction[0]])
            if any(
                _on(mask, base - 0.35 * length * direction + sign * 0.48 * width * normal, 0)
                for sign in (-1, 1)
            ):
                continue
            if any(np.linalg.norm(tip - ar["tip"]) < 4 for ar in arrows):
                continue
            arrows.append(
                dict(
                    tip=tip.astype(int).tolist(),
                    base=base.tolist(),
                    wings=[a.astype(int).tolist(), b.astype(int).tolist()],
                    direction=direction.tolist(),
                    length=float(length),
                )
            )
            if len(arrows) >= 160:
                break
        if len(arrows) >= 160:
            break
    # Thin only a copy. Preserve the measured contour and tip for reinspection.
    shaft = mask.copy()
    for ar in arrows:
        triangle = np.asarray([ar["tip"], *ar["wings"]], np.int32)
        cv2.fillConvexPoly(shaft, triangle, 0)
        cv2.polylines(shaft, [triangle], True, 0, 3)
        root = np.rint(np.array(ar["base"]) - 3 * np.array(ar["direction"])).astype(int)
        cv2.line(shaft, tuple(root), tuple(ar["tip"]), 1, 1)
    return arrows, shaft


def match(points, arrows):
    """Test the outward tangent of one end, including reverse and double heads."""
    p = np.array(points[0])
    tangent = p - points[min(6, len(points) - 1)]
    norm = np.linalg.norm(tangent)
    found = [
        (float(np.linalg.norm(p - ar["tip"])), i)
        for i, ar in enumerate(arrows)
        if norm
        and tangent @ ar["direction"] > 0.55 * norm
        and np.linalg.norm(p - ar["tip"]) <= max(4, 0.35 * ar["length"])
    ]
    return min(found)[1] if found else None
