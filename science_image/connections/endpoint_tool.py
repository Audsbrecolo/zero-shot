"""Bind a terminal to a polygon only when geometry and direction agree."""

import math

import cv2
import numpy as np

from .arrow_tool import match
from .path_tool import outward


def _terminal(points, junction, nodes, arrows, width, size):
    xy = points[0]
    if junction:
        return dict(
            xy=xy,
            status="ambiguous" if junction.startswith("?") else "junction",
            node=None if junction.startswith("?") else junction,
            junction=junction,
            arrow=None,
        )
    head = match(points, arrows)
    tangent = np.asarray(arrows[head]["direction"]) if head is not None else outward(points)
    candidates = []
    for n in nodes:
        poly = np.asarray(n["polygon"], np.int32)
        delta = abs(cv2.pointPolygonTest(poly, xy, True))
        if delta > max(60, width * 15):
            continue
        # The forward ray must meet the symbol. Do not bind to a nearer box behind the tip.
        along = None
        for step in range(max(0, int(delta) - 1), int(delta) + max(6, int(3 * width))):
            pos = tuple((np.array(xy) + step * tangent).tolist())
            if cv2.pointPolygonTest(poly, pos, True) >= -1.5:
                along = step
                break
        if along is not None:
            candidates.append((delta, n["id"]))
    result = dict(xy=xy, arrow=head, node=None, status="unmatched")
    if candidates:
        candidates.sort()
        gap, node = candidates[0]
        result.update(nearest=node, gap_px=round(gap, 2))
        if len(candidates) > 1 and candidates[1][0] - gap < max(2, width):
            result["status"] = "ambiguous"
        elif gap <= max(7, 4 * width):
            result.update(node=node, status="matched")
    x, y = xy
    if not result["node"] and min(x, y, size[0] - 1 - x, size[1] - 1 - y) <= max(3, 2 * width):
        result["status"] = "cropped"
    return result


def bind(segments, nodes, arrows, size):
    edges = []
    for s in segments:
        pts = s["points"]
        ends = [
            _terminal(pts if k == 0 else pts[::-1], s["junctions"][k], nodes, arrows, s["width"], size)
            for k in (0, -1)
        ]
        flags = [e["arrow"] is not None for e in ends]
        if flags == [True, False]:
            ends.reverse()
            pts = pts[::-1]
        poly = cv2.approxPolyDP(np.array(pts, np.int32), 1.25, False).reshape(-1, 2).tolist()
        direction = "both" if all(flags) else "forward" if any(flags) else "unknown"
        edges.append(
            dict(
                id=s["id"],
                start=ends[0],
                end=ends[1],
                direction=direction,
                style=s["style"],
                width_px=s["width"],
                rgb=s["rgb"],
                polyline=poly,
                gap_count=len(s.get("gaps_px", [])),
                length_px=round(sum(math.dist(p, q) for p, q in zip(pts, pts[1:])), 1),
            )
        )
    # Compare gaps to other arrows in the same figure in units of shaft width.
    tips = [(e, t) for e in edges for t in (e["start"], e["end"]) if t["arrow"] is not None and "gap_px" in t]
    if len(tips) >= 3:
        ratios = [t["gap_px"] / max(1, e["width_px"]) for e, t in tips]
        median = float(np.median(ratios))
        for ratio, (_, t) in zip(ratios, tips):
            t["relative_gap_outlier"] = bool(ratio > max(3 * median, median + 3))
    return edges
