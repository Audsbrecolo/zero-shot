"""Locate panel bodies and infer approximate rows and columns in image coordinates."""

import math
from itertools import combinations
from statistics import median

import cv2
import numpy as np

from ..views import measure_whitespace


def pixels(size, box):
    w, h = size
    return [
        math.floor(box[0] * w / 1000),
        math.floor(box[1] * h / 1000),
        math.ceil(box[2] * w / 1000),
        math.ceil(box[3] * h / 1000),
    ]


def iou(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((r[2] - r[0]) * (r[3] - r[1]) for r in (a, b))
    return x * y / max(1, area - x * y)


def _bodies(image):
    # Separate framed or filled panels on a light page. Sparse and nested
    # layouts may require model proposals. Do not interpret a failed split.
    small = image.convert("L")
    small.thumbnail((1400, 1400))
    mask = (np.asarray(small) < 235).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sx, sy = image.width / small.width, image.height / small.height
    result = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        fraction = w * h / mask.size
        if 0.012 <= fraction <= 0.93 and min(w, h) >= 16 and 0.12 <= w / h <= 8:
            result.append([round(x * sx), round(y * sy), round((x + w) * sx), round((y + h) * sy)])
    return sorted(result, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))[:12]


def _cluster(panels, axis, key):
    groups = []
    for p in sorted(panels, key=lambda p: p["box"][axis] + p["box"][axis + 2]):
        b = p["box"]
        center = (b[axis] + b[axis + 2]) / 2
        size = b[axis + 2] - b[axis]
        if not groups or abs(center - groups[-1][0]) > 0.35 * min(size, groups[-1][1]):
            groups.append((center, size))
        p[key] = len(groups)
    return len(groups)


def detect(image, hints):
    candidates = _bodies(image)
    regions = []
    if not hints:
        hints = [dict(box=None, role="unknown") for _ in candidates]
    for hint in hints:
        proposal = pixels(image.size, hint["box"]) if hint["box"] is not None else None
        best = max(candidates, key=lambda b: iou(proposal, b), default=None) if proposal else candidates[0]
        if best and (not proposal or iou(proposal, best) >= 0.8):
            box, source = best, "contour"
            candidates.remove(best)
        else:
            box, source = proposal, "hint"
        patch = image.crop(box)
        patch.thumbnail((320, 320))
        white = measure_whitespace(patch)["near_white_pct"]
        regions.append(dict(box=box, source=source, role_hint=hint["role"], near_white_pct=white))
    rows = _cluster(regions, 1, "row")
    cols = _cluster(regions, 0, "col")
    regions.sort(key=lambda r: (r["row"], r["col"]))
    for i, r in enumerate(regions, 1):
        r["id"] = f"P{i}"
    overlaps = []
    for a, b in combinations(regions, 2):
        overlap = iou(a["box"], b["box"])
        if overlap > 0.015:
            overlaps.append(dict(pair=[a["id"], b["id"]], iou=round(overlap, 3)))
    empty = []
    cells = {(r["row"], r["col"]) for r in regions}
    # Only infer gaps on a nearly filled grid of similarly sized panels.
    if min(rows, cols) >= 2 and not overlaps and len(cells) == len(regions) >= 0.75 * rows * cols:
        sizes = [[p["box"][k + 2] - p["box"][k] for p in regions] for k in (0, 1)]
        if all(max(s) <= 1.35 * min(s) for s in sizes):
            for row in range(1, rows + 1):
                for col in range(1, cols + 1):
                    if (row, col) not in cells:
                        box = [
                            round(
                                median(
                                    p["box"][i]
                                    for p in regions
                                    if (p["col"] == col if i % 2 == 0 else p["row"] == row)
                                )
                            )
                            for i in range(4)
                        ]
                        # A missing hint is not a blank panel. Check the pixels.
                        patch = image.crop(box)
                        patch.thumbnail((320, 320))
                        white = measure_whitespace(patch)["near_white_pct"]
                        if white >= 98:
                            empty.append(dict(row=row, col=col, box=box, near_white_pct=white))
    return dict(panels=regions, rows=rows, cols=cols, overlaps=overlaps, unoccupied=empty)
