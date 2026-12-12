"""Trace skeleton chains, preserving bends, independent paths, and ambiguous gaps."""

from math import dist

import cv2
import numpy as np
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from ..encoding.color_tool import distance as color_distance


def _neighbours(p, pixels):
    x, y = p
    for i, j in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        q = x + i, y + j
        if q not in pixels:
            continue
        if i and j and ((x + i, y) in pixels or (x, y + j) in pixels):
            continue
        yield q


def trace(mask, rgb):
    skel = skeletonize(mask > 0)
    if skel.sum() > 90000:
        return [], "骨架过密，请缩小检查区域。"
    ys, xs = np.nonzero(skel)
    pixels = set(zip(xs.tolist(), ys.tolist()))
    adj = {p: list(_neighbours(p, pixels)) for p in pixels}
    # Collapse adjacent fork pixels into one junction. Keep ordinary terminals separate.
    fork = np.zeros_like(mask)
    for (x, y), nb in adj.items():
        if len(nb) > 2:
            fork[y, x] = 1
    _, groups = cv2.connectedComponents(cv2.dilate(fork, np.ones((3, 3), np.uint8)))
    terminals = {
        p: (f"J{groups[p[1], p[0]]}" if len(nb) > 2 else None) for p, nb in adj.items() if len(nb) != 2
    }
    widths = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    visited, segments = set(), []
    for start in sorted(terminals):
        for current in adj[start]:
            if (start, current) in visited:
                continue
            chain = [start]
            while True:
                prev = chain[-1]
                visited.add((prev, current))
                visited.add((current, prev))
                chain.append(current)
                if current in terminals:
                    break
                a, b = adj[current]
                current = a if b == prev else b
            ends = [terminals[start], terminals[current]]
            if len(chain) < 4 or (ends[0] and ends[0] == ends[1] and len(chain) < 10):
                continue
            xx, yy = np.array(chain).T
            width = float(max(1, 2 * np.median(widths[yy, xx]) - 1))
            segments.append(
                dict(
                    points=chain,
                    junctions=ends,
                    style="solid",
                    width=width,
                    rgb=np.median(rgb[yy, xx], axis=0).astype(int).tolist(),
                )
            )
    segments.sort(key=lambda s: -len(s["points"]))
    return segments[:480], "已限制片段数量，请复核密集区域。" if len(segments) > 480 else None


def outward(points):
    delta = np.array(points[0], dtype=float) - points[min(len(points) - 1, 8)]
    return delta / max(1, np.linalg.norm(delta))


def join_dashes(segments, use_color=True):
    """Join only repeated collinear gaps. A single interruption remains measurable."""
    ends = {
        (i, k): s["points"][k] for i, s in enumerate(segments) for k in (0, -1) if s["junctions"][k] is None
    }
    if len(ends) < 4:
        return segments
    indices, coords = list(ends), list(ends.values())
    links = {}
    tree = cKDTree(coords)
    for i, key in enumerate(indices):
        a, k = key
        p, s = coords[i], segments[a]
        u = outward(s["points"] if k == 0 else s["points"][::-1])
        choices = []
        for j in tree.query_ball_point(p, min(26, 6 * s["width"] + 6)):
            b, m = indices[j]
            gap = dist(p, coords[j])
            if a == b or gap < 2:
                continue
            t = segments[b]
            v = outward(t["points"] if m == 0 else t["points"][::-1])
            direction = (np.array(coords[j]) - p) / gap
            if u @ direction < 0.92 or v @ direction > -0.92:
                continue
            if use_color and color_distance(s["rgb"], t["rgb"]) > 15:
                continue
            choices.append((gap, indices[j]))
        if choices:
            links[key] = min(choices)
    matched = {key: other for key, (_, other) in links.items() if other in links and links[other][1] == key}
    used, output = set(), []
    for i in range(len(segments)):
        if i in used or ((i, 0) in matched) == ((i, -1) in matched):
            continue
        pos = (i, 0) if (i, -1) in matched else (i, -1)
        parts, gaps = [], []
        while True:
            a, k = pos
            parts.append(pos)
            exit_key = (a, -1 - k)
            if exit_key not in matched:
                break
            gaps.append(links[exit_key][0])
            pos = matched[exit_key]
        if len(parts) < 3 or max(gaps) > 2 * min(gaps):
            continue
        path = []
        for a, k in parts:
            used.add(a)
            pts = segments[a]["points"]
            path.extend(pts if k == 0 else reversed(pts))
        a, k = parts[0]
        b, m = parts[-1]
        output.append(
            dict(
                segments[a],
                points=path,
                style="dashed_candidate",
                gaps_px=gaps,
                junctions=[segments[a]["junctions"][k], segments[b]["junctions"][-1 - m]],
            )
        )
    return output + [s for i, s in enumerate(segments) if i not in used]
