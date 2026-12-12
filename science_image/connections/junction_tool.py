"""Distinguish forks, marked joins and crossings. Preserve undecidable alternatives."""

from collections import defaultdict

import cv2
import numpy as np

from ..encoding.color_tool import distance as color_distance
from .path_tool import outward


def resolve(segments, mask, use_color=True):
    ports = defaultdict(list)
    for i, s in enumerate(segments):
        for k in (0, -1):
            if s["junctions"][k]:
                ports[s["junctions"][k]].append((i, k))
    density = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    result = []
    for name, group in ports.items():
        pts = [segments[i]["points"] if k == 0 else segments[i]["points"][::-1] for i, k in group]
        x, y = np.rint(np.mean([p[0] for p in pts], axis=0)).astype(int).tolist()
        width = float(np.median([segments[i]["width"] for i, _ in group]))
        radius = float(density[max(0, y - 2) : y + 3, max(0, x - 2) : x + 3].max())
        dot = radius >= max(3.0, 1.18 * width)
        record = dict(
            id=name,
            xy=[x, y],
            paths=[segments[i]["id"] for i, _ in group],
            dot_candidate=bool(dot),
            radius_px=round(radius, 2),
            kind="uncertain",
        )
        if len(group) == 3:
            record["kind"] = "branch_or_merge"
        if len(group) == 4:
            tangents = [outward(p) for p in pts]
            choices = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))
            pairs = min(choices, key=lambda pairs: sum(tangents[a] @ tangents[b] for a, b in pairs))
            record["straight_pairs"] = [[record["paths"][i] for i in pair] for pair in pairs]
            if dot:
                record["kind"] = "marked_join"
            elif use_color and all(tangents[a] @ tangents[b] < -0.85 for a, b in pairs):
                colors = [segments[i]["rgb"] for i, k in group]
                within = max(color_distance(colors[a], colors[b]) for a, b in pairs)
                across = min(color_distance(colors[a], colors[b]) for a in pairs[0] for b in pairs[1])
                if within < 12 and across > 22:
                    record["kind"] = "separate_colors"
                    for n, pair in enumerate(pairs):
                        for port in pair:
                            i, k = group[port]
                            segments[i]["junctions"][k] = f"{name}.{n}"
        if record["kind"] == "uncertain":
            record["alternatives"] = ["连接", "跨线或遮挡"]
            for i, k in group:
                segments[i]["junctions"][k] = "?" + name
        result.append(record)
    return result
