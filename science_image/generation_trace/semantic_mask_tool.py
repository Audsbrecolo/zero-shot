"""Exclude known drawing elements, preserving the original image and panel interiors."""

from collections import Counter

import numpy as np
from PIL import Image, ImageDraw


def build(image, info):
    mask = Image.new("L", image.size)
    draw = ImageDraw.Draw(mask)
    sources = Counter()

    def box(source, coords, *, outline=False):
        if not coords:
            return
        x, y, u, v = map(round, coords)
        if u <= x or v <= y:
            return
        # The input boxes are half-open. Allow two pixels for antialiasing.
        draw.rectangle(
            (x - 2, y - 2, u + 1, v + 1), fill=None if outline else 1, outline=1, width=5 if outline else 1
        )
        sources[source] += 1

    chart = info.get("encoding", {})
    if chart.get("plan", {}).get("chart") != "other":
        box("encoding", chart.get("plot"), outline=True)
    box("encoding", chart.get("colorbar"))
    for word in chart.get("ocr", []):
        box("encoding", word["box"])
    for mark in chart.get("geometry", []):
        if len(mark.get("samples", [])) >= 2:
            draw.line([tuple(p) for p in mark["samples"]], fill=1, width=5)
            sources["encoding"] += 1
        else:
            box("encoding", mark["box"])

    links = info.get("connections", {})
    if "frame" in links:
        ox, oy = links["frame"]["origin"]
        sx, sy = links["frame"]["scale"]

        def original(point):
            return round(ox + sx * point[0]), round(oy + sy * point[1])

        for item in links.get("ocr", []) + links.get("nodes", []):
            b = item["box"]
            box("connections", original(b[:2]) + original(b[2:]))
        for path in links.get("paths", []):
            points = path.get("polyline") or path.get("points", [])
            if len(points) >= 2:
                width = path.get("width_px", path.get("width", 1))
                draw.line([original(p) for p in points], fill=1, width=4 + round(width * max(sx, sy)))
                sources["connections"] += 1
        for arrow in links.get("arrows", []):
            draw.polygon([original(p) for p in [arrow["tip"], *arrow["wings"]]], fill=1)
            sources["connections"] += 1

    for region in info.get("notation", {}).get("regions", []):
        box("notation", region["box"])
    for panel in info.get("panels", {}).get("layout", {}).get("panels", []):
        box("panels", panel["box"], outline=True)
        for name in ("title", "label", "swatch"):
            if name in panel:
                box("panels", panel[name]["box"])

    pixels = np.asarray(mask)
    return pixels, {
        "mode": "agent_regions" if sources else "pixel_only",
        "sources": dict(sources),
        "excluded_fraction": round(float(pixels.mean()), 6),
    }
