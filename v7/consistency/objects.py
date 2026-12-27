"""Unlabelled image in, candidate pools in original pixel coordinates out."""

from collections import defaultdict
from math import atan2, degrees
from pathlib import Path
import hashlib, json
import numpy as np
import cv2
from science_image.connections import node_tool, arrow_tool
from science_image import probes
from . import glyph

KINDS = ("glyph", "bar", "node", "arrow", "line")


def overlap(a, b):
    x, y, u, v = a
    l, t, r, d = b
    i = max(0, min(u, r) - max(x, l)) * max(0, min(v, d) - max(y, t))
    return i / max(1, (u - x) * (v - y) + (r - l) * (d - t) - i)


def simple_bars(mask):
    # Single-series bars separated by gaps, including monochrome plots.
    h, w = mask.shape
    rect = []
    for x, y, dx, dy, area in cv2.connectedComponentsWithStats(mask, connectivity=8)[2][1:].tolist():
        if (
            4 <= dx <= 0.18 * w
            and max(14, 0.065 * h, dx) <= dy <= 0.96 * h
            and area >= 0.90 * dx * dy
            and y + dy >= h * 0.30
        ):
            rect.append([x, y, x + dx, y + dy])
    if not 3 <= len(rect) <= 150:
        return []
    best = []
    for x, y, u, v in rect:
        group = [b for b in rect if abs(b[3] - v) <= 2 and 0.65 <= (b[2] - b[0]) / (u - x) <= 1.5]
        if len(group) > len(best) and len({round(b[1] / 4) for b in group}) >= 2:
            best = group
    return sorted(best) if len(best) >= 3 else []


def has_shaft(a, mask):
    # Thin stroke continuing past the head, not an isolated glyph corner.
    x, y = a["base"]
    dx, dy = a["direction"]
    n = max(10, round(a["length"] * 1.4))
    found = 0
    for i in range(2, n + 2):
        l, t = round(x - i * dx), round(y - i * dy)
        if not (1 <= t < mask.shape[0] - 1 and 1 <= l < mask.shape[1] - 1):
            break
        found += int(mask[t - 1 : t + 2, l - 1 : l + 2].any())
    return found >= 0.85 * n


def geometry(im, chars):
    # Bound computation on large figures. Recover pixel units along each axis.
    small = im.copy()
    small.thumbnail((1600, 1600))
    rgb = np.asarray(small)
    mask = node_tool.ink_mask(small)
    sx, sy = im.width / small.width, im.height / small.height

    def box(b):
        return [round(p * s) for p, s in zip(b, (sx, sy, sx, sy))]

    bars = probes.grouped_bars(rgb)
    blocked = [c["box"] for c in chars]
    if bars and bars["repeats"] >= 3:
        bar_groups = bars["groups"]
    else:
        bar_groups = [simple_bars(mask)]
    for gi, group in enumerate(bar_groups, 1):
        for b in group:
            q = box(b)
            blocked.append(q)
            yield "bar", "vertical", dict(box=q, cluster=gi, features={"width_px": q[2] - q[0]})
            x, y, u, v = b
            mask[max(0, y - 2) : v + 2, max(0, x - 2) : u + 2] = 0
    # Suppress text strokes as a source of spurious arrows and symbols.
    for x, y, u, v in [c["box"] for c in chars]:
        mask[round(y / sy) : round(v / sy), round(x / sx) : round(u / sx)] = 0
    nodes, _ = node_tool.detect(mask, [], [])
    for n in nodes:
        q = box(n["box"])
        if any(overlap(q, b) > 0.45 for b in blocked):
            continue
        x, y, u, v = q
        w, h = u - x, v - y
        if max(w / h, h / w) > 6:
            continue
        # Never assume node size encodes authenticity. Require a semantic check.
        yield "node", n["shape"], dict(box=q, features=dict(width_px=w, height_px=h))
    arrows, _ = arrow_tool.detect(mask)
    heads = []
    for a in arrows:
        if not has_shaft(a, mask):
            continue
        pts = np.array([a["tip"], *a["wings"]])
        x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
        q = box([x, y, x + w, y + h])
        if any(overlap(q, b) > 0.4 for b in heads + blocked):
            continue
        heads.append(q)
        tip, p, r = pts * np.array([sx, sy])
        width = np.linalg.norm(p - r)
        depth = np.linalg.norm(tip - (p + r) * 0.5)
        if depth < 4:
            continue
        yield "arrow", "head", dict(
            box=q,
            features=dict(
                wing_px=float(width),
                depth_px=float(depth),
                angle_deg=degrees(2 * atan2(width / 2, depth)),
            ),
        )
    # Straight horizontal/vertical strokes only. Remove node borders first.
    for n in nodes:
        x, y, u, v = n["box"]
        mask[max(0, y - 1) : v + 1, max(0, x - 1) : u + 1] = 0
    for axis in ("horizontal", "vertical"):
        plane = mask if axis == "horizontal" else mask.T.copy()
        length = max(24, round(plane.shape[1] * 0.065))
        part = cv2.morphologyEx(plane, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
        stats = cv2.connectedComponentsWithStats(part, connectivity=8)[2][1:]
        for x, y, w, h, area in stats:
            if w < length or h > min(14, w * 0.12) or area < 0.72 * w * h:
                continue
            q = box([x, y, x + w, y + h] if axis == "horizontal" else [y, x, y + h, x + w])
            # Length is data/placement dependent. Only compare stroke thickness.
            thick = np.median(part[y : y + h, x : x + w].sum(0)) * (sy if axis == "horizontal" else sx)
            yield "line", axis, dict(box=q, features=dict(stroke_px=float(thick)))


def extract(im, chars):
    pools = []
    for band in glyph.groups(chars):
        pools.append(dict(kind="glyph", family=band[0]["ch"], items=band))
    geo = defaultdict(list)
    for k, f, item in geometry(im, chars):
        geo[k, f].append(item)
    for (kind, family), items in geo.items():
        if len(items) < 3:
            continue
        items.sort(key=lambda r: (r["box"][1], r["box"][0]))
        kept = [items[i] for i in np.linspace(0, len(items) - 1, min(12, len(items)), dtype=int)]
        pools.append(dict(kind=kind, family=family, items=kept, available=len(items)))
    for i, pool in enumerate(pools, 1):
        pool["pool"] = f"G{i}"
        for j, item in enumerate(pool["items"], 1):
            item["id"] = f"C{j}"
    return pools


def read_image(file):
    from PIL import Image, ImageOps

    with Image.open(file) as im:
        if im.width * im.height > 40000000:
            raise ValueError("image too large")
        rgba = ImageOps.exif_transpose(im).convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def propose(file, cache=None):
    im = read_image(file)
    sha = digest(file)
    old = Path(cache) / (sha + ".json") if cache else None
    if old and old.is_file():
        data = json.loads(old.read_text())
        if data.get("sha256") != sha or data.get("version") != glyph.VERSION or data["status"] != "ok":
            raise ValueError("incompatible OCR cache")
        chars = data["glyphs"]
        method = "frozen"
    else:
        chars = glyph.components(np.asarray(im.convert("L")))
        method = "tesseract"
    pools = extract(im, chars)
    return dict(sha256=sha, size=im.size, ocr=method, glyph_count=len(chars), pools=pools)
