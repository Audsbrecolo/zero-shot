"""Pixel-only probes. All exported rectangles are half-open, in original pixels."""

from collections import Counter
from statistics import median

import cv2
import numpy as np

from .connections import arrow_tool


def background(image):
    """Sensitivity to one gray level is a nuisance diagnostic, never a source vote."""
    hist = np.zeros(256, dtype=np.int64)
    for y in range(0, image.height, 256):
        strip = image.crop((0, y, image.width, min(y + 256, image.height)))
        hist += np.bincount(np.asarray(strip).min(2).ravel(), minlength=256)
    near = int(hist[248:].sum())
    return dict(
        near_white=near,
        pure_white=int(hist[255]),
        pixels=image.width * image.height,
        ratio_255=int(hist[255]) / near if near else None,
        ratio_254=int(hist[254:].sum()) / near if near else None,
        use="diagnostic_only",
    )


def _legend(rgb, bottom, floor):
    # Compact aligned rectangles only. Neither the number of colours nor OCR
    # token count is the number of legend entries.
    if bottom < 6:
        return []
    mask = (np.ptp(rgb[:bottom], axis=2) >= floor).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    comps = cv2.connectedComponentsWithStats(mask)[2][1:]
    boxes = [
        [int(x), int(y), int(x + w), int(y + h)]
        for x, y, w, h, n in comps
        if min(w, h) >= 5
        and 0.5 <= w / h <= 5
        and n >= 0.82 * w * h
        and h <= 0.12 * len(rgb)
    ]
    if len(boxes) > 100:
        return []
    return [
        b
        for b in boxes
        if any(
            abs((b[1] + b[3]) - (a[1] + a[3])) <= 5
            and abs((a[2] - a[0]) - (b[2] - b[0])) <= max(3, 0.2 * (b[2] - b[0]))
            and abs((a[3] - a[1]) - (b[3] - b[1])) <= 3
            and abs(a[0] - b[0]) > 1.4 * (b[2] - b[0])
            for a in boxes
            if a != b
        )
    ]


def _bars(rgb, floor):
    """Find a shared baseline, then split touching colour runs at height or fill changes."""
    h, w = rgb.shape[:2]
    if h < 48 or w < 48:
        return None
    color = (np.ptp(rgb, axis=2) >= floor).astype("uint8")
    color = cv2.morphologyEx(color, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    color = cv2.morphologyEx(color, cv2.MORPH_OPEN, np.ones((7, 3), np.uint8))
    bottoms = h - color[::-1].argmax(0)
    hist = np.bincount(bottoms[color.any(0)], minlength=h + 1)
    base = int(hist.argmax())
    if base < h * 0.3 or hist[base] < max(20, w * 0.1):
        return None
    # Compute the top of the contiguous coloured run ending at the baseline.
    heights = 3 + np.argmin(
        np.vstack((color[: base - 3][::-1], np.zeros((1, w), np.uint8))), 0
    )
    valid = heights >= max(8, 0.035 * h)
    stripe = np.median(rgb[base - 7 : base - 2], axis=0).astype(float)
    edges = np.zeros(w + 1, bool)
    edges[0] = edges[w] = True
    edges[1:w] = (
        np.diff(valid)
        | (np.abs(np.diff(heights)) > 3)
        | (np.max(np.abs(np.diff(stripe, axis=0)), axis=1) > 38)
    )
    idx = np.flatnonzero(edges).tolist()
    bars = []
    for x, u in zip(idx, idx[1:]):
        if not valid[x] or u - x < 4 or u - x > 0.2 * w:
            continue
        height = int(np.median(heights[x:u]))
        if height < u - x or np.ptp(heights[x:u]) > 3:
            continue
        bars.append([x, base - height, u, base])
    if not 4 <= len(bars) <= 150:
        return None
    width = median(b[2] - b[0] for b in bars)
    if any(not 0.55 * width <= b[2] - b[0] <= 1.7 * width for b in bars):
        return None
    groups = [[]]
    for b in bars:
        if groups[-1] and b[0] - groups[-1][-1][2] > max(7, 0.85 * width):
            groups.append([])
        groups[-1].append(b)
    if len(groups) < 2 or min(map(len, groups)) < 2:
        return None
    legend = _legend(rgb, min(b[1] for b in bars) - 1, floor)
    return dict(
        groups=groups,
        counts=list(map(len, groups)),
        legend=legend,
        box=[bars[0][0], min(b[1] for b in bars), bars[-1][2], base],
    )


def grouped_bars(rgb):
    trials = [_bars(rgb, floor) for floor in (8, 10, 12, 16, 20)]

    def key(t):
        return tuple(t["counts"]), len(t["legend"])

    agree = Counter(key(t) for t in trials if t)
    if not agree:
        return None
    best, n = agree.most_common(1)[0]
    result = next(t for t in trials if t and key(t) == best)
    counts, legend = best
    result.update(
        repeats=n,
        trials=len(trials),
        status="unstable"
        if n < 3
        else "review"
        if len(set(counts)) > 1 or (legend >= 2 and legend != counts[0])
        else "consistent"
        if legend >= 2
        else "no_legend",
    )
    return result


def _round_nodes(rgb):
    """Check a ring around a filled oval, using peers to reject isolated decorations."""
    h, w = rgb.shape[:2]
    delta = np.ptp(rgb, axis=2)
    filled = (delta >= 18).astype("uint8")
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    contours = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    nodes = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:200]:
        x, y, a, b = cv2.boundingRect(c)
        if min(a, b) < 14 or not 0.55 <= a / b <= 1.95 or max(a, b) > 0.22 * min(w, h):
            continue
        if not 0.64 < cv2.contourArea(c) / (a * b) < 0.87:
            continue
        if cv2.contourArea(c) < 0.9 * cv2.contourArea(cv2.convexHull(c)):
            continue
        pad = max(7, round(0.35 * max(a, b)))
        box = [x - pad, y - pad, x + a + pad, y + b + pad]
        if min(box) < 0 or box[2] > w or box[3] > h:
            continue
        patch = rgb[y - pad : y + b + pad, x - pad : x + a + pad]
        yy, xx = np.ogrid[: len(patch), : patch.shape[1]]
        r = ((xx - pad - (a - 1) / 2) / (a / 2)) ** 2 + (
            (yy - pad - (b - 1) / 2) / (b / 2)
        ) ** 2
        ink = (patch.min(2) < 190) | (np.ptp(patch, axis=2) > 24)
        contact = int((ink & (r > 1.22**2) & (r < 1.62**2)).sum())
        nodes.append(dict(box=box, oval=[x, y, x + a, y + b], ring_ink=contact))
    for item in nodes:
        x, y, a, b = item["oval"]
        peers = [
            r
            for r in nodes
            if r is not item
            and 0.7 <= (r["oval"][2] - r["oval"][0]) / (a - x) <= 1.4
            and 0.7 <= (r["oval"][3] - r["oval"][1]) / (b - y) <= 1.4
        ]
        item["connected_peers"] = sum(r["ring_ink"] >= 10 for r in peers)
        item["review"] = item["ring_ink"] == 0 and item["connected_peers"] >= 2
    return nodes


def _arrows(rgb):
    # Require an extended shaft and a fully in-frame empty area ahead of the tip.
    mask = (rgb.min(2) < 175).astype("uint8")
    h, w = mask.shape
    out = []
    for a in arrow_tool.detect(mask)[0]:
        length = a["length"]
        if length < 7:
            continue
        v = np.array(a["direction"])
        tip = np.array(a["tip"])
        # A glyph may resemble a head, but rarely has a long bare shaft.
        samples = np.linspace(length * 1.2, max(36, 3 * length), 14)
        lateral = np.array([-v[1], v[0]]) * max(5, 0.5 * length)
        if not all(arrow_tool._on(mask, tip - v * t, 1) for t in samples):
            continue
        if (
            sum(
                arrow_tool._on(mask, tip - v * t + s * lateral, 0)
                for s in (-1, 1)
                for t in samples
            )
            > 3
        ):
            continue
        x, y = np.rint(tip + v * length).astype(int).tolist()
        d = max(4, round(0.55 * length))
        if (
            x - d < 0
            or y - d < 0
            or x + d >= w
            or y + d >= h
            or mask[y - d : y + d + 1, x - d : x + d + 1].any()
        ):
            continue
        u, b = a["tip"]
        r = round(3.5 * length)
        out.append(
            dict(
                tip=[u, b],
                empty_box=[x - d, y - d, x + d + 1, y + d + 1],
                box=[
                    max(0, u - r),
                    max(0, b - r),
                    min(w, u + r + 1),
                    min(h, b + r + 1),
                ],
            )
        )
    return out


def scan(image):
    """Bounded pixel audit, with no model, path, reference image or ground truth."""
    thumb = image.copy()
    thumb.thumbnail((1800, 1800))
    rgb = np.asarray(thumb)
    sx, sy = image.width / thumb.width, image.height / thumb.height

    def scale(coords):
        return [round(k * (sy if j % 2 else sx)) for j, k in enumerate(coords)]

    bars = grouped_bars(rgb)
    if bars:
        bars["box"] = scale(bars["box"])
        bars["groups"] = [[scale(b) for b in group] for group in bars["groups"]]
        bars["legend"] = [scale(b) for b in bars["legend"]]
    nodes = _round_nodes(rgb)
    for node in nodes:
        for k in ("box", "oval"):
            node[k] = scale(node[k])
    arrows = [] if bars and bars["status"] != "unstable" else _arrows(rgb)
    for row in arrows:
        for k in ("tip", "box", "empty_box"):
            row[k] = scale(row[k])
    return dict(
        size=list(image.size),
        sample_size=list(thumb.size),
        background=background(image),
        bars=bars,
        nodes=nodes,
        free_tips=arrows,
    )


def facts(report, role):
    """Small, addressable records. Full masks / coordinates stay out of the prompt."""
    bars = report.get("bars")
    if role == "encoding" and bars and bars["status"] == "review":
        yield dict(
            kind="bar_count",
            box=bars["box"],
            legend=len(bars["legend"]),
            counts=bars["counts"],
            repeats=bars["repeats"],
            trials=bars["trials"],
        )
    if role == "connections":
        for n in report["nodes"]:
            if n["review"]:
                yield dict(kind="empty_ring", **n)
        for a in report["free_tips"]:
            if not a.get("text_overlap"):
                yield dict(kind="empty_tip", **a)


def leads(report, role, *, all_matches=False):
    """Keep every location for render_four and the first of each kind for tool_first."""
    seen = set()
    for i, row in enumerate(facts(report, role), 1):
        kind = row["kind"]
        if not all_matches and kind in seen:
            continue
        seen.add(kind)
        boxes = [row["box"]]
        if kind == "bar_count":
            legend = report["bars"]["legend"]
            if legend:
                x, y, u, v = zip(*legend)
                boxes.append([min(x), min(y), max(u), max(v)])
            finding = (
                f"按横向间隔分组，从左至右柱数 {row['counts']}，上方对齐色块数 {row['legend']}。"
                f"在 {row['trials']} 次分割中有 {row['repeats']} 次得到这一组合。需复核分组和图例。"
            )
            alternative = "检查缺失系列、部分图例、遮挡、堆叠和分割误差。"
        elif kind == "empty_ring":
            finding = (
                f"椭圆区域 {row['oval']} 的外围采样环没有检出可见线条像素，"
                f"同尺寸的其他 {row['connected_peers']} 处环内检出笔画。需核实是否为孤立节点。"
            )
            alternative = "独立图例、示意省略、浅色虚线或环外连线都可能解释。"
        else:
            finding = f"疑似箭头尖端 {row['tip']} 前方采样框 {row['empty_box']} 未检出深色目标。"
            alternative = "自由指向、文字笔画、留白、浅色目标或箭头方向识别错误。"
        yield dict(
            region="ALL",
            location=f"原图像素框 {boxes}",
            comparison_boxes=boxes,
            finding=finding,
            alternative=alternative,
            direction="neutral",
            origin_fact=f"{role}.0.probe.{i}",
        )


def automatic_text(words, size):
    """Select repeated OCR words first, then comparable characters. No reference set."""
    w, h = size
    words = [
        r
        for r in words
        if r["confidence"] >= 0.8
        and any(c.isalnum() for c in r["text"])
        and r["box"][3] - r["box"][1] >= 9
        and len(r["text"]) <= 32
    ]
    counts = Counter(r["text"] for r in words)
    freq = Counter(c for r in words for c in set(r["text"]) if c.isalnum())
    boxes = []

    def priority(r):
        return (
            counts[r["text"]] >= 2,
            sum(freq[c] > 1 for c in set(r["text"])),
            r["confidence"],
        )

    for r in sorted(words, key=priority, reverse=True):
        x, y, u, v = r["box"]
        box = [
            max(0, (x - 2) * 1000 // w),
            max(0, (y - 2) * 1000 // h),
            min(1000, ((u + 2) * 1000 + w - 1) // w),
            min(1000, ((v + 2) * 1000 + h - 1) // h),
        ]
        if box not in boxes:
            boxes.append(box)
        if len(boxes) == 4:
            break
    return dict(
        kind="term" if boxes else "other",
        boxes=boxes,
        tools=["text_region", "glyph", "typography", "consistency"] if boxes else [],
    )


def require(plan, *tools):
    return dict(plan, tools=list(dict.fromkeys([*plan["tools"], *tools])))


def route(route, report):
    # A planning model cannot silently veto a measured discrepancy.
    from .paper import PAPER_ROLES

    selected = set(route["roles"])
    if report["bars"] and report["bars"]["status"] != "unstable":
        selected.add("encoding")
    if any(facts(report, "connections")):
        selected.add("connections")
    return dict(
        route,
        planned_roles=route["roles"],
        roles=[r for r in PAPER_ROLES if r in selected],
    )


def mask_text(report, words):
    for tip in report["free_tips"]:
        x, y = tip["tip"]
        tip["text_overlap"] = any(
            w["confidence"] >= 0.8 and a - 1 <= x <= c and b - 1 <= y <= d
            for w in words
            for a, b, c, d in [w["box"]]
        )


def preflight(image, engine="tesseract", pp_formula=False, *, all_matches=False):
    """First checkpoint is available even if the first model request fails."""
    from . import notation, policy
    from .views import measure_text_edges

    probe = scan(image)
    edges = measure_text_edges(image, include_words=True)
    words = edges.get("words", [])
    mask_text(probe, words)
    notes = notation.measure(
        image, automatic_text(words, image.size), engine, pp_formula, all_matches=all_matches
    )
    seeds = [
        dict(role=r, **e) for r in ("encoding", "connections") for e in leads(probe, r, all_matches=all_matches)
    ]
    seeds.extend(
        dict(role="notation", **e)
        for e in policy.measurement_leads("notation", notes, image.size, all_matches=all_matches)
    )
    return dict(probes=probe, text_edges=edges, notation=notes, leads=seeds)
