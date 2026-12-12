"""Find enclosed diagram symbols and separate them from connector ink."""

import cv2
import numpy as np


def ink_mask(image):
    rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    background = int(np.median(gray))
    if background < 125:
        gray, background = 255 - gray, 255 - background
    return ((gray < background - 48) | (np.ptp(rgb, axis=2) > 58)).astype(np.uint8)


def _iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def detect(mask, tokens, hints):
    """Allow model boxes for unframed nodes but mark their origin explicitly."""
    h, w = mask.shape
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    nodes = []
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:400]:
        x, y, dx, dy = cv2.boundingRect(c)
        if min(dx, dy) < 15 or dx * dy < 460 or dx * dy > 0.75 * w * h:
            continue
        area = cv2.contourArea(c)
        if area < 0.4 * dx * dy or area < 0.87 * cv2.contourArea(cv2.convexHull(c)):
            continue
        poly = cv2.approxPolyDP(c, 0.018 * cv2.arcLength(c, True), True)
        if not 4 <= len(poly) <= 12:
            continue
        box = [x, y, x + dx, y + dy]
        if any(_iou(n["box"], box) > 0.65 for n in nodes):
            continue
        shape = ("rectangle" if area > 0.83 * dx * dy else "diamond") if len(poly) == 4 else "rounded"
        polygon = poly.reshape(-1, 2).tolist()
        if shape == "rectangle":
            # Polygon approximation can leave tiny diagonal corners of a rounded box.
            polygon = [[x, y], [x + dx - 1, y], [x + dx - 1, y + dy - 1], [x, y + dy - 1]]
        nodes.append(dict(box=box, shape=shape, source="contour", polygon=polygon))
    for box in hints:
        a, b, c, d = box
        if min(c - a, d - b) >= 8 and not any(_iou(n["box"], box) > 0.45 for n in nodes):
            nodes.append(
                dict(
                    box=box,
                    source="hint",
                    shape="unknown",
                    polygon=[[a, b], [c - 1, b], [c - 1, d - 1], [a, d - 1]],
                )
            )

    # A container around two or more symbols is not one giant solid module.
    def contains(box, inner):
        a, b, c, d = box
        x, y, u, v = inner
        return a < x and b < y and c > u and d > v

    nodes = [n for n in nodes if sum(contains(n["box"], m["box"]) for m in nodes) < 2]
    nodes = sorted(nodes, key=lambda n: (n["box"][0], n["box"][1]))[:80]
    erase = np.zeros_like(mask)
    for i, n in enumerate(nodes, 1):
        poly = np.asarray(n["polygon"], dtype=np.int32)
        cv2.fillPoly(erase, [poly], 1)
        words = []
        for word in tokens:
            a, b, c, d = word["box"]
            if (
                word["confidence"] >= 0.55
                and cv2.pointPolygonTest(poly, ((a + c) / 2, (b + d) / 2), False) >= 0
            ):
                words.append(word["text"])
        n.update(id=f"N{i}", text=" ".join(words)[:80])
    paths = mask.copy()
    paths[cv2.dilate(erase, np.ones((5, 5), np.uint8)) > 0] = 0
    for word in tokens:
        if word["confidence"] >= 0.8 and any(ch.isalnum() for ch in word["text"]):
            a, b, c, d = word["box"]
            if (c - a) < 14 * (d - b):
                paths[max(0, b) : d, max(0, a) : c] = 0
    return nodes, paths


def read_interiors(panel, nodes, extract, engine):
    """One batched OCR retry without borders, arrows or other panels."""
    from PIL import Image

    missing = [n for n in nodes if not n["text"] or not n["text"].strip().isalnum()][:24]
    if not missing:
        return
    canvas = Image.new("RGB", (320, 80 * len(missing)), "white")
    for i, n in enumerate(missing):
        x, y, u, v = n["box"]
        patch = panel.crop((x + 3, y + 3, u - 3, v - 3))
        patch.thumbnail((300, 70))
        canvas.paste(patch, ((320 - patch.width) // 2, i * 80 + (80 - patch.height) // 2))
    labels = [[] for _ in missing]
    for word in extract(canvas, engine):
        _, y, _, v = word["box"]
        row = (y + v) // 160
        if 0 <= row < len(labels) and word["confidence"] >= 0.65 and any(ch.isalnum() for ch in word["text"]):
            labels[row].append(word["text"])
    for n, words in zip(missing, labels):
        if words:
            n["text"] = " ".join(words)[:80]
