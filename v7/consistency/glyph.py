"""Offline feasibility probe for repeated printed glyphs. No source decisions."""

import os, re, subprocess
from collections import defaultdict


import cv2
import numpy as np

cv2.setNumThreads(1)
os.environ["OMP_THREAD_LIMIT"] = "1"
PAT = re.compile(r"x_bboxes (\d+) (\d+) (\d+) (\d+); x_conf ([\d.]+)['\"]>([A-Za-z0-9])</span>")
VERSION = "glyph-trial-1"


def ocr(g, scale):
    x = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else g
    cmd = ["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "11", "-c", "hocr_char_boxes=1", "hocr"]
    r = subprocess.run(cmd, input=cv2.imencode(".png", x)[1].tobytes(), capture_output=True, timeout=100)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[-300:])
    for x, y, u, v, conf, ch in PAT.findall(r.stdout.decode("utf8", errors="replace")):
        if float(conf) >= 95 and ch not in "ijIl":
            yield ch, np.array([int(x), int(y), int(u), int(v)]) / scale


def components(g):
    n, labels, stats, _ = cv2.connectedComponentsWithStats((g < 160).astype("uint8"), 8)
    out = {}
    for scale in (1, 1.5):
        matches = defaultdict(set)
        for ch, b in ocr(g, scale):
            x, y, u, v = np.rint(b).astype(int)
            if v - y < 8 or u - x < 3 or v - y > 99 or u - x > 110:
                continue
            ids, count = np.unique(labels[y:v, x:u], return_counts=True)
            if not len(ids) or ids[-1] == 0:
                continue
            k = int(ids[np.argmax(count * (ids > 0))])
            l, t, w, h, area = map(int, stats[k])
            if not (
                9 <= h <= 90
                and 4 <= w <= 100
                and 0.18 <= w / h <= 1.65
                and 0.12 <= area / (w * h) <= 0.85
            ):
                continue
            common = max(0, min(u, l + w) - max(x, l)) * max(0, min(v, t + h) - max(y, t))
            if common / (w * h + (u - x) * (v - y) - common) < 0.68:
                continue
            patch = g[t : t + h, l : l + w]
            if np.median(patch[patch < 160]) > 130 or np.percentile(patch, 90) < 220:
                continue
            if np.count_nonzero((labels[t : t + h, l : l + w] != k) & (patch < 160)) > max(
                2, 0.04 * area
            ):
                continue
            matches[k].add(ch)
        out[scale] = matches
    glyphs = []
    for k, c in out[1].items():
        if len(c) == 1 and c == out[1.5].get(k):
            l, t, w, h, _ = map(int, stats[k])
            glyphs.append(dict(ch=next(iter(c)), box=[l, t, l + w, t + h], w=w, h=h))
    return glyphs


def groups(glyphs):
    pool = defaultdict(list)
    for item in sorted(glyphs, key=lambda a: (a["ch"], a["h"], a["w"], a["box"])):
        bands = pool[item["ch"]]
        for band in bands:
            if all(
                max(max(a[k] for a in band), item[k]) / min(min(a[k] for a in band), item[k]) <= 1.16
                for k in ("w", "h")
            ):
                band.append(item)
                break
        else:
            bands.append([item])
    for bands in pool.values():
        for items in bands:
            if len(items) >= 3:
                yield sorted(items, key=lambda a: (a["box"][1], a["box"][0]))[:12]


def canvas(crop, h, w):
    # Align by centre, zero background, one pixel of margin plus room for shifts.
    y, x = crop.shape
    mat = np.float32([[1, 0, (w + 6 - x) / 2], [0, 1, (h + 6 - y) / 2]])
    return cv2.warpAffine(crop, mat, (w + 6, h + 6), flags=cv2.INTER_LINEAR)


def ink(g, item):
    x, y, u, v = item["box"]
    patch = g[y:v, x:u].astype(np.float32)
    black, white = np.percentile(patch, [5, 95])
    return np.clip((white - patch) / max(white - black, 1), 0, 1).astype(np.float32)


def loss(a, b):
    return np.abs(a - b).sum(axis=(-2, -1)) / np.maximum(
        a.sum(axis=(-2, -1)) + b.sum(axis=(-2, -1)), 1e-6
    )
