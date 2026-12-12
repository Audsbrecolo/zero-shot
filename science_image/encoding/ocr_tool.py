"""Read the same RGB pixels the agent sees, keeping boxes in original xyxy coordinates."""
import csv
import io
import math
import re
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image


NUMBER = re.compile(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([%°μa-zA-Z/²³]*)")


def token(text, box, confidence, *, preserve_raw=False):
    raw = text
    text = text.strip().replace("−", "-").replace("–", "-")
    row = dict(text=text[:120], box=list(map(int, box)), confidence=round(float(confidence), 3))
    if preserve_raw:
        row["raw"] = raw[:120]
    match = NUMBER.fullmatch(text)
    if match and math.isfinite(v := float(match[1])) and abs(v) < 1e30:
        row.update(value=v, unit=match[2])
    return row


@lru_cache(maxsize=1)
def _paddle():
    from paddleocr import PaddleOCR
    return PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False,
                     use_textline_orientation=False, device="cpu")


def extract(image, engine="tesseract", *, preserve_raw=False):
    if engine == "paddle":
        page = next(iter(_paddle().predict(np.asarray(image)[:, :, ::-1].copy())))
        return [token(t, b, s, preserve_raw=preserve_raw) for t, b, s in zip(page["rec_texts"], page["rec_boxes"], page["rec_scores"])]
    if engine != "tesseract":
        raise ValueError("未知 OCR 引擎")
    if preserve_raw:
        # Agent 3 compares complete readings. Do not replace text with isolated numbers.
        return _read(image, preserve_raw=True)
    words = _read(image)
    if image.width*image.height > 4_000_000:
        return words
    # Isolate dark annotations from coloured bars. Keep the original pass for coloured text.
    rgb = np.array(image)
    rgb[np.ptp(rgb, axis=-1) > 15] = 255
    enlarged = Image.fromarray(rgb).resize((2*image.width, 2*image.height))
    clean = _read(enlarged, 2)
    numbers = [t for t in clean if "value" in t and t["confidence"] >= .7]
    keep = []
    for t in words:
        x, y, r, b = t["box"]
        if not any(a-1 <= (x+r)/2 <= c+1 and u-1 <= (y+b)/2 <= v+1
                   for a, u, c, v in (n["box"] for n in numbers)):
            keep.append(t)
    return numbers+keep


def _read(image, scale=1, *, preserve_raw=False):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    proc = subprocess.run(["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "6", "tsv"],
                          input=buf.getvalue(), capture_output=True, check=True, timeout=60)
    rows = csv.DictReader(io.StringIO(proc.stdout.decode("utf8")), delimiter="\t", quoting=csv.QUOTE_NONE)
    result = []
    for row in rows:
        if row["level"] == "5" and row["text"]:
            x, y, w, h = (int(row[k]) for k in ("left", "top", "width", "height"))
            result.append(token(row["text"], [round(v/scale) for v in (x, y, x+w, y+h)], float(row["conf"])/100,
                                preserve_raw=preserve_raw))
    return result
