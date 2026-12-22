"""准备模型实际看到的图，并把每个局部视图映射回原图像素坐标。"""

import hashlib
import io
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .paper import paper_tiles
import csv
import shutil
import subprocess

REGIONS = ("ALL", "TL", "TR", "BL", "BR")
def measure_whitespace(image):
    """对白底论文插图统计近白像素和近乎空白的网格，RGB 已合成在白底上。"""
    pixels = np.asarray(image)
    white = pixels.min(axis=2) >= 245
    height, width = white.shape
    empty_area = 0
    for stripe in np.array_split(white, min(16, height), axis=0):
        for tile in np.array_split(stripe, min(16, width), axis=1):
            if tile.mean() >= 0.995:
                empty_area += tile.size
    return {
        "near_white_pct": round(100 * float(white.mean()), 2),
        "near_empty_tile_area_pct": round(100 * empty_area / white.size, 2),
    }


def rising_edges(row, low, high):
    """返回每条暗到亮边缘的中点，以及局部 10%–90% 过渡宽度。"""
    mid = (low + high) / 2
    edges = []

    for i in np.flatnonzero((row[:-1] <= mid) & (row[1:] > mid)):
        a, b = i, i + 1

        # 沿当前边缘寻找暗端和亮端，得到该笔画的局部对比度。
        while a > 0 and row[a - 1] <= row[a]:
            a -= 1
        while b + 1 < len(row) and row[b + 1] >= row[b]:
            b += 1

        dark, bright = float(row[a]), float(row[b])
        if bright - dark < 0.75 * (high - low):
            continue

        levels = dark + (bright - dark) * np.array([0.1, 0.5, 0.9])
        left, center, right = np.interp(
            levels, row[a:b + 1], np.arange(a, b + 1)
        )
        edges.append((center, right - left))

    return edges


def measure_text_edges(image, *, include_words=False):
    """在原始分辨率的 OCR 文字框内测量近竖直笔画的边缘。"""
    result = {"status": "ok", "threshold_px": 5.0, "edges": []}

    if not shutil.which("tesseract"):
        result["status"] = "ocr_unavailable"
        return result

    gray = image.convert("L")
    buf = io.BytesIO()
    gray.save(buf, format="PNG")

    try:
        proc = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "11", "tsv"],
            input=buf.getvalue(),
            capture_output=True,
            check=True,
            timeout=90,
        )
    except (OSError, subprocess.SubprocessError):
        result["status"] = "ocr_failed"
        return result

    pixels = np.asarray(gray)
    rows = csv.DictReader(
        io.StringIO(proc.stdout.decode("utf-8")),
        delimiter="\t",
        quoting=csv.QUOTE_NONE,
    )

    for word in rows:
        # TSV 的第 5 级对应单词框。跳过低置信度和纯标点。
        if word["level"] != "5" or float(word["conf"]) < 60:
            continue
        if not any(ch.isalnum() for ch in (word["text"] or "")):
            continue

        x, y, w, h = (
            int(word[k]) for k in ("left", "top", "width", "height")
        )
        if include_words:
            result.setdefault("words", []).append(dict(
                text=word["text"][:120], box=[x, y, x+w, y+h], confidence=round(float(word["conf"])/100, 3)
            ))
        if h < 10 or w < 4:
            continue

        patch = pixels[y:y + h, x:x + w]
        low, high = np.percentile(patch, [10, 90])
        if high - low < 60:
            continue

        # 在文字框中部取五条水平扫描线，保留原图像素尺度。
        cy = y + h // 2
        x0 = max(0, x - 4)
        strip = pixels[cy - 2:cy + 3, x0:x + w + 4]
        scans = [rising_edges(line, low, high) for line in strip]

        for center, _ in scans[2]:
            widths = []
            for scan in scans:
                matches = [
                    width for pos, width in scan if abs(pos - center) <= 1.0
                ]
                if len(matches) == 1:
                    widths.append(matches[0])

            if len(widths) < 4 or not (x <= x0 + center < x + w):
                continue

            width = float(np.median(widths))
            result["edges"].append({
                "xy": [round(x0 + center), cy],
                "width_px": width,
                "warning": width > result["threshold_px"],
            })

    if not result["edges"]:
        result["status"] = "no_measurable_edge"

    return result

def thumbnail(image, side):
    copy = image.copy()
    copy.thumbnail((side, side), Image.Resampling.LANCZOS)
    return copy


def contact_sheet(items, side=320, *, labels=True):
    """给复核用的裁剪拼图加英文编号，标签区与像素区分开。"""
    patches = [(label, thumbnail(image, side)) for label, image in items]
    columns = min(2, len(patches))
    rows = (len(patches) + columns - 1) // columns
    widths = [max(max(140, patch.width) for _, patch in patches[col::columns]) for col in range(columns)]
    heights = [24 + max(patch.height for _, patch in patches[row*columns:(row+1)*columns]) for row in range(rows)]
    sheet = Image.new("RGB", (sum(widths), sum(heights)), "white")
    pen = ImageDraw.Draw(sheet)
    for i, (label, patch) in enumerate(patches):
        x, y = sum(widths[:i % columns]), sum(heights[:i // columns])
        if labels:
            pen.text((x + 4, y + 3), label, fill="black")
        sheet.paste(patch, (x, y + 24))
    if not labels:
        sheet.info["crop_order"] = [label for label, _ in patches]
    return sheet


def candidate_boxes(image):
    """在缩略灰度图上比较不重叠方块，返回局部细节和最佳重复候选。"""
    small = thumbnail(image.convert("L"), 512)
    gray = np.asarray(small, dtype=np.float32)
    w, h = small.size
    step = max(8, min(w, h) // 6)
    boxes, vectors, deviations = [], [], []
    for y in range(0, h - step + 1, step):
        for x in range(0, w - step + 1, step):
            block = gray[y:y + step, x:x + step]
            deviation = float(block.std())
            if deviation < 5:  # 近乎纯色的背景没有足够纹理
                continue
            patch = np.asarray(Image.fromarray(block).resize((16, 16), Image.Resampling.BILINEAR))
            centered = patch.ravel() - patch.mean()
            norm = float(np.linalg.norm(centered))
            if norm < 1:
                continue
            boxes.append((round(x * image.width / w), round(y * image.height / h),
                          round((x + step) * image.width / w), round((y + step) * image.height / h)))
            vectors.append(centered / norm)
            deviations.append(deviation)
    if not boxes:
        return {}, None
    result = {"DETAIL": [boxes[int(np.argmax(deviations))]]}
    if len(boxes) < 2:
        return result, None
    # 点积是归一化互相关，选相似度最大的两个不同方块。
    matrix = np.stack(vectors)
    scores = matrix @ matrix.T
    np.fill_diagonal(scores, -np.inf)
    a, b = np.unravel_index(int(scores.argmax()), scores.shape)
    result["PAIR"] = [boxes[a], boxes[b]]
    return result, round(float(np.clip(scores[a, b], -1, 1)), 3)


class ImageViews:
    def __init__(self, path, side=1024, profile="microscopy"):
        if profile not in ("paper", "microscopy"):
            raise ValueError("未知图像配置。")
        self.profile = profile
        path = Path(path)
        if path.stat().st_size > 256 * 1024**2:
            raise ValueError("单张文件超过 256 MiB，请导出一个代表性视野。")
        raw = path.read_bytes()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                opened = Image.open(io.BytesIO(raw))
        except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
            raise ValueError("图像尺寸过大，请导出一个代表性视野。") from exc
        with opened:
            if getattr(opened, "n_frames", 1) != 1:
                raise ValueError("输入包含多帧，请先导出要检测的那一帧。")
            if opened.width * opened.height > 40_000_000 or min(opened.size) < 8:
                raise ValueError("图像短边至少为 8 像素，总像素请控制在 4000 万以内。")
            mode = opened.mode
            image = ImageOps.exif_transpose(opened)
            note = "按原始灰度或颜色转换为 RGB，透明背景合成到白色。"
            if mode in ("I", "F") or mode.startswith("I;16"):
                pixels = np.asarray(image, dtype=np.float64)
                if not np.isfinite(pixels).all():
                    raise ValueError("灰度图含非有限值，请先确定显示窗口并导出。")
                low, high = float(pixels.min()), float(pixels.max())
                scaled = (pixels - low) * (255 / (high - low)) if high > low else np.zeros(image.size[::-1])
                image = Image.fromarray(scaled.astype("uint8"))
                note = f"灰度显示窗口 [{low:g}, {high:g}]，线性映射到 8 位。"
            rgba = image.convert("RGBA")
            self.image = Image.new("RGB", image.size, "white")
            self.image.paste(rgba, mask=rgba.getchannel("A"))
        w, h = self.image.size
        self.boxes = {"ALL": [(0, 0, w, h)]}
        for idx, name in enumerate(REGIONS[1:]):
            x, y = idx % 2, idx // 2
            self.boxes[name] = [(w*x//2, h*y//2, w*(x+1)//2, h*(y+1)//2)]
        if profile == "paper":
            extra, score = paper_tiles(w, h), None
        else:
            extra, score = candidate_boxes(self.image)
        self.boxes.update(extra)
        self.overview = thumbnail(self.image, side)
        self.info = {"sha256": hashlib.sha256(raw).hexdigest(), "size": [w, h],
                     "original_mode": mode, "overview_size": list(self.overview.size),
                     "profile": profile, "display": note, "boxes_xyxy": self.boxes, "pair_ncc": score}

    def sheet(self, entries):
        crops = [(f"{label} {region} {i+1}", self.image.crop(box))
                 for label, region in entries for i, box in enumerate(self.boxes[region])]
        size = 448 if self.profile == "paper" else 320
        return contact_sheet(crops, side=size, labels="rendering" not in self.info) if crops else None
