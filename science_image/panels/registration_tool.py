"""Verify a proposed zoom or mask and report post-registration residuals."""

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .panel_layout_tool import iou


def _patch(image, box):
    patch = image.crop(box).convert("L")
    patch.thumbnail((384, 384))
    a, b, c, d = box
    scale = np.array([[(c - a) / patch.width, 0, a], [0, (d - b) / patch.height, b], [0, 0, 1.0]])
    return np.asarray(patch), scale


def _mask_support(src, dst):
    # Fraction of mask edges near image edges. No assertion about segmentation accuracy.
    a = cv2.Canny(src, 45, 110)
    b = cv2.Canny(dst, 45, 110)
    if min(np.count_nonzero(a), np.count_nonzero(b)) < 12:
        return None
    near = cv2.dilate(a, np.ones((5, 5), np.uint8))
    return round(float(np.mean(near[b > 0] > 0)), 4)


def _mapped_box(target, inverse):
    x, y, u, v = target
    points = np.array([[[x, y], [u, y], [x, v], [u, v]]], dtype=np.float64)
    mapped = cv2.transform(points, inverse[:2])[0]
    return np.rint(np.r_[mapped.min(axis=0), mapped.max(axis=0)]).astype(int).tolist()


def analyze(image, panels, links, matches, focus):
    boxes = {p["id"]: p["box"] for p in panels}
    pairs = {frozenset(m["pair"]): m for m in matches}
    results = []
    for link in links:
        key, other = link["pair"]
        a, b = boxes[key], boxes[other]
        row = dict(pair=link["pair"], relation=link["relation"], status="unverified")
        results.append(row)
        match = pairs.get(frozenset(link["pair"]), {})
        if match.get("status") != "measured":
            continue
        src, to_src = _patch(image, a)
        dst, to_dst = _patch(image, b)
        size = dst.shape[::-1]
        if link["relation"] == "mask":
            row["mask_edge_support"] = _mask_support(cv2.resize(src, size), dst)
        if (
            link["relation"] == "zoom"
            and focus
            and (a[0] <= focus[0] < focus[2] <= a[2] and a[1] <= focus[1] < focus[3] <= a[3])
        ):
            crop, _ = _patch(image, focus)
            if min(crop.shape) >= 8 and crop.std() >= 5:
                candidate = cv2.resize(crop, size)
                row["focus_xyxy"] = focus
                row["focus_ssim"] = round(float(structural_similarity(candidate, dst, data_range=255)), 4)
        if not match.get("local"):
            continue
        matrix = np.vstack((match["local"]["matrix_xy"], [0, 0, 1]))
        if key != match["pair"][0]:
            matrix = np.linalg.inv(matrix)
        transform = np.linalg.inv(to_dst) @ matrix @ to_src
        aligned = cv2.warpAffine(src, transform[:2], size)
        valid = cv2.warpAffine(np.full(src.shape, 255, np.uint8), transform[:2], size) == 255
        if valid.sum() < 64:
            continue
        diff = cv2.absdiff(aligned, dst)
        row.update(
            status="registered",
            overlap_fraction=round(float(valid.mean()), 4),
            mean_abs_error=round(float(diff[valid].mean()), 2),
        )
        if "focus_xyxy" in row:
            mapped = _mapped_box(b, np.linalg.inv(matrix))
            row.update(mapped_xyxy=mapped, focus_iou=round(iou(mapped, focus), 4))
    return results
