"""Compare whole panels and find local correspondences, without scoring image origin."""

from itertools import combinations

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .panel_layout_tool import iou


def _features(gray, sift):
    keys, desc = sift.detectAndCompute(gray, None)
    return np.asarray([p.pt for p in keys], dtype=np.float32), desc


def _hash(gray):
    coeff = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype("float32"))
    low = coeff[:8, :8].ravel()[1:]
    return low > np.median(low)


def _prepare(image, box, sift):
    patch = image.crop(box).convert("L")
    patch.thumbnail((384, 384))
    a = np.asarray(patch)
    if min(a.shape) < 16 or a.std() < 5:
        return None
    small = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)
    variants = []
    for reflected in (False, True):
        for turn in range(4):
            tile = np.rot90(np.fliplr(small) if reflected else small, turn).copy()
            variants.append((tile, _hash(tile), reflected, turn))
    x, y, u, v = box
    to_image = np.array([[(u - x) / patch.width, 0, x], [0, (v - y) / patch.height, y], [0, 0, 1.0]])
    return dict(
        gray=a,
        variants=variants,
        to_image=to_image,
        features=[_features(a, sift), _features(cv2.flip(a, 1), sift)],
    )


def _whole(a, b):
    reference, code, _, _ = b["variants"][0]
    scored = []
    for tile, bits, mirror, turn in a["variants"]:
        distance = int(np.count_nonzero(bits != code))
        score = float(structural_similarity(reference, tile, data_range=255))
        scored.append((score, -distance, mirror, turn))
    score, neg_distance, mirror, turn = max(scored)
    return dict(ssim=round(score, 4), phash_distance=-neg_distance, mirror_x=mirror, ccw_degrees=turn * 90)


def _extent(points, transform):
    pts = cv2.transform(points[None, :, :], transform[:2])[0]
    return np.rint(np.r_[pts.min(axis=0), pts.max(axis=0)]).astype(int).tolist()


def _local(a, b, mirror):
    src, desc = a["features"][int(mirror)]
    dst, target = b["features"][0]
    if min(len(src), len(dst)) < 6:
        return None
    nearest = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc, target, k=2)
    # Reject ambiguous descriptors and duplicate target assignments.
    unique = {}
    for first, second in nearest:
        if first.distance < 0.72 * second.distance:
            old = unique.get(first.trainIdx)
            if old is None or first.distance < old.distance:
                unique[first.trainIdx] = first
    if len(unique) < 6:
        return None
    x = src[[m.queryIdx for m in unique.values()]].copy()
    y = dst[list(unique)]
    matrix, inliers = cv2.estimateAffinePartial2D(x, y, method=cv2.RANSAC, ransacReprojThreshold=2.5)
    if matrix is None or not np.isfinite(matrix).all():
        return None
    good = inliers.ravel().astype(bool)
    n = int(good.sum())
    if n < 6 or n < 0.45 * len(x) or not 0.08 < np.linalg.norm(matrix[:, 0]) < 12:
        return None
    x, y = x[good], y[good]
    if min(cv2.contourArea(cv2.convexHull(points)) for points in (x, y)) < 40:
        return None
    transform = np.vstack((matrix, [0, 0, 1]))
    if mirror:
        right = a["gray"].shape[1] - 1
        transform = transform @ np.array([[-1, 0, right], [0, 1, 0], [0, 0, 1]])
        x[:, 0] = right - x[:, 0]
    affine = b["to_image"] @ transform @ np.linalg.inv(a["to_image"])
    return dict(
        inliers=n,
        match_count=len(unique),
        mirror_x=mirror,
        matrix_xy=affine[:2].round(7).tolist(),
        matched_xyxy=[_extent(x, a["to_image"]), _extent(y, b["to_image"])],
    )


def compare(image, panels):
    sift = cv2.SIFT_create(nfeatures=350, contrastThreshold=0.025)
    samples = {p["id"]: _prepare(image, p["box"], sift) for p in panels}
    results = []
    for p, q in combinations(panels, 2):
        a, b = samples[p["id"]], samples[q["id"]]
        pair = [p["id"], q["id"]]
        if a is None or b is None or iou(p["box"], q["box"]) > 0:
            results.append(dict(pair=pair, status="overlap_or_insufficient_texture"))
            continue
        local = [m for flip in (False, True) if (m := _local(a, b, flip)) is not None]
        results.append(
            dict(
                pair=pair,
                status="measured",
                whole=_whole(a, b),
                local=max(local, key=lambda r: r["inliers"], default=None),
            )
        )

    def priority(result):
        score = result.get("whole", {}).get("ssim", -1)
        return (score >= 0.93, bool(result.get("local")), score)

    return sorted(results, key=priority, reverse=True)
