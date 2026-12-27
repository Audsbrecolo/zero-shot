"""V7.3 and V7.4. Inputs contain pixels and same-role boxes only."""

from functools import lru_cache
from statistics import median
import numpy as np
import cv2
from skimage.metrics import structural_similarity
from skimage.morphology import skeletonize
from consistency.glyph import loss, ink, canvas
from pathlib import Path

SHIFTS = [(x, y) for x in (0.0, -0.5, 0.5) for y in (0.0, -0.5, 0.5)]
BLURS = [0.0, 0.55, 0.95]
FEATURES = ["pixel", "ssim_loss", "holes", "components", "outline", "skeleton", "stroke", "antialias"]
HERE = Path(__file__).resolve().parent


def topology(m):
    n = cv2.connectedComponents(m, connectivity=8)[0] - 1
    # One exterior background, complementary connectivity to foreground.
    holes = cv2.connectedComponents(1 - np.pad(m, 1), connectivity=4)[0] - 2
    return [n, holes]


def describe(block):
    m = (block >= 0.5).astype("uint8")
    if not m.any():
        raise ValueError("empty glyph")
    rim = m - cv2.erode(m, np.ones((3, 3), np.uint8))
    sk = skeletonize(m > 0)
    radius = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    soft = (block > 0.05) & (block < 0.95)
    return dict(
        outline=rim.astype(bool),
        skeleton=sk,
        stroke=float(2 * np.median(radius[sk])),
        antialias=float(soft.sum() / max(1, (block > 0.05).sum())),
        topology=np.asarray([topology((block >= q).astype("uint8")) for q in (0.35, 0.50, 0.65)]),
    )


def chamfer(a, b):
    if not a.any() or not b.any():
        return float(a.any() != b.any())
    d = lambda x, y: float(cv2.distanceTransform((~y).astype("uint8"), cv2.DIST_L2, 5)[x].mean())
    px = (d(a, b) + d(b, a)) / 2
    return px / (1 + px)


def features(a, b):
    x, y = describe(a), describe(b)
    change = np.abs(x["topology"] - y["topology"])
    return dict(
        pixel=float(loss(a, b)),
        ssim_loss=float(np.clip(1 - structural_similarity(a, b, data_range=1.0, win_size=7), 0, 1)),
        holes=float(np.mean(change[:, 1] > 0)),
        components=float(np.mean(change[:, 0] > 0)),
        outline=chamfer(x["outline"], y["outline"]),
        skeleton=chamfer(x["skeleton"], y["skeleton"]),
        stroke=abs(x["stroke"] - y["stroke"]) / max(x["stroke"], y["stroke"], 1.0),
        antialias=abs(x["antialias"] - y["antialias"]),
    )


@lru_cache(maxsize=1)
def masters():
    with np.load(HERE / "templates.npz", allow_pickle=False) as d:
        return {name: d[name].astype(np.float32) / 255 for name in d.files}


@lru_cache(maxsize=12)
def bank(ch, rh, rw, h, w):
    models = []
    params = []
    for key, shape in sorted(masters().items()):
        if not key.startswith(ch + "-"):
            continue
        patch = canvas(cv2.resize(shape, (rw, rh), interpolation=cv2.INTER_AREA), h, w)
        for blur in BLURS:
            smooth = cv2.GaussianBlur(patch, (7, 7), blur) if blur else patch
            phases = [
                cv2.warpAffine(smooth, np.float32([[1, 0, x], [0, 1, y]]), (w + 6, h + 6))
                for x, y in SHIFTS
            ]
            models.append(phases)
            params.append([key[2:], blur])
    if not models:
        raise ValueError("missing reference shape " + ch)
    return np.asarray(models, np.float32), params


def fit(ch, items, patches, i):
    refs = [j for j in range(len(items)) if j != i]
    rh, rw = [int(median(items[j][k] for j in refs) + 0.5) for k in ("h", "w")]
    h, w = [n - 6 for n in patches.shape[1:]]
    models, params = bank(ch, rh, rw, h, w)
    train = np.array([loss(models, patches[j]).min(1) for j in refs])
    profile = np.median(train, axis=0)
    m = int(profile.argmin())
    vals = loss(models[m], patches[i])
    phase = int(vals.argmin())
    error = float(vals[phase])
    return dict(
        font=params[m][0],
        blur=params[m][1],
        size=[rw, rh],
        shift=SHIFTS[phase],
        error=error,
        ref_fit=float(profile[m]),
        excess=error - float(profile[m]),
        ref_errors=[float(v) for v in train[:, m]],
    )


def examine(gray, items):
    h, w = [max(item[k] for item in items) for k in ("h", "w")]
    blocks = np.stack([canvas(ink(gray, c), h, w) for c in items])
    results = []
    for i, obj in enumerate(items):
        ref = np.median(np.delete(blocks, i, axis=0), axis=0)
        results.append(
            dict(
                target=obj["id"],
                references=[c["id"] for j, c in enumerate(items) if j != i],
                box=obj["box"],
                metrics=features(blocks[i], ref),
                cf=fit(obj["ch"], items, blocks, i),
            )
        )
    return results
