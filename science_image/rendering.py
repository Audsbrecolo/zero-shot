"""Within-image rendering checks. No OCR, reference image, labels or fitted cutoffs."""

import cv2
import numpy as np


def _jpeg(rgb, quality):
    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), quality],
    )
    if not ok:
        raise RuntimeError("JPEG control failed")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)


def _variants(rgb):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    yield "native", g
    yield "white248", np.where(np.min(rgb, axis=2) >= 248, 255, g).astype("uint8")
    yield (
        "resize75",
        cv2.resize(g, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA),
    )
    yield "jpeg90", _jpeg(rgb, 90)
    small = cv2.resize(rgb, None, fx=0.73, fy=0.73, interpolation=cv2.INTER_AREA)
    yield "resize73_jpeg80", _jpeg(small, 80)


def pixel_difference(gray, first, second):
    """Compare unmasked, equal-size native crops. Never resize for this statistic."""

    def crop(box):
        x, y, u, v = box
        return gray[y:v, x:u]

    a, b = crop(first), crop(second)
    if a.shape != b.shape:
        return None
    diff = np.abs(a.astype(np.int16) - b)
    return {
        "equal": int(np.count_nonzero(diff == 0)),
        "pixels": int(diff.size),
        "mean_abs": float(diff.mean()),
        "max_abs": int(diff.max()),
    }


def _fixed_pool(scores):
    """Sensitivity to the number of opportunities for a close match."""
    rng = np.random.default_rng(20261222)
    trials = []
    if len(scores) >= 40:
        for _ in range(32):
            ix = rng.choice(len(scores), 40, replace=False)
            errors = np.maximum(0.0, 1.0 - np.max(scores[np.ix_(ix, ix)], axis=1))
            valid = errors[errors < 1]
            trials.append(float(np.quantile(valid, 0.1)) if len(valid) >= 10 else None)
    good = [q for q in trials if q is not None]
    q = float(np.median(good)) if len(good) >= 16 else None
    return {
        "seed": 20261222,
        "trial_q10": trials,
        "valid_trials": len(good),
        "q10": q,
        "repeat_score_x1000": 1000 * q if q is not None else None,
    }


def _repeat(g, records, *, threshold=160):
    """One nearest neighbour per eligible component. Reciprocal matches stay in Q10."""
    _, mask, stats, _ = cv2.connectedComponentsWithStats(
        (g < threshold).astype(np.uint8), connectivity=8
    )
    ids = np.arange(1, len(stats))
    x, y, w, h, area = stats[1:].T
    ids = ids[
        (w >= 4)
        & (w <= 80)
        & (h >= 8)
        & (h <= 90)
        & (w >= h * 0.15)
        & (w <= 2.5 * h)
        & (area >= 14)
        & (area <= 0.88 * w * h)
        & (area >= 0.12 * w * h)
    ]
    eligible = len(ids)
    if len(ids) > 1600:
        ids = ids[np.linspace(0, len(ids) - 1, 1600).astype(int)]
    patches = []
    for i in ids:
        x, y, w, h, _ = stats[i].tolist()
        crop = mask[y : y + h, x : x + w] == i
        # Grayscale in and around the component. Reject strong neighbouring strokes.
        region = 255 - g[y : y + h, x : x + w]
        v = np.where(crop | (region < 256 - threshold), region, 0)
        patches.append(
            cv2.resize(v, (16, 16), interpolation=cv2.INTER_LINEAR).flatten()
        )
    out = {
        "eligible_components": eligible,
        "sampled_components": len(ids),
        "comparable_regions": 0,
        "q10": None,
        "repeat_score_x1000": None,
        "repeat_example": None,
    }
    if len(ids) < 2:
        if records is not None:
            out["fixed40"] = _fixed_pool([])
        return out
    a = np.asarray(patches, np.float32)
    a /= np.maximum(1e-6, np.linalg.norm(a, axis=1))[:, None]
    scores = a @ a.T
    for vv in [stats[ids, 2], stats[ids, 3]]:
        scores[
            np.maximum(vv[:, None], vv[None, :])
            > 1.12 * np.minimum(vv[:, None], vv[None, :])
        ] = -1.0
    np.fill_diagonal(scores, -1.0)
    pairs = np.argmax(scores, axis=1)
    errors = np.maximum(0.0, 1.0 - np.max(scores, axis=1))
    k = np.flatnonzero(errors < 1)
    out["comparable_regions"] = len(k)
    if records is not None:
        out["fixed40"] = _fixed_pool(scores)

        def box(i):
            x, y, w, h, _ = stats[ids[i]].tolist()
            return [x, y, x + w, y + h]

        for i in k:
            j = pairs[i]
            first, second = box(i), box(j)
            records.append(
                {
                    "id": f"R{i + 1}",
                    "neighbor": f"R{j + 1}",
                    "first": first,
                    "second": second,
                    "raw_gray": pixel_difference(g, first, second),
                    "distance": float(errors[i]),
                    "mutual": bool(pairs[j] == i),
                }
            )
    if len(k) >= 10:
        q = float(np.quantile(errors[k], 0.1))
        index = int(np.argsort(errors[k])[(len(k) - 1) // 10])
        out.update(
            q10=q, repeat_score_x1000=1000 * q, repeat_example=f"R{k[index] + 1}"
        )
    return out


def _blocks(g, detail, n=24, t=30):
    # Take signed, adjacent grayscale differences crosswise. From each contiguous
    # run of n or more with one sign, take non-overlapping windows of length n.
    for orient, a in [("V", g), ("H", g.T)]:
        for j in range(0, a.shape[1] - 1, 512):
            d = np.diff(a[:, j : j + 513].astype(np.int16), axis=1)
            for sign in [1, -1]:
                hit = d * sign >= t
                head = np.diff(
                    hit.view(np.int8), axis=0, prepend=np.int8(0), append=np.int8(0)
                ).T
                x, y = np.where(head == 1)
                xe, ye = np.where(head == -1)
                assert np.array_equal(x, xe)
                count = (ye - y) // n
                if not count.any():
                    continue
                idx = np.repeat(np.arange(len(x)), count)
                u = x[idx]
                v = y[idx] + (np.arange(len(idx)) - (np.cumsum(count) - count)[idx]) * n
                series = d[v[:, None] + np.arange(n), u[:, None]] * sign
                st = series.std(axis=1)
                if not detail:
                    yield from st
                    continue
                for cx, cy, line, s in zip(u + j, v, series, st):
                    yield {
                        "orientation": orient,
                        "x": int(cx if orient == "V" else cy),
                        "y": int(cy if orient == "V" else cx),
                        "sign": sign,
                        "std": float(s),
                        "samples": line.tolist(),
                    }


def _edges(g, records):
    if records is None:
        values = np.fromiter(_blocks(g, False), dtype=float)
    else:
        for i, row in enumerate(_blocks(g, True), 1):
            x, y = row.pop("x"), row.pop("y")
            dx, dy = (2, 24) if row["orientation"] == "V" else (24, 2)
            records.append(dict(id=f"L{i}", box=[x, y, x + dx, y + dy], **row))
        values = np.array([r["std"] for r in records])
    median = float(np.median(values)) if len(values) else None
    example = None
    if records:
        example = records[np.argsort(values, kind="stable")[(len(values) - 1) // 2]][
            "id"
        ]
    return {"edge_count": len(values), "edge_std": median, "edge_example": example}


def measure(image):
    """Input is the same white-composited RGB raster as the rest of the pipeline."""
    pairs, windows = [], []
    out = {
        "version": 1,
        "coordinates": "xyxy pixels, right/bottom excluded",
        "pairs": pairs,
        "windows": windows,
        "controls": {},
    }
    for mode, g in _variants(np.asarray(image.convert("RGB"))):
        native = mode == "native"
        row = dict(
            size=list(g.shape[::-1]),
            **_repeat(g, pairs if native else None),
            **_edges(g, windows if native else None),
        )
        row["repeat_status"] = "ok" if row["q10"] is not None else "fewer_than_10"
        row["edge_status"] = "ok" if row["edge_count"] else "no_qualifying_window"
        if native:
            out.update(row)
        else:
            # Sensitivity tests are correlated summaries, never independent evidence.
            del row["repeat_example"], row["edge_example"]
            out["controls"][mode] = row
    return out
