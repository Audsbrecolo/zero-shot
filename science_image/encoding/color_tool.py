"""Measure colour matches; differences alone do not imply an inconsistent legend."""
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab


def distance(first, second):
    a, b = rgb2lab(np.asarray([first, second], dtype=np.uint8)[None, :, :])[0]
    return round(float(deltaE_ciede2000(a, b)), 3)


def compare(image, marks, tokens, colorbar=None):
    palette = {tuple(m["rgb"]) for m in marks}
    legends = []
    for t in tokens:
        if "value" in t or t["confidence"] < .6 or not palette:
            continue
        x, y, _, end = t["box"]
        # Candidate swatch immediately to the left of a label.
        start = max(0, x-3*(end-y))
        if x-start < 3 or end <= y:
            continue
        rgb = np.asarray(image.crop((start, y, x, end))).reshape(-1, 3)
        colored = rgb[np.ptp(rgb, axis=1) > 40]
        if len(colored) < max(5, .04*len(rgb)):
            continue
        sample = np.median(colored, axis=0).astype(int).tolist()
        delta, nearest = min((distance(sample, c), c) for c in sorted(palette))
        legends.append(dict(label=t["text"], box=[start, y, x, end], rgb=sample, delta_e=delta,
                            nearest_ids=[m["id"] for m in marks if tuple(m["rgb"]) == nearest][:12]))
        if len(legends) >= 24:
            break
    result = {"legend_candidates": legends}
    if colorbar and marks:
        bar = np.asarray(image.crop(tuple(colorbar)))
        horizontal = bar.shape[1] > bar.shape[0]
        ramp = np.median(bar, axis=0 if horizontal else 1).astype(np.uint8)
        positions = np.linspace(0, len(ramp)-1, min(128, len(ramp)), dtype=int)
        colors = rgb2lab(ramp[positions][None, :, :])[0]
        data = rgb2lab(np.array([[m["rgb"] for m in marks]], dtype=np.uint8))[0]
        dist = deltaE_ciede2000(data[:, None, :], colors[None, :, :])
        result["colorbar_direction"] = "left_to_right" if horizontal else "top_to_bottom"
        result["mapping"] = [dict(id=m["id"], offset_px=int(positions[j]), delta_e=round(float(d[j]), 3))
                             for m, d in zip(marks, dist) for j in [np.argmin(d)]]
    return result
