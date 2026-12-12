"""Refine a predicted plot box and independently calibrate its four sides."""
import math

import cv2
import numpy as np


def refine(image, box):
    left, top, right, bottom = box
    w, h = right-left, bottom-top
    # Limited neighbourhood: an unrelated panel must not replace the requested axes.
    ox, oy = max(0, left-w//15), max(0, top-h//15)
    crop = image.crop((ox, oy, min(image.width, right+w//15), min(image.height, bottom+h//15)))
    edges = cv2.Canny(np.asarray(crop.convert("L")), 50, 150)
    n = max(8, min(w, h)//4)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, n, minLineLength=n, maxLineGap=5)
    xs, ys = [], []
    if lines is not None:
        for x, y, u, v in lines.reshape(-1, 4):
            x, y, u, v = map(int, (x, y, u, v))
            if abs(x-u) <= 2 and abs(y-v) >= .65*h:
                xs.append(int(x+u)//2+ox)
            if abs(y-v) <= 2 and abs(x-u) >= .65*w:
                ys.append(int(y+v)//2+oy)

    def nearest(a, candidates, extent):
        return min((x for x in candidates if abs(x-a) <= .045*extent),
                   key=lambda x: abs(x-a), default=a)

    return [nearest(left, xs, w), nearest(top, ys, h),
            nearest(right, xs, w), nearest(bottom, ys, h)]


def calibrate(ticks, scale="unknown"):
    """Fit positions as a function of value. Require a third tick for a residual check."""
    ticks = sorted(ticks, key=lambda t: t["pixel"])
    out = {"ticks": ticks, "status": "insufficient"}
    if scale in ("category", "broken", "none"):
        return dict(out, status=scale)
    if len(ticks) < 3:
        return out
    p = np.array([t["pixel"] for t in ticks], dtype=float)
    v = np.array([t["value"] for t in ticks], dtype=float)
    if (len({t["unit"] for t in ticks}) > 1 or np.min(np.diff(p)) < 4 or
            not (np.all(np.diff(v) > 0) or np.all(np.diff(v) < 0))):
        return dict(out, status="ambiguous")
    fits = []
    for kind in ("linear", "log"):
        if kind == "log" and np.min(v) <= 0:
            continue
        z = v if kind == "linear" else np.log10(v)
        if np.ptp(z) <= 1e-12 * max(1, float(np.max(abs(z)))):
            continue
        slope, intercept = np.polyfit(z, p, 1)
        error = float(max(abs(p - (slope*z + intercept))))
        if error <= max(2.0, .035*float(np.median(np.diff(p)))):
            fits.append(dict(out, status="ok", scale=kind, slope=float(slope),
                             intercept=float(intercept), error_px=error, unit=ticks[0]["unit"]))
    if scale in ("linear", "log"):
        fits = [f for f in fits if f["scale"] == scale]
    return fits[0] if len(fits) == 1 else dict(out, status="ambiguous" if fits else "inconsistent")


def value_at(axis, pixel):
    if axis.get("status") != "ok":
        return None
    ticks = axis["ticks"]
    if pixel < ticks[0]["pixel"]-4 or pixel > ticks[-1]["pixel"]+4:
        return None
    z = (pixel-axis["intercept"]) / axis["slope"]
    if not math.isfinite(z) or abs(z) > 100 and axis["scale"] == "log":
        return None
    return float(10**z if axis["scale"] == "log" else z)


def measure(image, box, tokens, x_scale, y_scale):
    left, top, right, bottom = plot = refine(image, box)
    w, h = right-left, bottom-top
    groups = {s: [] for s in ("left", "right", "top", "bottom")}
    for t in tokens:
        if "value" not in t or t["confidence"] < .60:
            continue
        x0, y0, x1, y1 = t["box"]
        x, y = (x0+x1)/2, (y0+y1)/2
        for side, gap, px, start, end, margin in (
                ("left", left-x1, y, top, bottom, w), ("right", x0-right, y, top, bottom, w),
                ("bottom", y0-bottom, x, left, right, h), ("top", top-y1, x, left, right, h)):
            if -2 <= gap <= max(15, .09*margin) and start-5 <= px <= end+5:
                groups[side].append(dict(t, pixel=px))
    axes = {s: calibrate(g, x_scale if s in ("bottom", "top") else y_scale)
            for s, g in groups.items()}
    dual_y = y_scale == "dual" or len(groups["left"]) >= 2 and len(groups["right"]) >= 2
    dual_x = x_scale == "dual" or len(groups["top"]) >= 2 and len(groups["bottom"]) >= 2
    return dict(plot=plot, axes=axes, dual_y=dual_y, dual_x=dual_x)
