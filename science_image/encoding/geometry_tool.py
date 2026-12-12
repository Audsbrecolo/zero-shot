"""Measure visible marks. Locations are in the original image, boxes are half open."""
import cv2
import numpy as np


def _layers(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, sat, val = cv2.split(hsv)
    colored = (sat >= 48) & (val >= 45)
    # Group near hues; restrict fragmented scans of photos to the main colours.
    bins = ((hue.astype(np.int16) + 5) % 180) // 10
    counts = np.bincount(bins[colored], minlength=18)
    for idx in np.argsort(-counts)[:10]:
        if counts[idx] >= 8:
            yield colored & (bins == idx), True
    yield (sat < 48) & (val < 210), False


def extract(image, plot, chart, tokens):
    left, top, right, bottom = plot
    rgb = np.asarray(image.crop(tuple(plot)))
    h, w = rgb.shape[:2]
    marks = []
    for layer, colored in _layers(rgb):
        mask = layer.astype(np.uint8)
        for token in (() if colored else tokens):
            x0, y0, x1, y1 = token["box"]
            if chart != "heatmap" and token["confidence"] >= .6:
                mask[max(0, y0-top):max(0, y1-top), max(0, x0-left):max(0, x1-left)] = 0
        if chart in ("bar", "scatter", "line"):
            # Exclude the spine at the boundary, not numeric values at the top.
            mask[:, :2] = mask[:, -2:] = 0
            mask[-2:, :] = 0
        if chart == "bar":
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:300]:
            x, y, dx, dy = cv2.boundingRect(contour)
            if min(dx, dy) < 3 or dx*dy < 14:
                continue
            area = cv2.contourArea(contour)
            fill = area / ((dx-1)*(dy-1))
            box = [left+x, top+y, left+x+dx, top+y+dy]
            cx, cy = box[0]+(dx-1)/2, box[1]+(dy-1)/2
            if chart == "bar" and fill >= .78 and dx < .85*w:
                mark = dict(kind="bar", xy=[cx, box[1]], height=dy, width=dx)
            elif chart == "heatmap" and fill >= .75:
                mark = dict(kind="cell", xy=[cx, cy])
            elif chart == "line" and dx >= .1*w:
                # Isolate the component before sampling other curves of the same colour.
                line = np.zeros((dy, dx), np.uint8)
                cv2.drawContours(line, [contour], -1, 1, -1, offset=(-x, -y))
                line &= mask[y:y+dy, x:x+dx]
                samples = []
                for i in np.linspace(x, x+dx-1, min(dx, 60), dtype=int):
                    js = np.flatnonzero(line[:, i-x])
                    if len(js) and np.ptp(js) < max(10, .075*h):
                        samples.append([int(left+i), float(top+y+np.median(js))])
                if not samples:
                    continue
                mark = dict(kind="curve", samples=samples)
            elif chart == "pie" and area > .003*w*h:
                mark = dict(kind="sector", area_px=float(area), xy=[cx, cy])
            elif chart in ("scatter", "line") and .3 <= dx/dy <= 3 and max(dx, dy) < .2*max(w, h):
                mark = dict(kind="point", xy=[cx, cy])
            else:
                continue
            patch = rgb[y:y+dy, x:x+dx]
            pixels = patch[mask[y:y+dy, x:x+dx].astype(bool)]
            if len(pixels):
                marks.append(dict(mark, box=box, rgb=np.median(pixels, axis=0).astype(int).tolist()))
    marks.sort(key=lambda m: (m["box"][0], m["box"][1]))
    for idx, item in enumerate(marks):
        item["id"] = f"M{idx+1}"
    return marks[:300]
