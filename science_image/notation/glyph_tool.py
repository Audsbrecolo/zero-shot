"""Compare contours of repeated characters when both OCR passes support alignment."""

from collections import defaultdict

import cv2
from skimage.metrics import structural_similarity


def compare(regions, masks, *, limit=32):
    references = defaultdict(list)
    checks, alignment = [], []
    for region in regions:
        key = region["id"]
        runs = region["segments"]
        text = "".join(region["text"].split())
        if region["status"] != "agree" or len(text) != len(runs):
            alignment.append(
                dict(
                    region=key,
                    runs=len(runs),
                    characters=len(text),
                    reason="uncertain_reading" if region["status"] != "agree" else "possible_join_or_split",
                )
            )
            continue
        for ch, run, mask in zip(text, runs, masks[key], strict=True):
            x, y, u, v = run["box"]
            if not ch.isalnum() or v - y < 9 or u - x < 3:
                continue
            sample = dict(region=key, **run)
            normalized = cv2.resize(mask, (32, 40), interpolation=cv2.INTER_AREA)
            for ref, template in references[ch]:
                a, b, c, d = ref["box"]
                if not (0.8 <= (v - y) / (d - b) <= 1.25 and 0.7 <= (u - x) / (c - a) <= 1.43):
                    continue
                if max(x, a) < min(u, c) and max(y, b) < min(v, d):
                    continue
                score = structural_similarity(template, normalized, data_range=255)
                checks.append(
                    dict(
                        char=ch,
                        first=ref,
                        second=sample,
                        ssim=round(float(score), 4),
                        contour_changed=(run["holes"], run["parts"]) != (ref["holes"], ref["parts"]),
                    )
                )
                break
            if len(references[ch]) < 6:
                references[ch].append((sample, normalized))
    checks.sort(key=lambda r: r["ssim"])
    return dict(comparisons=checks[:limit], unaligned=alignment)
