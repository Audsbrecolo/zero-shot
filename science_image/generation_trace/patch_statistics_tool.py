"""Bounded sampling in original pixels. No resizing or filling in excluded regions."""

import numpy as np

SIZES = (32, 64, 128, 256)


def boxes(width, height):
    for size in SIZES:
        if size > min(width, height):
            continue

        def starts(length, size=size):
            return np.linspace(0, length - size, min(8, (length + size - 1) // size), dtype=int).tolist()

        for y in starts(height):
            for x in starts(width):
                yield [x, y, x + size, y + size]


def measure(gray):
    counts = np.bincount(gray.ravel(), minlength=256)
    p = counts[counts > 0] / gray.size
    f = gray.astype(np.float32)
    dx, dy = np.diff(f, axis=1), np.diff(f, axis=0)
    # A long, straight transition may be a graph axis, grid or frame.
    # The transition must also have a consistent sign, unlike high-amplitude noise.
    line = max((d > 24).mean(axis=axis).max() for axis, d in ((0, dx), (0, -dx), (1, dy), (1, -dy)))
    return {
        "mean": round(float(f.mean()), 3),
        "variance": round(float(f.var()), 3),
        "entropy_bits": round(float(-(p * np.log2(p)).sum()), 4),
        "dominant_fraction": round(float(p.max()), 4),
        "mean_gradient": round(float((np.abs(dx).mean() + np.abs(dy).mean()) / 2), 4),
        "line_fraction": round(float(line), 4),
    }
