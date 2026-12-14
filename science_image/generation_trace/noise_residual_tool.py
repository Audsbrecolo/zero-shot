"""Native-resolution high-pass residual with symmetric boundary treatment."""

import numpy as np


def extract(gray):
    # Separable 3 x 3 binomial smoothing. Work in float to preserve the sign.
    pixels = np.asarray(gray, dtype=np.float32)
    p = np.pad(pixels, 1, mode="reflect")
    smooth_x = (p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4
    smooth = (smooth_x[:-2] + 2 * smooth_x[1:-1] + smooth_x[2:]) / 4
    residual = pixels - smooth
    residual -= residual.mean()
    std = float(residual.std())
    mad = float(np.median(np.abs(residual - np.median(residual))))
    return residual, {"std": round(std, 4), "mad": round(mad, 4)}
