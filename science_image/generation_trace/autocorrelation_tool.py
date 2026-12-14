"""Look for off-centre spatial repetition of the same residual used in the FFT."""

import numpy as np


def measure(residual):
    side = residual.shape[0]
    # Padding prevents opposite borders of the patch from being treated as neighbours.
    size = (side * 2, side * 2)
    spectrum = np.fft.rfft2(residual, s=size, axes=(0, 1))
    ac = np.fft.irfft2(np.abs(spectrum) ** 2, s=size, axes=(0, 1))
    if ac[0, 0] < 1e-9:
        return None
    # Search only one half plane, excluding the filter footprint and unstable long lags.
    limit = side // 3
    y, x = np.mgrid[0 : limit + 1, -limit : limit + 1]
    distance = np.hypot(x, y)
    valid = (distance >= 4) & (distance <= limit) & ((y > 0) | (x > 0))
    values = np.where(valid, ac[y, x] / ac[0, 0], -np.inf)
    idx = np.unravel_index(np.argmax(values), values.shape)
    return {"lag_xy": [int(x[idx]), int(y[idx])], "peak": round(float(values[idx]), 5)}
