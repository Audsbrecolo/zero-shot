"""Windowed power spectra of native, square residual patches."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=4)
def _basis(side):
    hann = np.hanning(side)
    freq = np.fft.fftfreq(side)
    radius = np.hypot(freq[:, None], freq[None, :])
    ring = np.rint(side * radius).astype(int)
    return np.outer(hann, hann), radius, ring, np.bincount(ring.ravel())


def measure(residual):
    side = residual.shape[0]
    hann, radius, ring, counts = _basis(side)
    power = np.abs(np.fft.fft2(residual * hann)) ** 2
    total = power.sum()
    if total < 1e-9:
        return None
    radial = np.bincount(ring.ravel(), weights=power.ravel()) / counts.clip(min=1)
    # Compare only to similar frequencies. A global floor suppresses almost empty rings.
    ratio = power / np.maximum(radial[ring], total / power.size)
    # Keep a local power maximum, not the skirt of a peak in a quieter adjacent ring.
    nearby = np.maximum(power, np.maximum(np.roll(power, 1, 0), np.roll(power, -1, 0)))
    nearby = np.maximum(nearby, np.maximum(np.roll(nearby, 1, 1), np.roll(nearby, -1, 1)))
    ratio[(radius < 1 / 16) | (power < nearby)] = 0
    y, x = np.unravel_index(np.argmax(ratio), power.shape)
    freq = np.fft.fftfreq(side)
    return {
        "peak_xy": [float(freq[x]), float(freq[y])],
        "peak_ratio": round(float(ratio[y, x]), 3),
        "high_energy_fraction": round(float(power[radius >= 0.25].sum() / total), 5),
        "radial_power": [round(float(v / total), 8) for v in radial],
    }
