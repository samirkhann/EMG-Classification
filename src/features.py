"""Feature extraction from time-frequency wavelet coefficients.

For each window we build a vector of statistical descriptors summarizing
the wavelet coefficient magnitude matrix:

  - global stats:      mean, std, skewness, kurtosis, min, max, energy, RMS
  - band-wise stats:   same stats within `n_bands` frequency bands
  - entropy features:  Shannon entropy of the power spectrum

The output vector has fixed length `d = 8 + 8 * n_bands + 1` regardless of
input signal length, making downstream classifiers straightforward.
"""

from __future__ import annotations
from typing import List
import numpy as np


def _stats_of(x: np.ndarray) -> List[float]:
    """Eight basic descriptors of a 1-D array."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return [0.0] * 8
    mean = float(np.mean(x))
    std = float(np.std(x))
    if std < 1e-12:
        skew = 0.0
        kurt = 0.0
    else:
        skew = float(np.mean((x - mean) ** 3) / std ** 3)
        kurt = float(np.mean((x - mean) ** 4) / std ** 4 - 3.0)
    return [
        mean, std, skew, kurt,
        float(x.min()), float(x.max()),
        float(np.sum(x ** 2)),                    # energy
        float(np.sqrt(np.mean(x ** 2))),          # RMS
    ]


def _spectrum_entropy(power: np.ndarray) -> float:
    p = np.asarray(power, dtype=np.float64).ravel()
    total = p.sum()
    if total <= 0:
        return 0.0
    p = p / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def features_from_tf(coefs: np.ndarray, n_bands: int = 4) -> np.ndarray:
    """Extract fixed-length feature vector from a time-frequency matrix.

    `coefs` shape: (n_freqs, n_samples). Real or complex.
    """
    mag = np.abs(np.asarray(coefs))
    global_stats = _stats_of(mag)
    n_freqs = mag.shape[0]
    band_edges = np.linspace(0, n_freqs, n_bands + 1, dtype=int)
    band_stats: List[float] = []
    for lo, hi in zip(band_edges[:-1], band_edges[1:]):
        band = mag[lo:hi]
        band_stats.extend(_stats_of(band))
    power = np.sum(mag ** 2, axis=1)
    entropy = _spectrum_entropy(power)
    return np.asarray(global_stats + band_stats + [entropy], dtype=np.float32)


def feature_vector_length(n_bands: int = 4) -> int:
    return 8 + 8 * n_bands + 1
