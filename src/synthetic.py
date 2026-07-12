"""Synthetic EMG-like signals for tests and demos.

Simulates two classes (healthy / diseased) with different burst
statistics — enough for a classifier to learn something above chance
without needing the real PhysioNet or Kaggle downloads.

Do NOT report benchmark accuracy from synthetic runs as real.
"""

from __future__ import annotations
from typing import Tuple
import numpy as np


def _burst_signal(rs: np.ndarray, n_samples: int, burst_rate: float, burst_amp: float) -> np.ndarray:
    """Baseline noise + Poisson-timed Gaussian-shaped bursts."""
    baseline = rs.normal(scale=0.05, size=n_samples).astype(np.float32)
    n_bursts = int(max(1, rs.poisson(burst_rate * n_samples / 1000)))
    positions = rs.randint(50, n_samples - 50, size=n_bursts)
    widths = rs.randint(20, 60, size=n_bursts)
    signs = rs.choice([-1.0, 1.0], size=n_bursts)
    signal = baseline.copy()
    t = np.arange(n_samples)
    for pos, w, s in zip(positions, widths, signs):
        pulse = s * burst_amp * np.exp(-((t - pos) ** 2) / (2 * w ** 2))
        signal += pulse.astype(np.float32)
    return signal


def generate_synthetic_emg(
    n_per_class: int = 80,
    n_samples: int = 2000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (signals, labels).

    - signals shape: (2 * n_per_class, n_samples), float32
    - labels: 0 = healthy (sparse small bursts), 1 = diseased (dense large bursts)
    """
    rs = np.random.RandomState(seed)
    signals = []
    labels = []
    for _ in range(n_per_class):
        signals.append(_burst_signal(rs, n_samples, burst_rate=2.0, burst_amp=0.8))
        labels.append(0)
    for _ in range(n_per_class):
        signals.append(_burst_signal(rs, n_samples, burst_rate=6.0, burst_amp=1.5))
        labels.append(1)
    X = np.stack(signals).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    idx = rs.permutation(len(y))
    return X[idx], y[idx]
