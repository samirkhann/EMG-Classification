"""Wavelet transforms for EMG signals.

The paper's proposed method is **Synchrosqueezing Wavelet Transform (SSWT)**
via the `ssqueezepy` library. SSWT reassigns a continuous wavelet transform
to produce a sharper, denoised time-frequency representation.

If `ssqueezepy` is unavailable (e.g. on stripped-down CI images), we fall
back to a plain **Continuous Wavelet Transform (CWT)** via `pywt`, which
gives a lower-resolution but still useful T-F representation. Feature
extraction downstream works on either.
"""

from __future__ import annotations
from typing import Optional, Tuple
import numpy as np


def sswt(signal: np.ndarray, fs: int = 4000, wavelet: str = "gmw") -> Tuple[np.ndarray, np.ndarray]:
    """Synchrosqueezing Wavelet Transform via ssqueezepy.

    Returns (Tx, freqs) where Tx has shape (n_freqs, n_samples) and is complex.
    """
    from ssqueezepy import ssq_cwt
    signal = np.asarray(signal, dtype=np.float32).ravel()
    Tx, _, freqs, *_ = ssq_cwt(signal, wavelet=wavelet, fs=fs)
    return Tx, freqs


def cwt_fallback(signal: np.ndarray, fs: int = 4000, num_scales: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    """Plain continuous wavelet transform via pywt (Morlet). Used when
    ssqueezepy is unavailable.

    Returns (coefs, freqs) with `coefs` shape (num_scales, n_samples).
    """
    import pywt
    signal = np.asarray(signal, dtype=np.float32).ravel()
    scales = np.geomspace(1, 128, num_scales)
    coefs, freqs = pywt.cwt(signal, scales, "morl", sampling_period=1.0 / fs)
    return coefs, freqs


def time_frequency_transform(
    signal: np.ndarray, fs: int = 4000, prefer: str = "sswt",
) -> Tuple[np.ndarray, np.ndarray]:
    """Try the preferred transform, fall back on ImportError.

    `prefer` is 'sswt' (default) or 'cwt'.
    """
    if prefer == "sswt":
        try:
            return sswt(signal, fs=fs)
        except (ImportError, Exception) as e:
            # ssqueezepy has heavy deps; if anything at all goes wrong, fall back.
            if isinstance(e, ImportError) or "ssqueezepy" in str(type(e)):
                return cwt_fallback(signal, fs=fs)
            raise
    return cwt_fallback(signal, fs=fs)
