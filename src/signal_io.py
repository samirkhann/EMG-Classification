"""Load EMG signals from CSV, .npy, or PhysioNet WFDB records.

The two datasets targeted by the paper:

- **PhysioNet EMG DB** — https://physionet.org/content/emgdb/1.0.0/
  Three subjects (healthy, neuropathy, myopathy); 50 Hz downsampled to 4 kHz.
  Records are WFDB-format (.hea + .dat pairs). If the `wfdb` Python
  package is installed, they load directly; otherwise export the signals
  to a CSV / .npy and load through the other functions.

- **Kaggle EMG dataset** — 500 subjects, symptomatic vs. asymptomatic.
  Shipped as CSVs.
"""

from __future__ import annotations
from pathlib import Path
from typing import Tuple, Optional
import numpy as np


def load_signal_csv(path: str | Path, column: Optional[str] = None) -> np.ndarray:
    """Load a single-channel EMG signal from CSV. Returns 1-D float32 array."""
    import pandas as pd
    df = pd.read_csv(path)
    if column is None:
        # Assume first numeric column is the signal.
        column = next(c for c in df.columns if np.issubdtype(df[c].dtype, np.number))
    return df[column].to_numpy(dtype=np.float32)


def load_signal_npy(path: str | Path) -> np.ndarray:
    return np.load(str(path)).astype(np.float32).ravel()


def load_physionet_record(record_path: str | Path) -> Tuple[np.ndarray, int]:
    """Load a WFDB record (path without extension). Returns (signal, fs)."""
    try:
        import wfdb
    except ImportError as e:
        raise ImportError(
            "wfdb is not installed. Either `pip install wfdb`, or export the "
            "PhysioNet records to CSV/NPY and use load_signal_csv/npy."
        ) from e
    record = wfdb.rdrecord(str(record_path))
    sig = record.p_signal.astype(np.float32)
    if sig.ndim == 2 and sig.shape[1] == 1:
        sig = sig[:, 0]
    return sig, int(record.fs)


def window_signal(signal: np.ndarray, window_size: int, hop: Optional[int] = None) -> np.ndarray:
    """Split a 1-D signal into overlapping windows.

    Returns array of shape (n_windows, window_size). `hop` defaults to
    `window_size` (non-overlapping).
    """
    signal = np.asarray(signal, dtype=np.float32).ravel()
    hop = int(hop or window_size)
    n = signal.shape[0]
    starts = np.arange(0, max(1, n - window_size + 1), hop)
    if len(starts) == 0:
        return np.zeros((0, window_size), dtype=np.float32)
    windows = np.stack([signal[s:s + window_size] for s in starts])
    return windows
