#!/usr/bin/env python3
"""CLI for EMG classification.

Examples:
  # Synthetic run (no download):
  python scripts/train.py --synthetic --out_dir outputs

  # From a directory of CSVs (each CSV = one signal; label from filename prefix):
  python scripts/train.py --csv_dir data/csv --out_dir outputs
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from src.pipeline import EMGPipeline, write_summary  # noqa: E402
from src.synthetic import generate_synthetic_emg  # noqa: E402
from src.signal_io import load_signal_csv  # noqa: E402


def _load_csv_dir(csv_dir: Path):
    """Load every .csv in csv_dir. Label is 0 if filename starts with 'healthy_', else 1."""
    signals, labels = [], []
    for p in sorted(csv_dir.glob("*.csv")):
        signals.append(load_signal_csv(p))
        labels.append(0 if p.stem.lower().startswith("healthy_") else 1)
    if not signals:
        raise SystemExit(f"No .csv files found in {csv_dir}.")
    max_len = max(s.shape[0] for s in signals)
    padded = np.zeros((len(signals), max_len), dtype=np.float32)
    for i, s in enumerate(signals):
        padded[i, :s.shape[0]] = s
    return padded, np.asarray(labels, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description="Train EMG classifiers with SSWT features.")
    ap.add_argument("--synthetic", action="store_true", help="Use synthetic EMG data.")
    ap.add_argument("--csv_dir", default=None,
                    help="Directory of CSV signals (filename prefix 'healthy_' vs. rest).")
    ap.add_argument("--fs", type=int, default=4000, help="Sampling frequency (Hz).")
    ap.add_argument("--n_bands", type=int, default=4)
    ap.add_argument("--cv_folds", type=int, default=10)
    ap.add_argument("--classifiers", nargs="+", default=["rf", "svm", "knn", "dt"],
                    choices=["rf", "svm", "knn", "dt"])
    ap.add_argument("--transform", choices=["sswt", "cwt"], default="sswt",
                    help="Prefer SSWT (via ssqueezepy) or plain CWT (via pywt).")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    if args.synthetic:
        signals, labels = generate_synthetic_emg(n_per_class=60, seed=args.seed)
    elif args.csv_dir:
        signals, labels = _load_csv_dir(Path(args.csv_dir))
    else:
        ap.error("Pass either --synthetic or --csv_dir <path>.")

    pipe = EMGPipeline(
        signals=signals, labels=labels, fs=args.fs, n_bands=args.n_bands,
        cv_folds=args.cv_folds, classifiers=tuple(args.classifiers),
        random_state=args.seed, prefer_transform=args.transform,
    )
    summary = pipe.run(verbose=args.verbose)
    write_summary(args.out_dir, summary)

    print("\n=== Test-set results ===")
    for name, r in summary["classifiers"].items():
        cv_str = ""
        if r["cv"]:
            cv_str = f"  |  {args.cv_folds}-fold CV acc={r['cv']['acc_mean']:.4f}±{r['cv']['acc_std']:.4f}"
        print(f"  {name:4s}  acc={r['test']['accuracy']:.4f}  F1={r['test']['f1']:.4f}{cv_str}")
    print(f"\nWritten: {args.out_dir}/summary.json")


if __name__ == "__main__":
    main()
