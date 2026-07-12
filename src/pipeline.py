"""End-to-end EMG classification pipeline.

signals -> wavelet transform -> statistical features -> classifier -> metrics.
"""

from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import json
import numpy as np

from .transforms import time_frequency_transform
from .features import features_from_tf, feature_vector_length
from .models import make_classifier, all_classifier_names
from .evaluation import evaluate_predictions, cross_validate
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def signals_to_features(signals: np.ndarray, fs: int = 4000, n_bands: int = 4,
                        prefer: str = "sswt", verbose: bool = False) -> np.ndarray:
    """Apply the T-F transform + feature extraction to every signal."""
    signals = np.asarray(signals, dtype=np.float32)
    if signals.ndim == 1:
        signals = signals[None, :]
    feats: List[np.ndarray] = []
    d = feature_vector_length(n_bands=n_bands)
    for i, s in enumerate(signals):
        try:
            coefs, _ = time_frequency_transform(s, fs=fs, prefer=prefer)
            feats.append(features_from_tf(coefs, n_bands=n_bands))
        except Exception:
            feats.append(np.zeros(d, dtype=np.float32))
        if verbose and (i + 1) % 50 == 0:
            print(f"  processed {i + 1}/{len(signals)} signals")
    return np.stack(feats)


class EMGPipeline:
    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        fs: int = 4000,
        n_bands: int = 4,
        test_size: float = 0.2,
        cv_folds: int = 10,
        classifiers: Sequence[str] = ("rf", "svm", "knn", "dt"),
        random_state: int = 42,
        prefer_transform: str = "sswt",
    ):
        self.signals = np.asarray(signals, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.fs = int(fs)
        self.n_bands = int(n_bands)
        self.test_size = float(test_size)
        self.cv_folds = int(cv_folds)
        self.classifiers = tuple(classifiers)
        self.random_state = int(random_state)
        self.prefer_transform = prefer_transform

    def run(self, verbose: bool = False) -> Dict:
        X = signals_to_features(
            self.signals, fs=self.fs, n_bands=self.n_bands,
            prefer=self.prefer_transform, verbose=verbose,
        )
        y = self.labels

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=self.test_size, stratify=y, random_state=self.random_state,
        )

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        results: Dict[str, Dict] = {}
        for name in self.classifiers:
            model = make_classifier(name, random_state=self.random_state)
            model.fit(X_tr_s, y_tr)
            report = evaluate_predictions(y_te, model.predict(X_te_s))
            cv = None
            if self.cv_folds and len(y) >= self.cv_folds * 2:
                X_all = scaler.fit_transform(X)
                cv = cross_validate(
                    lambda n=name: make_classifier(n, random_state=self.random_state),
                    X_all, y, k=self.cv_folds, random_state=self.random_state,
                )
            results[name] = {
                "test": report.as_dict(),
                "cv": cv,
                "n_features": int(X.shape[1]),
            }
        return {
            "n_signals": int(len(y)),
            "n_features_per_signal": int(X.shape[1]),
            "classifiers": results,
        }


def write_summary(out_dir: str, summary: Dict) -> None:
    p = Path(out_dir); p.mkdir(parents=True, exist_ok=True)
    (p / "summary.json").write_text(json.dumps(summary, indent=2))
