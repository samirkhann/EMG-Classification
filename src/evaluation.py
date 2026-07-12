"""Classification metrics + k-fold cross validation."""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold


@dataclass
class ClassificationReport:
    accuracy: float
    f1: float
    precision: float
    recall: float
    confusion: List[List[int]]

    def as_dict(self) -> Dict:
        return asdict(self)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> ClassificationReport:
    return ClassificationReport(
        accuracy=float(accuracy_score(y_true, y_pred)),
        f1=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        precision=float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        recall=float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        confusion=confusion_matrix(y_true, y_pred).tolist(),
    )


def cross_validate(model_factory, X: np.ndarray, y: np.ndarray, k: int = 10, random_state: int = 42) -> Dict:
    """K-fold stratified CV. `model_factory` is a zero-arg callable returning a fresh estimator."""
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    accs, f1s = [], []
    for train_idx, test_idx in skf.split(X, y):
        model = model_factory()
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        accs.append(float(accuracy_score(y[test_idx], pred)))
        f1s.append(float(f1_score(y[test_idx], pred, average="weighted", zero_division=0)))
    return {
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
        "folds": k,
    }
