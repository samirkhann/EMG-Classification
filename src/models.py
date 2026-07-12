"""Classifier factory: RF, SVM, KNN, DT — the four models compared in the paper.

Paper reported (Sec IV, binary healthy/unhealthy classification):

  RF   accuracy 98.40 %   F1 97.91 %       <-- best
  SVM  accuracy 90.76 %   F1 90.22 %
  KNN  accuracy 90.77 %   F1 90.00 %
  DT   accuracy 76.90 %   F1 72.60 %       <-- worst
"""

from __future__ import annotations
from typing import Dict
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


def make_classifier(name: str, random_state: int = 42):
    name = name.lower()
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=200, max_depth=None,
            min_samples_split=2, min_samples_leaf=1,
            random_state=random_state, n_jobs=-1,
        )
    if name == "svm":
        return SVC(C=1.0, kernel="rbf", gamma="scale", random_state=random_state)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
    if name == "dt":
        return DecisionTreeClassifier(max_depth=None, random_state=random_state)
    raise ValueError(f"Unknown classifier: {name!r}. Expected one of: rf, svm, knn, dt.")


def all_classifier_names() -> list:
    return ["rf", "svm", "knn", "dt"]
