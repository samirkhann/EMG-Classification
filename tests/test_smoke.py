"""Smoke tests exercising every module with synthetic EMG signals."""

from __future__ import annotations
import numpy as np
import pytest

from src.synthetic import generate_synthetic_emg
from src.signal_io import window_signal
from src.transforms import cwt_fallback, time_frequency_transform
from src.features import features_from_tf, feature_vector_length
from src.models import make_classifier, all_classifier_names
from src.evaluation import evaluate_predictions, cross_validate
from src.pipeline import EMGPipeline, signals_to_features


@pytest.fixture(scope="module")
def synth():
    return generate_synthetic_emg(n_per_class=30, n_samples=1024, seed=0)


def test_synthetic_shapes(synth):
    X, y = synth
    assert X.dtype == np.float32
    assert X.shape == (60, 1024)
    assert set(np.unique(y).tolist()) == {0, 1}


def test_window_signal():
    sig = np.arange(1000, dtype=np.float32)
    wins = window_signal(sig, window_size=200, hop=100)
    assert wins.shape[1] == 200
    assert wins.shape[0] >= 8


def test_cwt_fallback_shapes(synth):
    X, _ = synth
    coefs, freqs = cwt_fallback(X[0], fs=1000, num_scales=32)
    assert coefs.shape[0] == 32
    assert coefs.shape[1] == 1024
    assert freqs.shape == (32,)


def test_time_frequency_prefer_cwt(synth):
    X, _ = synth
    coefs, _ = time_frequency_transform(X[0], fs=1000, prefer="cwt")
    assert coefs.ndim == 2


def test_features_from_tf_length(synth):
    X, _ = synth
    coefs, _ = cwt_fallback(X[0], fs=1000, num_scales=32)
    feats = features_from_tf(coefs, n_bands=4)
    assert feats.shape == (feature_vector_length(4),)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()


def test_classifier_factory():
    for name in all_classifier_names():
        clf = make_classifier(name)
        assert clf is not None
    with pytest.raises(ValueError):
        make_classifier("mlp")


def test_evaluate_predictions_confusion_matrix():
    y_true = np.array([0, 1, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    rep = evaluate_predictions(y_true, y_pred)
    assert 0.0 <= rep.accuracy <= 1.0
    assert 0.0 <= rep.f1 <= 1.0
    assert len(rep.confusion) == 2


def test_cross_validate_runs():
    rs = np.random.RandomState(0)
    X = rs.normal(size=(50, 4)).astype(np.float32)
    y = (X.sum(axis=1) > 0).astype(np.int64)
    cv = cross_validate(lambda: make_classifier("rf"), X, y, k=5)
    assert 0.0 <= cv["acc_mean"] <= 1.0
    assert cv["folds"] == 5


def test_signals_to_features_batch(synth):
    X, _ = synth
    feats = signals_to_features(X[:4], fs=1000, n_bands=4, prefer="cwt")
    assert feats.shape == (4, feature_vector_length(4))


def test_pipeline_end_to_end_reasonable_acc(synth, tmp_path):
    X, y = synth
    pipe = EMGPipeline(
        signals=X, labels=y, fs=1000, n_bands=4,
        test_size=0.25, cv_folds=0, classifiers=("rf", "svm"),
        random_state=0, prefer_transform="cwt",
    )
    summary = pipe.run(verbose=False)
    assert summary["n_signals"] == 60
    for name, r in summary["classifiers"].items():
        acc = r["test"]["accuracy"]
        # Two clearly-separable synthetic classes; RF/SVM should clear 70%.
        assert acc > 0.70, f"{name} accuracy {acc:.3f} unexpectedly low"
