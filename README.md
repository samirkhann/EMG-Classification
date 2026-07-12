# EMG-Classification — Automated Muscular Disease Identification from EMG Signals

Reimplementation of the **Synchrosqueezing Wavelet Transform (SSWT) +
classical ML** pipeline for classifying neuromuscular disorders from
surface EMG signals.

## What the pipeline does

For each EMG signal:

1. **Time-frequency transform** — Synchrosqueezing Wavelet Transform
   (SSWT, via `ssqueezepy`) reassigns a continuous wavelet transform to
   produce a sharper spectral representation. If `ssqueezepy` is
   unavailable, a plain CWT via `PyWavelets` is used as a fallback.
2. **Feature extraction** — statistical descriptors of the wavelet
   coefficient magnitudes: global mean/std/skew/kurtosis/energy/RMS,
   band-wise stats across `n_bands` frequency bands, and spectral
   entropy. Fixed length: `8 + 8·n_bands + 1`.
3. **Classification** — SVM, KNN, Random Forest, and Decision Tree
   compared on the same feature set.
4. **Evaluation** — accuracy, weighted F1, confusion matrix, and
   optional stratified k-fold cross-validation.

## Reported result from the original paper

Binary healthy/unhealthy classification on PhysioNet EMG DB:

| Classifier | Accuracy | F1 |
|---|---|---|
| **Random Forest** | **98.40 %** | **97.91 %** |
| SVM | 90.76 % | 90.22 % |
| KNN | 90.77 % | 90.00 % |
| Decision Tree | 76.90 % | 72.60 % |

(Numbers are from the original thesis. This repository reimplements the
pipeline; running it end-to-end on the PhysioNet data should reproduce
similar numbers.)

## Quick start

```bash
pip install -r requirements.txt

# Synthetic demo (no download required, ~15 seconds):
python scripts/train.py --synthetic --transform cwt --out_dir outputs

# Real data (see data/README.md for dataset links):
python scripts/train.py --csv_dir data/kaggle --transform sswt --out_dir outputs
```

## Project layout

```
EMG-Classification/
├── src/
│   ├── signal_io.py        # CSV / NPY / PhysioNet WFDB loaders + windowing
│   ├── transforms.py       # SSWT (ssqueezepy) with CWT fallback (PyWavelets)
│   ├── features.py         # statistical + band-wise descriptors + entropy
│   ├── models.py           # RF / SVM / KNN / DT factory
│   ├── evaluation.py       # accuracy/F1/confusion + k-fold CV
│   ├── synthetic.py        # two-class synthetic EMG signal generator
│   └── pipeline.py         # end-to-end orchestration
├── scripts/train.py        # CLI
├── tests/test_smoke.py     # every module exercised on synthetic data
├── data/                   # gitignored real datasets
└── outputs/                # gitignored per-run summaries
```

## Notes

- SSWT via `ssqueezepy` is the paper's proposed method but has heavy
  scientific dependencies. If installation fails, the pipeline
  transparently falls back to a standard CWT via `PyWavelets` and still
  produces usable features. CI runs the CWT path by default.
- Feature extraction is deterministic given input signals; classifier
  training is seeded via `--seed`.
