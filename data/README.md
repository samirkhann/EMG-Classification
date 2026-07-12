# Data

## Datasets used in the paper

### 1. PhysioNet EMG DB (needle EMG, 3 subjects)

https://physionet.org/content/emgdb/1.0.0/

Three subjects — one healthy, one with neuropathy, one with myopathy —
recorded at 50 kHz then downsampled. Distributed as WFDB records
(`.hea` + `.dat` files).

Download the records to `data/physionet/`, then either:
- Install `wfdb` (`pip install wfdb`) and use `src.signal_io.load_physionet_record`, or
- Export each signal to CSV/NPY and use `load_signal_csv` / `load_signal_npy`.

### 2. Kaggle EMG dataset (500 subjects, symptomatic vs. asymptomatic)

https://www.kaggle.com/code/kerneler/starter-electromyography-emg-dataset-533d170a-8/data

Download the CSVs to `data/kaggle/`.

## Running without downloads (synthetic mode)

```bash
python scripts/train.py --synthetic --transform cwt --out_dir outputs
```

The synthetic generator produces two-class EMG-like burst signals with
different rates and amplitudes. Classifiers reliably learn the split;
**do not** compare synthetic accuracy against the paper's real-data
numbers.
