# Notes from P2 (alt decoder) for P1 (CNN decoder)

Things we need to agree on so P5's `eval/make_report.py` can compare our models on the
**same held-out events**. Code referenced here lives in `eeg/data_alt.py` on branch
`p2/alt-decoder`.

## 1. Which event code is an error (BNCI2015-013)

Raw `run.header.EVENT.TYP` codes in the original `.mat` files:

| TYP | meaning | label |
|---|---|---|
| 5  | correct, cursor moved left  | 0 |
| 10 | correct, cursor moved right | 0 |
| 6  | **error**, cursor moved left  | **1** |
| 9  | **error**, cursor moved right | **1** |

Other codes in the files (1, 2, 4, 8) are not cursor outcomes; exclude them.
`EVENT.POS` is 1-based, so subtract 1 for a sample index.

Sanity check on real data (subject 1, session s1): 489 epochs, 24% errors (minority,
as expected), and the error-minus-correct wave at FCz shows a clear ErrP
(about -5 uV at ~310 ms, +7 uV at ~375 ms with our causal 1-10 Hz filter).

## 2. MOABB label trap -- please check your loader

MOABB's `BNCI2015_013` declares `events={"Target": 1, "NonTarget": 2}`, but its
converter writes the stim channel as **1 = correct, 2 = error**. So through MOABB's
P300 paradigm, **"Target" means CORRECT and "NonTarget" means ERROR**. If you map
`Target -> error`, your labels are flipped. Quick check: the error class should be
the minority (~20-30%).

## 3. Shared event IDs (needed for P5's comparison)

`make_report` joins predictions to labels on `event_id`. If our IDs differ, our models
can't be compared on identical events. P2 uses:

```
bnci013-s{subject:02d}-{session}-r{run:02d}-e{event_index:04d}
e.g. bnci013-s01-s1-r03-e0042
```

- `session` is the file: `s1` / `s2`
- `run` is the 0-based index into `mat["run"]` within that file
- `event_index` is the 0-based index into that run's `EVENT.TYP` list (all codes, before filtering)

Simplest option: load data through `eeg/data_alt.py`, so we get identical epochs,
labels and IDs automatically:

```python
import sys; sys.path.insert(0, "eeg")
import data_alt as D
es = D.load_dataset()            # all 6 subjects; downloads ~4 GB on first run
es.X, es.y, es.subject, es.event_id, es.ch_names   # X: [N, 64, 38] float32, uV, 64 Hz
folds = D.loso_folds(es.subject) # seed 42; each fold: test, val (from training side), train
```

You can still use your own preprocessing (e.g. a different band or sample rate via
`D.PreprocConfig(...)`). Just keep the same event set and `event_id`s.

## 4. Split (README 6.6, also `configs/split.yaml` from P5)

Leave-one-subject-out, seed 42. In `data_alt.loso_folds`, each fold also holds out one
*training* subject as validation, for early stopping, calibration and threshold choice.
The test subject is never used for any of those. Using the same folds makes our
per-subject numbers directly comparable.

## 5. What P5 (Kojo) wants from each of us -- see `README_P5.md`

- Held-out predictions, one JSON line per event in the README 6.2 payload format.
  P2 writes `reports/preds_alt.jsonl`; you'd write `reports/preds_cnn.jsonl`.
- `data/processed/labels.csv` with `event_id,subject_id,label` (1 = error,
  subject_id like `s01`). If we share event IDs, one labels file serves both models.
- Optionally `data/processed/epochs.npz` (`X`, `y`, `subject`, `trial`).

`data/` is gitignored. The dataset is CC BY-NC-ND 4.0, so don't commit raw data or epochs.

## 6. Output files -- same folders, different names

| | P1 | P2 |
|---|---|---|
| `models/` | `eeg_cnn.pt`, `cnn_metadata.json` | `eeg_alt.pt`, `alt_metadata.json` |
| `reports/` | `cnn_metrics.json`, `preds_cnn.jsonl` | `alt_metrics.json`, `preds_alt*.jsonl` |
| `eeg/` | `train_cnn.py`, `predict_cnn.py` | `*_alt.py` |

## 7. Cloud GPU

`notebooks/p2_alt_train.ipynb` runs on Kaggle (GPU T4 x2, Internet on) or Colab (T4).
The cloud download speed matters more than the GPU: the models train in seconds per fold.
