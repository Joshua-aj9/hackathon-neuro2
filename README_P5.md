# P5: Evaluation & Integration (CPU)

Everything here runs on CPU and works before any GPU model exists.

```powershell
python data/fixtures/make_fixture.py          # SYNTHETIC software fixtures only
python -m pytest -q                           # contract, metric and leakage tests
python -m eval.baselines --data data/fixtures/fixture_epochs.npz --out reports/baseline_fixture.json
python -m eval.make_report --labels data/fixtures/fixture_labels.csv --preds data/fixtures/fixture_preds.jsonl --out reports/summary_fixture.md
```
Fixture numbers are meaningless: they test the code only. Never report them.

## What P1/P2 must hand over
1. Held-out predictions: one JSON line per event in the README 6.2 payload format, e.g. `reports/preds_cnn.jsonl`.
2. The labels file used for testing: `data/processed/labels.csv` with `event_id,subject_id,label` (1 = error).
3. If possible, the epochs as `data/processed/epochs.npz` (`X` [B,C,T], `y`, `subject`, `trial`) so P5 can run the CPU baselines on the identical events.
4. Optional review export: `reports/preds_cnn_with_targets.csv` joins held-out CNN scores to the actual labels by `event_id` at threshold 0.5. P5 should use the separate JSONL predictions and labels CSV as its inputs; the joined CSV is for inspection only.

## Files
| file | what |
|---|---|
| `configs/split.yaml` | shared split rules (seed 42, leave-one-subject-out) |
| `eval/schema.py` | validators for prediction / event / decision contracts |
| `eval/metrics.py` | balanced acc, AUROC, PR-AUC, sens/spec, Brier, ECE, subject bootstrap CI, permutation test, interruption rate |
| `eval/splits.py` | LOSO splits + leakage checks |
| `eval/baselines.py` | class-prior, shrinkage-LDA, logistic regression on binned ERP features (LOSO) |
| `eval/make_report.py` | compares models on identical held-out events -> `reports/summary.md` |
| `tests/` | contract, metric and leakage tests |
