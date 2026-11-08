"""SOFTWARE TEST DATA ONLY. Never report metrics on these fake epochs.

    python data/fixtures/make_fixture.py
Writes: data/fixtures/fixture_epochs.npz, fixture_labels.csv, fixture_preds.jsonl
"""

import csv
import json
from pathlib import Path

import numpy as np

here = Path(__file__).parent
rng = np.random.default_rng(42)
n_sub, n_per = 6, 40
subjects = np.repeat([f"s{i + 1:02d}" for i in range(n_sub)], n_per)
trials = np.tile(np.arange(n_per), n_sub)
y = (rng.random(len(subjects)) < 0.3).astype(int)            # ~30% "error" events
X = rng.normal(size=(len(y), 16, 154)).astype("float32")
X[y == 1, :, 60:90] += 0.5                                     # planted effect so baselines have something to find
np.savez_compressed(here / "fixture_epochs.npz", X=X, y=y, subject=subjects, trial=trials,
                    note="SYNTHETIC SOFTWARE FIXTURE")

with open(here / "fixture_labels.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["event_id", "subject_id", "label"])
    for i in range(len(y)):
        w.writerow([f"ev-{i:04d}", subjects[i], int(y[i])])

with open(here / "fixture_preds.jsonl", "w") as f:
    for i in range(len(y)):
        p = float(np.clip(0.3 + 0.4 * y[i] + rng.normal(0, 0.2), 0, 1))
        f.write(json.dumps({"event_id": f"ev-{i:04d}", "source": "mock", "prob_perceived_problem": p,
                            "confidence": 0.7, "quality_ok": True, "model_version": "mock_v0",
                            "epoch_start_ms_from_event": 0, "epoch_end_ms_from_event": 600,
                            "inference_latency_ms": 5, "is_live": False}) + "\n")
print("fixtures written to", here, "(SYNTHETIC, software tests only)")
