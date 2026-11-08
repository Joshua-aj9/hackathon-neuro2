"""SOFTWARE TEST DATA ONLY. Never report metrics on these fake epochs.

    python data/fixtures/make_fixture.py [out_dir]
Writes (default out_dir = data/fixtures/): fixture_epochs.npz, fixture_labels.csv, fixture_preds.jsonl
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

# 16-channel subset of a 10-20 montage; includes FCz and Cz so eval/check_labels.py can plot ERPs.
CH_NAMES = ["Fz", "FC1", "FCz", "FC2", "C3", "C1", "Cz", "C2",
            "C4", "CP1", "CPz", "CP2", "P3", "Pz", "P4", "Oz"]
SFREQ = 256.0                                                    # 154 samples ~= 0-600 ms


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    n_sub, n_per = 6, 40
    subjects = np.repeat([f"s{i + 1:02d}" for i in range(n_sub)], n_per)
    trials = np.tile(np.arange(n_per), n_sub)
    y = (rng.random(len(subjects)) < 0.225).astype(int)          # ~22.5% "error", in the expected 20-25% for BNCI2015-013
    X = rng.normal(size=(len(y), len(CH_NAMES), 154)).astype("float32")
    X[y == 1, :, 60:90] += 0.5                                   # planted effect so baselines have something to find
    np.savez_compressed(out / "fixture_epochs.npz", X=X, y=y, subject=subjects, trial=trials,
                        ch_names=np.array(CH_NAMES), sfreq=SFREQ, note="SYNTHETIC SOFTWARE FIXTURE")

    with open(out / "fixture_labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "subject_id", "label"])
        for i in range(len(y)):
            w.writerow([f"ev-{i:04d}", subjects[i], int(y[i])])

    with open(out / "fixture_preds.jsonl", "w") as f:
        for i in range(len(y)):
            p = float(np.clip(0.3 + 0.4 * y[i] + rng.normal(0, 0.2), 0, 1))
            f.write(json.dumps({"event_id": f"ev-{i:04d}", "source": "mock", "prob_perceived_problem": p,
                                "confidence": 0.7, "quality_ok": True, "model_version": "mock_v0",
                                "epoch_start_ms_from_event": 0, "epoch_end_ms_from_event": 600,
                                "inference_latency_ms": 5, "is_live": False}) + "\n")
    print("fixtures written to", out, "(SYNTHETIC, software tests only)")
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
