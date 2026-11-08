"""Build first-pass epochs for subject 1 of BNCI2015-013.

MOABB 1.2's BNCI loader downloads the two source files into data/raw. Its
converter maps event types 5/10 to correct=1 and 6/9 to error=2. This script
reads the cached MATLAB runs directly to avoid constructing MNE Raw objects
for this initial inventory/epoching pass.

Run with: .venv312\\Scripts\\python.exe main.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"
SUBJECT = 1
TMIN = 0.0
TMAX = 0.6
EVENT_CODES = {"correct": 1, "error": 2}
RAW_TYPE_TO_CLASS = {5: 1, 10: 1, 6: 2, 9: 2}


def load_runs(mat_path: Path) -> list:
    """Load one MOABB-cached file and normalize its MATLAB run container."""
    mat = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    return list(np.atleast_1d(mat["run"]))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = RAW_DIR / "MNE-bnci-data" / "database" / "data-sets" / "013-2015"
    mat_files = [base / f"Subject{SUBJECT:02d}_{session}.mat" for session in ("s1", "s2")]
    missing = [str(path) for path in mat_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Run the MOABB BNCI2015-013 downloader first; missing: " + ", ".join(missing)
        )

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    session_reports: list[dict] = []
    channel_names: list[str] | None = None
    sampling_rates: set[float] = set()
    session_index = 0

    for mat_path in mat_files:
        mat_session = mat_path.stem[-2:]
        runs = load_runs(mat_path)
        for run_index, run in enumerate(runs, start=1):
            session_index += 1
            session_id = f"{mat_session}_block_{run_index:02d}"
            group_id = f"sub-{SUBJECT:02d}/{session_id}"
            eeg = np.asarray(run.eeg, dtype=np.float32)
            sfreq = float(run.header.SampleRate)
            labels = [str(value) for value in np.atleast_1d(run.header.Label)[:-1]]
            if eeg.ndim != 2 or eeg.shape[1] != len(labels):
                raise RuntimeError(
                    f"Unexpected EEG/channel dimensions in {session_id}: "
                    f"{eeg.shape}, {len(labels)} channels"
                )
            if channel_names is None:
                channel_names = labels
            elif channel_names != labels:
                raise RuntimeError(f"EEG channel order changed in {session_id}")
            sampling_rates.add(sfreq)

            event_types = np.asarray(run.header.EVENT.TYP).reshape(-1).astype(int)
            event_positions = np.asarray(run.header.EVENT.POS).reshape(-1).astype(int)
            if len(event_types) != len(event_positions):
                raise RuntimeError(f"Mismatched event types and positions in {session_id}")
            n_samples = int(round((TMAX - TMIN) * sfreq)) + 1
            xs: list[np.ndarray] = []
            ys: list[int] = []
            raw_counts = {name: 0 for name in EVENT_CODES}
            for event_type, one_based_pos in zip(event_types, event_positions):
                class_code = RAW_TYPE_TO_CLASS.get(int(event_type))
                if class_code is None:
                    continue
                class_name = "correct" if class_code == EVENT_CODES["correct"] else "error"
                raw_counts[class_name] += 1
                start = int(one_based_pos) - 1
                stop = start + n_samples
                if start < 0 or stop > len(eeg):
                    continue
                # MOABB's _convert_run_epfl scales the recorded microvolts to V.
                xs.append((eeg[start:stop, :].T * 1e-6).astype(np.float32, copy=False))
                ys.append(class_code)

            x = np.stack(xs, axis=0)
            y = np.asarray(ys, dtype=np.int64)
            all_x.append(x)
            all_y.append(y)
            all_groups.append(np.full(len(y), group_id, dtype="U64"))
            epoch_counts = {
                name: int(np.sum(y == code)) for name, code in EVENT_CODES.items()
            }
            session_reports.append(
                {
                    "session_id": session_id,
                    "group_id": group_id,
                    "source_file": mat_path.name,
                    "sampling_rate_hz": sfreq,
                    "n_eeg_channels": len(labels),
                    "channel_names": labels,
                    "event_ids": EVENT_CODES,
                    "raw_event_counts": raw_counts,
                    "epoch_counts": epoch_counts,
                    "n_epochs": len(y),
                    "epoch_tmin_s": TMIN,
                    "epoch_tmax_s": TMAX,
                    "n_samples_per_epoch": n_samples,
                    "dropped_out_of_bounds_epochs": sum(raw_counts.values()) - len(y),
                }
            )
            print(f"Loaded {group_id}: {len(y)} epochs ({epoch_counts})", flush=True)

    if session_index != 20:
        raise RuntimeError(f"Expected 20 blocks for one subject, found {session_index}")
    if len(sampling_rates) != 1:
        raise RuntimeError(f"Sampling rate changed across blocks: {sorted(sampling_rates)}")
    if channel_names is None or not all_x:
        raise RuntimeError("No EEG epochs were created")

    x_all = np.concatenate(all_x, axis=0)
    y_all = np.concatenate(all_y)
    groups_all = np.concatenate(all_groups)
    aggregate_counts = {
        name: int(np.sum(y_all == code)) for name, code in EVENT_CODES.items()
    }
    epochs_path = OUT_DIR / f"sub-{SUBJECT:02d}_epochs.npz"
    metadata_path = OUT_DIR / f"sub-{SUBJECT:02d}_metadata.json"
    np.savez_compressed(
        epochs_path,
        X=x_all,
        y=y_all,
        group_id=groups_all,
        event_id=json.dumps(EVENT_CODES),
        channel_names=json.dumps(channel_names),
    )
    metadata = {
        "dataset": "BNCI2015-013",
        "subject_id": SUBJECT,
        "loader": "MOABB BNCI2015-013 raw-file acquisition; MOABB 1.2 low-level MAT format",
        "moabb_version": "1.2.0",
        "event_ids": EVENT_CODES,
        "raw_event_type_to_class": RAW_TYPE_TO_CLASS,
        "label_semantics": {
            "correct": "Correct feedback; raw event types 5 and 10; MOABB code 1.",
            "error": "Erroneous feedback; raw event types 6 and 9; MOABB code 2.",
        },
        "label_source": "MOABB 1.2 _convert_run_epfl event mapping; Chavarriaga & Millan (2010), doi:10.1109/TNSRE.2010.2053387.",
        "sampling_rate_hz": next(iter(sampling_rates)),
        "channels": channel_names,
        "n_channels": int(x_all.shape[1]),
        "epoch_window_seconds": [TMIN, TMAX],
        "n_samples_per_epoch": int(x_all.shape[-1]),
        "shape": list(x_all.shape),
        "aggregate_epoch_counts": aggregate_counts,
        "sessions": session_reports,
        "artifacts": {
            "epochs_npz": str(epochs_path.relative_to(ROOT)),
            "download_cache": str((RAW_DIR / "MNE-bnci-data").relative_to(ROOT)),
        },
        "license_note": "Source dataset is CC BY-NC-ND 4.0. Raw data and derived epochs are local-only; check licence before redistribution.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"shape": x_all.shape, "counts": aggregate_counts}, indent=2))
    print(f"Saved {epochs_path} and {metadata_path}")


if __name__ == "__main__":
    main()
