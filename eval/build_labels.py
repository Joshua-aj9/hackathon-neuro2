"""Build data/processed/labels.csv (+ epochs.npz) for BNCI2015-013 with P2's loader, then verify every
label INDEPENDENTLY against the raw EVENT.TYP codes in the .mat files.

    python -m eval.build_labels              # needs the 12 .mat files already in data/raw/; never downloads
    python -m eval.build_labels --download   # lets P2's loader fetch missing files (several GB, CC BY-NC-ND)
    python -m eval.build_labels --from-joined-csv reports/preds_cnn_with_targets.csv   # labels only, P1's pipeline

Why the independent check: P1's train_cnn.py imports P2's eeg/data_alt.py, so labels built with that
loader share P1's code path. verify_against_raw() re-reads TYP with separate code and checks, per event_id
(bnci013-s{subj:02d}-{sess}-r{run:02d}-e{idx:04d}), that label 1 <-> TYP 6/9 and label 0 <-> TYP 5/10.
Outputs stay local: data/processed/ is gitignored and the licence forbids redistributing derivatives.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ERROR_TYP, CORRECT_TYP = {6, 9}, {5, 10}
EVENT_ID = re.compile(r"^bnci013-s(\d{2})-(s[12])-r(\d{2})-e(\d{4})$")


def mat_paths(data_dir: Path, subjects=range(1, 7), sessions=("s1", "s2")):
    """Same two locations P2's download_file() looks in. Returns ({(subj, sess): path}, [missing names])."""
    found, missing = {}, []
    for s in subjects:
        for sess in sessions:
            name = f"Subject{s:02d}_{sess}.mat"
            for p in (data_dir / "raw" / "bnci2015_013" / name,
                      data_dir / "raw" / "MNE-bnci-data" / "database" / "data-sets" / "013-2015" / name):
                if p.exists():
                    found[(s, sess)] = p
                    break
            else:
                missing.append(name)
    return found, missing


def raw_typ_lookup(paths: dict) -> dict:
    """{(subject, session, run_index): TYP array}, read with scipy only (no P1/P2 code)."""
    from scipy.io import loadmat
    out = {}
    for (s, sess), p in paths.items():
        mat = loadmat(p, struct_as_record=False, squeeze_me=True)
        for ri, run in enumerate(np.atleast_1d(mat["run"])):
            out[(s, sess, ri)] = np.atleast_1d(run.header.EVENT.TYP).astype(int)
    return out


def verify_against_raw(rows, typ_lookup) -> dict:
    """rows: iterable of (event_id, label). Returns counts and up to 5 examples of each problem."""
    res = {"n": 0, "ok": 0, "flipped": [], "not_an_outcome_code": [], "bad_id": [], "missing_run_or_index": []}
    for eid, label in rows:
        res["n"] += 1
        m = EVENT_ID.match(eid)
        if not m:
            res["bad_id"].append(eid)
            continue
        s, sess, ri, k = int(m[1]), m[2], int(m[3]), int(m[4])
        typ = typ_lookup.get((s, sess, ri))
        if typ is None or k >= len(typ):
            res["missing_run_or_index"].append(eid)
            continue
        code, label = int(typ[k]), int(label)
        if code not in ERROR_TYP | CORRECT_TYP:
            res["not_an_outcome_code"].append(f"{eid} (TYP {code})")
        elif (code in ERROR_TYP) != (label == 1):
            res["flipped"].append(f"{eid} (TYP {code}, label {label})")
        else:
            res["ok"] += 1
    res["n_problems"] = res["n"] - res["ok"]
    return res


def labels_from_joined_csv(src, out_csv) -> dict:
    """P1's reports/preds_cnn_with_targets.csv -> labels.csv (event_id,subject_id,label). Checks the two
    label columns agree and are binary. These labels come from P1's pipeline: NOT an independent check."""
    rows, problems = [], []
    with open(src, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            y = r["y_true"].strip()
            if y not in ("0", "1"):
                problems.append(f"{r['event_id']}: y_true={y!r}")
                continue
            if r["true_label"] != ("error" if y == "1" else "correct"):
                problems.append(f"{r['event_id']}: y_true={y} but true_label={r['true_label']!r}")
            rows.append((r["event_id"], r["subject_id"], int(y)))
    if problems:
        raise ValueError(f"{len(problems)} bad label rows, e.g. {problems[:5]}")
    ids = [r[0] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate event_ids in joined CSV")
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "subject_id", "label"])
        w.writerows(rows)
    return {"n": len(rows), "error_share": sum(r[2] for r in rows) / len(rows)}


def write_outputs(es, out_dir: Path, epochs=True):
    out_dir.mkdir(parents=True, exist_ok=True)
    subj = np.array([f"s{int(s):02d}" for s in es.subject])
    with open(out_dir / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "subject_id", "label"])
        w.writerows(zip(es.event_id, subj, es.y.astype(int)))
    if epochs:
        np.savez_compressed(out_dir / "epochs.npz", X=es.X.astype("float32"), y=es.y.astype(int), subject=subj,
                            trial=es.event_id, event_id=es.event_id, ch_names=np.array(es.ch_names),
                            sfreq=float(es.sfreq), note="BNCI2015-013 via eeg/data_alt.py (LOCAL ONLY, CC BY-NC-ND)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(REPO / "data"))
    ap.add_argument("--out-dir", default=str(REPO / "data" / "processed"))
    ap.add_argument("--download", action="store_true", help="allow P2's loader to download missing .mat files")
    ap.add_argument("--no-epochs", action="store_true", help="write labels.csv only")
    ap.add_argument("--from-joined-csv", help="build labels.csv from P1's preds_cnn_with_targets.csv instead "
                                              "(no download; labels from P1's pipeline, not independent)")
    a = ap.parse_args()
    if a.from_joined_csv:
        r = labels_from_joined_csv(a.from_joined_csv, Path(a.out_dir) / "labels.csv")
        print(f"wrote {Path(a.out_dir) / 'labels.csv'}: {r['n']} events, error share {r['error_share']:.1%} "
              "(from P1's pipeline; independent raw-code check still pending)")
        raise SystemExit(0)
    data_dir = Path(a.data_dir)
    paths, missing = mat_paths(data_dir)
    if missing and not a.download:
        raise SystemExit(f"{len(missing)} of 12 .mat files not found under {data_dir / 'raw'}: {missing}\n"
                         "Nothing downloaded. Re-run with --download, or copy the files there first.")

    sys.path.insert(0, str(REPO / "eeg"))
    import data_alt as D  # noqa: E402  (P2's loader, default alt_v1 preprocessing = what P1 used)
    es = D.load_dataset(None, D.PreprocConfig(), str(data_dir))
    write_outputs(es, Path(a.out_dir), epochs=not a.no_epochs)
    print(f"wrote {Path(a.out_dir) / 'labels.csv'}: {len(es.y)} events, error share {es.y.mean():.1%}")

    paths, _ = mat_paths(data_dir)
    v = verify_against_raw(zip(es.event_id, es.y), raw_typ_lookup(paths))
    print(f"independent raw-code check: {v['ok']}/{v['n']} labels match TYP (6/9 = error, 5/10 = correct)")
    for k in ("flipped", "not_an_outcome_code", "bad_id", "missing_run_or_index"):
        if v[k]:
            print(f"  {k}: {len(v[k])}, e.g. {v[k][:5]}")
    raise SystemExit(1 if v["n_problems"] else 0)
