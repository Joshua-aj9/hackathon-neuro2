"""Compare model predictions on the SAME held-out events and write reports/summary.md.

Each model owner (P1, P2) saves held-out predictions as JSON lines in the prediction-payload format
(README 6.2), one per event, e.g. reports/preds_cnn.jsonl. Labels live separately in a labels CSV
with columns event_id,subject_id,label (1 = error), so models never see labels at inference.

    python -m eval.make_report --labels data/processed/labels.csv \
        --preds reports/preds_cnn.jsonl reports/preds_alt.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from eval.metrics import binary_metrics, label_permutation_pvalue, subject_bootstrap_ci
from eval.schema import validate_prediction


def load_labels(path):
    with open(path, newline="") as f:
        return {r["event_id"]: (r["subject_id"], int(r["label"])) for r in csv.DictReader(f)}


def load_preds(path):
    preds, problems = {}, []
    for i, line in enumerate(Path(path).read_text().splitlines()):
        if not line.strip():
            continue
        p = json.loads(line)
        errs = validate_prediction(p)
        if errs:
            problems.append(f"line {i + 1}: {errs}")
        preds[p["event_id"]] = p
    return preds, problems


def evaluate(labels, preds, threshold=0.5):
    ids = sorted(set(labels) & set(preds))
    missing = sorted(set(labels) - set(preds))
    y = np.array([labels[i][1] for i in ids])
    s = np.array([labels[i][0] for i in ids])
    p = np.array([preds[i]["prob_perceived_problem"] for i in ids])
    m = binary_metrics(y, p, threshold)
    m["bal_acc_ci95_by_subject"] = subject_bootstrap_ci(y, p, s, threshold=threshold)
    m["auroc_perm_p"] = label_permutation_pvalue(y, p)
    m["n_missing_predictions"] = len(missing)
    m["any_live"] = any(preds[i]["is_live"] for i in ids)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default="reports/summary.md")
    a = ap.parse_args()
    labels = load_labels(a.labels)
    rows = []
    for path in a.preds:
        preds, problems = load_preds(path)
        if problems:
            print(f"CONTRACT PROBLEMS in {path}:", *problems[:10], sep="\n  ")
        m = evaluate(labels, preds, a.threshold)
        rows.append((Path(path).stem, m))
    lines = ["# Results summary", "",
             "Dataset: BNCI2015-013 observed-cursor ErrP (PUBLIC DATASET, replay). Supports H1 only.", "",
             "| model | n | bal. acc | 95% CI (by subject) | AUROC | perm. p | PR-AUC | sens | spec | Brier | ECE |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in rows:
        lo, hi = m["bal_acc_ci95_by_subject"]
        lines.append(f"| {name} | {m['n']} | {m['balanced_accuracy']:.3f} | {lo:.3f}–{hi:.3f} | {m['auroc']:.3f} | "
                     f"{m['auroc_perm_p']:.3f} | {m['pr_auc']:.3f} | {m['sensitivity']:.3f} | {m['specificity']:.3f} | "
                     f"{m['brier']:.3f} | {m['ece']:.3f} |")
    lines += ["", f"Threshold {a.threshold}. Error-class prevalence: {rows[0][1]['prevalence_error']:.3f} (needed to read PR-AUC)."]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
