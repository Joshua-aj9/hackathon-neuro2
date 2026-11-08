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

from eval.metrics import (binary_metrics, high_score_reliability, label_permutation_pvalue,
                          paired_subject_bootstrap_diff, per_subject, subject_bootstrap_ci)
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


class EventIdMismatch(ValueError):
    """Predictions and labels don't describe the same events (usually different event_id formats)."""


def check_id_overlap(labels, preds, min_coverage=0.9, n_examples=3, name="predictions"):
    """Stop if too few labelled events have a prediction. Shared format (eeg/NOTES_FOR_P1.md):
    bnci013-s{subject:02d}-{session}-r{run:02d}-e{event_index:04d}."""
    shared = set(labels) & set(preds)
    coverage = len(shared) / len(labels) if labels else 0.0
    if shared and coverage >= min_coverage:
        return coverage
    label_only = sorted(set(labels) - set(preds))[:n_examples]
    pred_only = sorted(set(preds) - set(labels))[:n_examples]
    raise EventIdMismatch(
        f"{name}: only {len(shared)} of {len(labels)} labelled events have a prediction "
        f"({coverage:.1%}; need >= {min_coverage:.0%}). {len(preds)} predictions in total.\n"
        f"  example label IDs without a prediction: {label_only}\n"
        f"  example prediction IDs without a label: {pred_only}\n"
        f"  Expected shared format: bnci013-s01-s1-r03-e0042 (see eeg/NOTES_FOR_P1.md).")


def evaluate(labels, preds, threshold=0.5, min_coverage=0.9, name="predictions", quality_ok_only=False,
             keep_arrays=False):
    """Metrics on shared events. The ID guard always runs on ALL predictions; quality_ok_only then scores
    only events the model did not abstain on, and `coverage` = scored events / labelled events."""
    check_id_overlap(labels, preds, min_coverage, name=name)
    ids = sorted(set(labels) & set(preds))
    missing = sorted(set(labels) - set(preds))
    if quality_ok_only:
        ids = [i for i in ids if preds[i]["quality_ok"]]
    y = np.array([labels[i][1] for i in ids])
    s = np.array([labels[i][0] for i in ids])
    p = np.array([preds[i]["prob_perceived_problem"] for i in ids])
    m = binary_metrics(y, p, threshold)
    m["subset"] = "quality_ok only" if quality_ok_only else "all events"
    m["coverage"] = len(ids) / len(labels)
    m["bal_acc_ci95_by_subject"] = subject_bootstrap_ci(y, p, s, threshold=threshold)
    m["auroc_ci95_by_subject"] = subject_bootstrap_ci(y, p, s, metric="auroc", threshold=threshold)
    m["auroc_perm_p"] = label_permutation_pvalue(y, p)
    m["n_missing_predictions"] = len(missing)
    m["any_live"] = any(preds[i]["is_live"] for i in ids)
    m["per_subject"] = {k: {key: v[key] for key in ("n", "prevalence_error", "auroc", "balanced_accuracy",
                                                   "sensitivity", "specificity")}
                        for k, v in per_subject(y, p, s, threshold).items()}
    if keep_arrays:
        m["_arrays"] = (y, p, s)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-coverage", type=float, default=0.9,
                    help="stop if fewer than this share of labelled events have a prediction")
    ap.add_argument("--out", default="reports/summary.md")
    ap.add_argument("--labels-note", default="", help="provenance of the labels, printed in the report header")
    ap.add_argument("--fig-dir", default=None, help="write ROC / per-subject / calibration figures here")
    a = ap.parse_args()
    labels = load_labels(a.labels)
    rows = []
    for path in a.preds:
        preds, problems = load_preds(path)
        if problems:
            print(f"CONTRACT PROBLEMS in {path}:", *problems[:10], sep="\n  ")
        for q in (False, True):
            try:
                m = evaluate(labels, preds, a.threshold, a.min_coverage, name=path, quality_ok_only=q,
                             keep_arrays=True)
            except EventIdMismatch as e:
                raise SystemExit(f"EVENT ID MISMATCH, no report written.\n{e}")
            rows.append((Path(path).stem, m))

    f3 = lambda v: f"{v:.3f}"
    lines = ["# Results summary", "",
             "**PUBLIC DATASET (BNCI2015-013 observed-cursor ErrP, offline replay). Supports H1 only;** "
             "says nothing about reading code/maths or AI errors (H2/H3).", ""]
    if a.labels_note:
        lines += [f"Labels: {a.labels_note}", ""]
    lines += ["Subject-level 95% CIs resample the 6 subjects (coarse with so few). perm. p = AUROC label-permutation "
              "test (1000 shuffles; 0.001 is the smallest possible value).", "",
              "| model | events | coverage | error share | bal. acc | 95% CI | AUROC | 95% CI | perm. p | PR-AUC | "
              "sens | spec | Brier | ECE |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, m in rows:
        (blo, bhi), (alo, ahi) = m["bal_acc_ci95_by_subject"], m["auroc_ci95_by_subject"]
        lines.append(f"| {name} ({m['subset']}) | {m['n']} | {m['coverage']:.1%} | {m['prevalence_error']:.1%} | "
                     f"{f3(m['balanced_accuracy'])} | {f3(blo)}–{f3(bhi)} | {f3(m['auroc'])} | {f3(alo)}–{f3(ahi)} | "
                     f"{f3(m['auroc_perm_p'])} | {f3(m['pr_auc'])} | {f3(m['sensitivity'])} | "
                     f"{f3(m['specificity'])} | {f3(m['brier'])} | {f3(m['ece'])} |")
    lines += ["", f"Chance: AUROC 0.5, balanced accuracy 0.5, PR-AUC = error share. Threshold {a.threshold} "
              "(not tuned on test subjects).", "", "## Per subject (all events)", "",
              "| subject | n | error share | " + " | ".join(f"{n} AUROC | {n} bal. acc" for n, m in rows
                                                       if m["subset"] == "all events") + " |",
              "|---|---|---|" + "---|---|" * sum(m["subset"] == "all events" for _, m in rows)]
    all_rows = [(n, m) for n, m in rows if m["subset"] == "all events"]
    for sub in sorted(all_rows[0][1]["per_subject"]):
        ps0 = all_rows[0][1]["per_subject"][sub]
        cells = " | ".join(f"{f3(m['per_subject'][sub]['auroc'])} | {f3(m['per_subject'][sub]['balanced_accuracy'])}"
                           for _, m in all_rows)
        lines.append(f"| {sub} | {ps0['n']} | {ps0['prevalence_error']:.1%} | {cells} |")

    if len(all_rows) > 1:
        ref_name, ref = all_rows[0]
        y0, p0, s0 = ref["_arrays"]
        lines += ["", f"## Paired difference vs {ref_name} (all events, same subjects resampled for both)", "",
                  "Positive = better than the reference. If the 95% CI includes 0, the difference is within "
                  "the uncertainty.", "",
                  f"| model | ΔAUROC | 95% CI | subjects better | Δbal. acc @{a.threshold:g} | 95% CI | "
                  "subjects better |", "|---|---|---|---|---|---|---|"]
        for name, m in all_rows[1:]:
            y1, p1, s1 = m["_arrays"]
            assert np.array_equal(y0, y1) and np.array_equal(s0, s1), "models must be scored on identical events"
            da = paired_subject_bootstrap_diff(y0, p0, p1, s0, "auroc", a.threshold)
            db = paired_subject_bootstrap_diff(y0, p0, p1, s0, "balanced_accuracy", a.threshold)
            m["paired_vs_reference"] = {"reference": ref_name, "auroc": da, "balanced_accuracy": db}
            lines.append(f"| {name} | {da['diff']:+.3f} | {da['ci95'][0]:+.3f} to {da['ci95'][1]:+.3f} | "
                         f"{da['subjects_better']}/{da['n_subjects']} | {db['diff']:+.3f} | "
                         f"{db['ci95'][0]:+.3f} to {db['ci95'][1]:+.3f} | {db['subjects_better']}/{db['n_subjects']} |")
    lines += ["", "## High scores: how often is a flagged event really an error? (all events)", "",
              "| model | cut | events flagged | share of events | mean predicted | observed error share |",
              "|---|---|---|---|---|---|"]
    for name, m in all_rows:
        y, p, _ = m["_arrays"]
        for cut in (0.5, 0.8):
            r = high_score_reliability(y, p, cut)
            m.setdefault("high_score", []).append(r)
            lines.append(f"| {name} | {cut} | {r['n_flagged']} | {r['share_of_events']:.1%} | "
                         f"{r['mean_predicted']:.2f} | {r['observed_error_share']:.1%} |")

    if a.fig_dir:
        from eval.report_figures import make_figures
        figs = make_figures([(n, m["_arrays"]) for n, m in all_rows], a.fig_dir, a.threshold)
        lines += ["", "## Figures", ""] + [f"- `{p}`" for p in figs]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    js = [{"model": n, **{k: v for k, v in m.items() if k != "_arrays"}} for n, m in rows]
    Path(a.out).with_suffix(".json").write_text(json.dumps(js, indent=2), encoding="utf-8")
    print("\n".join(lines))
