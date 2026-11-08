"""Sanity-check labels in an epochs file before anyone trains or evaluates on it.

    python -m eval.check_labels --data data/processed/epochs.npz

Expected npz keys: X (B, C, T), y (B,) with 1 = error, subject (B,); optional trial, ch_names, sfreq.
Prints class counts overall and per subject, flags an error-class share outside 15-30%
(BNCI2015-013 should be ~20-25%: P2 measured 24% on s01/s1 from raw codes 6/9 vs 5/10), and saves
the average ERP per class at FCz and Cz to reports/figures/. A flipped mapping (e.g. MOABB "Target"
taken as error; it actually means correct) shows up here as ~75% "error".
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

EXPECTED_ERROR_SHARE = (0.15, 0.30)
PLOT_CHANNELS = ("FCz", "Cz")

# Reference palette (dataviz skill): categorical slots 1 and 2, validated as an adjacent pair.
COLOR = {0: "#2a78d6", 1: "#eb6834"}
CLASS_NAME = {0: "correct", 1: "error"}
INK, INK_MUTED, GRID, AXIS = "#1f1f1c", "#6b6a63", "#e1e0d9", "#c3c2b7"


def class_counts(y, subjects, lo=EXPECTED_ERROR_SHARE[0], hi=EXPECTED_ERROR_SHARE[1]) -> dict:
    """Counts and error share overall and per subject, plus human-readable flags."""
    y = np.asarray(y).astype(int)
    s = np.asarray(subjects).astype(str)
    flags = []
    bad = sorted(set(np.unique(y).tolist()) - {0, 1})
    if bad:
        flags.append(f"labels must be 0/1, found {bad}")

    def summary(mask):
        n_err = int((y[mask] == 1).sum())
        n = int(mask.sum())
        return {"n": n, "n_error": n_err, "n_correct": n - n_err, "error_share": n_err / n if n else float("nan")}

    overall = summary(np.ones(len(y), bool))
    per_subject = {sub: summary(s == sub) for sub in sorted(np.unique(s).tolist())}
    if not lo <= overall["error_share"] <= hi:
        flags.append(f"overall error share {overall['error_share']:.1%} is outside {lo:.0%}-{hi:.0%}: "
                     "check the event-code mapping (error = 6, 9; correct = 5, 10)")
    for sub, c in per_subject.items():
        if not lo <= c["error_share"] <= hi:
            flags.append(f"subject {sub}: error share {c['error_share']:.1%} is outside {lo:.0%}-{hi:.0%}")
    return {"overall": overall, "per_subject": per_subject, "flags": flags}


def plot_erp(X, y, ch_names, sfreq, out_path, channels=PLOT_CHANNELS, tmin_ms=0.0, title_note=""):
    """Average ERP per class (mean +/- 1 SEM) at each requested channel; one panel per channel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X, y = np.asarray(X), np.asarray(y).astype(int)
    lookup = {str(c).lower(): i for i, c in enumerate(ch_names)}
    found = [(c, lookup[c.lower()]) for c in channels if c.lower() in lookup]
    missing = [c for c in channels if c.lower() not in lookup]
    if not found:
        return None, missing
    t = tmin_ms + np.arange(X.shape[2]) / sfreq * 1000.0

    fig, axes = plt.subplots(1, len(found), figsize=(5.2 * len(found), 3.6), sharey=True, squeeze=False)
    for ax, (name, ci) in zip(axes[0], found):
        for cls in (0, 1):
            sel = X[y == cls, ci, :]
            if len(sel) == 0:
                continue
            mean = sel.mean(axis=0)
            sem = sel.std(axis=0, ddof=1) / np.sqrt(len(sel)) if len(sel) > 1 else np.zeros_like(mean)
            ax.fill_between(t, mean - sem, mean + sem, color=COLOR[cls], alpha=0.15, linewidth=0)
            ax.plot(t, mean, color=COLOR[cls], linewidth=2, linestyle="--" if cls else "-",
                    label=f"{CLASS_NAME[cls]} (n={len(sel)})")
            ax.annotate(CLASS_NAME[cls], (t[-1], mean[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK_MUTED)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK_MUTED, labelsize=9)
        ax.set_title(name, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("time from event (ms)", color=INK_MUTED, fontsize=9)
    axes[0][0].set_ylabel("amplitude (file units)", color=INK_MUTED, fontsize=9)
    axes[0][-1].legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.suptitle(f"Average ERP by class, mean ± 1 SEM{title_note}", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, facecolor="white")
    plt.close(fig)
    return out_path, missing


def check(data_path, fig_path="reports/figures/erp_by_class.png", tmin_ms=0.0) -> dict:
    d = np.load(data_path, allow_pickle=False)
    for k in ("X", "y", "subject"):
        if k not in d.files:
            raise KeyError(f"{data_path} is missing required key '{k}'")
    res = class_counts(d["y"], d["subject"])
    if len(d["y"]) != d["X"].shape[0]:
        res["flags"].append(f"X has {d['X'].shape[0]} epochs but y has {len(d['y'])}")
    res["figure"] = None
    if "ch_names" not in d.files or "sfreq" not in d.files:
        res["flags"].append("no ch_names/sfreq in file: ERP plot skipped")
        return res
    note = " (SYNTHETIC FIXTURE)" if "note" in d.files and "SYNTHETIC" in str(d["note"]) else ""
    fig, missing = plot_erp(d["X"], d["y"], d["ch_names"], float(d["sfreq"]), fig_path, tmin_ms=tmin_ms,
                            title_note=note)
    if missing:
        res["flags"].append(f"channels not found, not plotted: {missing}")
    res["figure"] = str(fig) if fig else None
    return res


def print_report(res):
    o = res["overall"]
    print(f"overall: {o['n']} epochs, {o['n_error']} error / {o['n_correct']} correct "
          f"({o['error_share']:.1%} error)")
    print(f"{'subject':>8} {'n':>5} {'error':>6} {'correct':>8} {'error %':>8}")
    for sub, c in res["per_subject"].items():
        print(f"{sub:>8} {c['n']:>5} {c['n_error']:>6} {c['n_correct']:>8} {c['error_share']:>8.1%}")
    if res.get("figure"):
        print("ERP figure saved to", res["figure"])
    print("FLAGS:" if res["flags"] else "no flags", *res["flags"], sep="\n  ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--fig", default="reports/figures/erp_by_class.png")
    ap.add_argument("--tmin-ms", type=float, default=0.0, help="time of the first sample relative to the event")
    a = ap.parse_args()
    r = check(a.data, a.fig, a.tmin_ms)
    print_report(r)
    raise SystemExit(1 if r["flags"] else 0)
