"""Figures for eval/make_report.py: ROC, per-subject AUROC, calibration. Every figure is stamped
PUBLIC DATASET / H1 only. Colours: dataviz reference palette slots 1-2 (validated adjacent pair);
models also differ by marker/line style, so identity never relies on colour alone."""

from __future__ import annotations

from pathlib import Path

import numpy as np

SERIES = [("#2a78d6", "-", "o"), ("#eb6834", "--", "D"), ("#1baf7a", ":", "s")]
INK, INK_MUTED, GRID, AXIS = "#1f1f1c", "#6b6a63", "#e1e0d9", "#c3c2b7"
STAMP = "PUBLIC DATASET · BNCI2015-013 observed-cursor ErrP (replay) · H1 only"


def _style(ax, title):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")


def _save(fig, path):
    fig.text(0.01, 0.01, STAMP, fontsize=8, color=INK_MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=130, facecolor="white")


def make_figures(models, fig_dir, threshold=0.5):
    """models: list of (name, (y, p, subject)) on identical events. Returns written paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve

    out = Path(fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=AXIS, linestyle=(0, (4, 3)), linewidth=1)
    ax.annotate("chance", (0.62, 0.56), color=INK_MUTED, fontsize=9, rotation=38)
    for (name, (y, p, _)), (c, ls, _) in zip(models, SERIES):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=c, linestyle=ls, linewidth=2, label=f"{name} (AUROC {roc_auc_score(y, p):.3f})")
    ax.set_xlabel("false-alarm rate (1 - specificity)", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("sensitivity", color=INK_MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    _style(ax, "ROC, all held-out events (leave-one-subject-out)")
    paths.append(out / "roc.png")
    _save(fig, paths[-1])
    plt.close(fig)

    subs = sorted(np.unique(models[0][1][2]).tolist())
    fig, ax = plt.subplots(figsize=(5.6, 0.45 * len(subs) + 1.6))
    ax.axvline(0.5, color=AXIS, linestyle=(0, (4, 3)), linewidth=1)
    ax.annotate("chance", (0.505, len(subs) - 0.4), color=INK_MUTED, fontsize=9)
    offsets = np.linspace(-0.12, 0.12, len(models)) if len(models) > 1 else [0.0]
    for k, ((name, (y, p, s)), (c, _, mk)) in enumerate(zip(models, SERIES)):
        vals = [roc_auc_score(y[s == sub], p[s == sub]) for sub in subs]
        ax.scatter(vals, np.arange(len(subs)) + offsets[k], color=c, marker=mk, s=46, label=name,
                   edgecolors="white", linewidths=1.5, zorder=3)
    ax.set_yticks(range(len(subs)), subs)
    ax.set_xlim(0.3, 1.0)
    ax.invert_yaxis()
    ax.set_xlabel("AUROC on the held-out subject", color=INK_MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower left")
    _style(ax, "Per-subject AUROC (each subject unseen in training)")
    paths.append(out / "per_subject_auroc.png")
    _save(fig, paths[-1])
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=AXIS, linestyle=(0, (4, 3)), linewidth=1, label="perfectly calibrated")
    bins = np.linspace(0, 1, 11)
    for (name, (y, p, _)), (c, ls, mk) in zip(models, SERIES):
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        xs = [p[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
        ys = [y[idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
        ax.plot(xs, ys, color=c, linestyle=ls, marker=mk, markersize=6, linewidth=2, label=name,
                markeredgecolor="white", markeredgewidth=1.2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("predicted probability (bins with >= 20 events)", color=INK_MUTED, fontsize=9)
    ax.set_ylabel("observed error share", color=INK_MUTED, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    _style(ax, "Calibration, all held-out events")
    paths.append(out / "calibration.png")
    _save(fig, paths[-1])
    plt.close(fig)
    return [str(p) for p in paths]
