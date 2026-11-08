"""Unicorn Hybrid Black input path for P2's 8-channel decoder (model versions ending in _ch8).

The g.tec Unicorn records 8 EEG channels (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8) at 250 Hz, in uV.
The _ch8 model was trained on those same 8 channels taken from BNCI2015-013 (512 Hz).
This module turns a continuous Unicorn recording plus event onsets into the identical
[B, 8, 38] epochs the model expects:

  1. common average reference over the 8 channels (exactly as in training)
  2. the same causal 1-10 Hz Butterworth band-pass, designed at the SOURCE rate
  3. read the filtered signal on the 64 Hz epoch grid (0-0.6 s after onset) by
     linear interpolation. 250/64 is not an integer, so plain decimation is impossible.
     The signal is band-limited to 10 Hz, so interpolation is accurate, and it touches
     at most one future source sample (4 ms) beyond the epoch window.

At 512 Hz the grid falls on whole samples, so this reproduces data_alt.epoch_continuous
exactly (checked when this module was written).

    import unicorn_alt as U, predict_alt
    epochs, keep = U.epochs_from_continuous(raw_uV_8xN, 250.0, onset_samples)
    preds = predict_alt.predict_event(epochs, U.predict_metadata(event_ids))

The decoder was trained on cursor-monitoring ErrPs from lab-grade gel electrodes.
Live Unicorn scores are a FEASIBILITY demo, not evidence of detecting code/maths errors.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

import data_alt as D  # noqa: E402

UNICORN_CHANNELS = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
UNICORN_SFREQ = 250.0
UNICORN_CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "models", "eeg_alt_unicorn8.pt")


def unicorn_config() -> D.PreprocConfig:
    """Preprocessing used to train the _ch8 model (defaults + Unicorn channel subset)."""
    return D.PreprocConfig(channels=list(UNICORN_CHANNELS))


def epochs_from_continuous(data_uV: np.ndarray, sfreq: float, onsets,
                           cfg: D.PreprocConfig | None = None) -> tuple[np.ndarray, np.ndarray]:
    """data_uV: [8, N] continuous EEG in uV, rows in UNICORN_CHANNELS order.
    onsets: event onset positions in source samples (may be fractional, e.g. from LSL
    timestamps). Returns (epochs [n, 8, T] float32, kept-mask over onsets)."""
    cfg = cfg or unicorn_config()
    x = np.asarray(data_uV, dtype=np.float64)
    n_ch = len(cfg.channels or UNICORN_CHANNELS)
    if x.ndim != 2 or x.shape[0] != n_ch:
        raise ValueError(f"expected [{n_ch}, N] continuous data, got {x.shape}")
    D.anti_alias_report(cfg, sfreq)            # same guard as P1/P2 training
    if cfg.car:
        x = x - x.mean(axis=0, keepdims=True)
    sos = D._filter_sos(cfg, sfreq)
    x = signal.sosfiltfilt(sos, x, axis=1) if cfg.zero_phase else signal.sosfilt(sos, x, axis=1)

    t = cfg.tmin + np.arange(cfg.n_times()) / cfg.target_sfreq          # seconds after onset
    onsets = np.asarray(onsets, dtype=np.float64)
    pos = onsets[:, None] + t[None, :] * sfreq                           # fractional samples
    keep = (pos[:, 0] >= cfg.skip_start_s * sfreq) & (pos[:, -1] <= x.shape[1] - 1)
    pos = pos[keep]
    i0 = np.floor(pos).astype(np.int64)
    frac = pos - i0
    i1 = np.minimum(i0 + 1, x.shape[1] - 1)
    ep = x[:, i0] * (1.0 - frac) + x[:, i1] * frac                       # [C, n, T]
    return ep.transpose(1, 0, 2).astype(np.float32), keep


def predict_metadata(event_ids=None, is_live: bool = True, checkpoint: str | None = None) -> dict:
    """Metadata dict for predict_alt.predict_event with the 8-channel checkpoint."""
    cfg = unicorn_config()
    md = {"ch_names": list(UNICORN_CHANNELS), "sfreq": cfg.target_sfreq, "units": D.UNITS,
          "preprocessing_version": D.PREPROC_VERSION, "is_live": bool(is_live),
          "checkpoint": checkpoint or UNICORN_CKPT}
    if event_ids is not None:
        md["event_ids"] = list(event_ids)
    return md
