"""P1 inference wrapper implementing the README 6.2/6.3 prediction contract.

Input epochs must already have been produced by ``eeg.data_alt.epoch_continuous``
with the checkpoint's preprocessing configuration. The wrapper checks channel order,
sample rate, units, and preprocessing version instead of silently changing the data.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch

try:
    from . import models_cnn as M
except ImportError:  # supports ``import predict_cnn`` from the eeg folder
    import models_cnn as M

DEFAULT_CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "models", "eeg_cnn.pt")
_CACHE: dict = {}


def load_model(path: str | None = None, force_reload: bool = False) -> dict:
    path = os.path.abspath(path or os.environ.get("EEG_CNN_CKPT", DEFAULT_CKPT))
    if force_reload or _CACHE.get("path") != path:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if ckpt.get("format") != "neural-critic/eeg_cnn/v1":
            raise ValueError("checkpoint is not a supported EEGNet P1 model")
        net = M.EEGNet(**ckpt["arch"])
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        _CACHE.clear()
        _CACHE.update(path=path, ckpt=ckpt, net=net,
                      standardiser=M.Standardiser.from_state(ckpt["standardiser"]))
    return _CACHE["ckpt"]


def _validate(eeg: np.ndarray, metadata: dict, expected: dict) -> None:
    if not isinstance(eeg, np.ndarray) or eeg.ndim != 3:
        raise ValueError(f"eeg must be a numpy array [B,C,T], got {getattr(eeg, 'shape', type(eeg))}")
    _, channels, times = eeg.shape
    if list(metadata.get("ch_names", [])) != list(expected["ch_names"]):
        raise ValueError("metadata['ch_names'] must match checkpoint channel order exactly")
    if channels != len(expected["ch_names"]) or times != expected["n_times"]:
        raise ValueError(f"expected [B,{len(expected['ch_names'])},{expected['n_times']}], got {eeg.shape}")
    for key in ("sfreq", "units", "preprocessing_version"):
        if metadata.get(key) != expected[key]:
            raise ValueError(f"metadata[{key!r}]={metadata.get(key)!r}; expected {expected[key]!r}")
    ids = metadata.get("event_ids")
    if ids is not None and len(ids) != len(eeg):
        raise ValueError("len(metadata['event_ids']) must equal the batch size")


def predict_event(eeg: np.ndarray, metadata: dict) -> list[dict]:
    """Return one canonical prediction object per event epoch."""
    ckpt = load_model(metadata.get("checkpoint"))
    expected = ckpt["input"]
    _validate(eeg, metadata, expected)
    start = time.perf_counter()
    x = _CACHE["standardiser"].transform(np.asarray(eeg, dtype=np.float32))
    finite = np.isfinite(x).all(axis=(1, 2))
    safe = np.where(np.isfinite(x), x, 0.0).astype(np.float32)
    quality = finite & (np.abs(safe).max(axis=(1, 2)) <= ckpt["quality"]["max_abs_z"])
    with torch.no_grad():
        logits = []
        for offset in range(0, len(safe), 512):
            batch = torch.from_numpy(np.ascontiguousarray(safe[offset:offset + 512]))
            logits.append(_CACHE["net"](batch).numpy())
    score = np.concatenate(logits) if logits else np.empty(0, dtype=np.float32)
    platt = ckpt["platt"]
    z = np.clip(platt["a"] * score.astype(np.float64) + platt["b"], -50, 50)
    prob = 1.0 / (1.0 + np.exp(-z))
    latency = (time.perf_counter() - start) * 1000 / max(len(safe), 1)
    ids = metadata.get("event_ids") or [f"epoch-{i:04d}" for i in range(len(safe))]
    return [{
        "event_id": str(ids[i]), "source": "eeg_cnn",
        "prob_perceived_problem": round(float(prob[i]), 6),
        "confidence": round(float(2 * abs(prob[i] - 0.5)), 6) if quality[i] else 0.0,
        "quality_ok": bool(quality[i]), "model_version": ckpt["model_version"],
        "epoch_start_ms_from_event": int(round(expected["tmin_s"] * 1000)),
        "epoch_end_ms_from_event": int(round(expected["tmax_s"] * 1000)),
        "inference_latency_ms": round(latency, 4),
        "is_live": bool(metadata.get("is_live", False)),
    } for i in range(len(safe))]


def model_metadata() -> dict:
    """Return required input metadata (caller adds event_ids and is_live as needed)."""
    inp = load_model()["input"]
    return {key: inp[key] for key in ("ch_names", "sfreq", "units", "preprocessing_version")}
