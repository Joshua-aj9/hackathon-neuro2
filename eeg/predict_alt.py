"""P2 inference wrapper implementing the shared contract (README sections 6.2 / 6.3).

    from eeg.predict_alt import predict_event        # or: import predict_alt
    preds = predict_event(eeg, metadata)

eeg      : float32 [B, C, T] epochs, already preprocessed with data_alt.epoch_continuous
           (same preprocessing_version as the checkpoint), time-locked to the event.
metadata : must contain ch_names (exact order), sfreq, units, preprocessing_version.
           Optional: event_ids (list[str], len B), is_live (bool, default False).
           For checkpoints trained with Euclidean alignment ("alignment": "ea"):
           alignment_whitener = alignment_whitener(<that user's unlabelled epochs>).
Incompatible inputs raise ValueError -- nothing is silently reshaped or resampled.
"""
from __future__ import annotations

import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import models_alt as M  # noqa: E402

DEFAULT_CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "models", "eeg_alt.pt")
_CACHE: dict = {}


def load_model(path: str | None = None, force_reload: bool = False) -> dict:
    if path is None and _CACHE and not force_reload:
        return _CACHE["ckpt"]                    # keep whichever checkpoint was loaded
    path = os.path.abspath(path or os.environ.get("EEG_ALT_CKPT", DEFAULT_CKPT))
    if force_reload or _CACHE.get("path") != path:
        ck = torch.load(path, map_location="cpu", weights_only=False)  # our own checkpoint
        if ck["model_type"] in ("tcn", "tcn_ens"):
            nets = []
            for sd in (ck["state_dicts"] if ck["model_type"] == "tcn_ens" else [ck["state_dict"]]):
                net = M.ErrPTCN(**ck["arch"])
                net.load_state_dict(sd)
                nets.append(net.eval())
            score = lambda x: np.mean([n(torch.from_numpy(x)).detach().numpy()  # noqa: E731
                                       for n in nets], axis=0)
        else:
            clf = pickle.loads(ck["sklearn_pickle"])
            score = (lambda x: clf.decision_function(x.reshape(len(x), -1))) \
                if ck["model_type"].startswith("lda") else \
                (lambda x: clf.decision_function(x.astype(np.float64)))
        _CACHE.update(path=path, ckpt=ck, score=score,
                      std=M.Standardiser.from_state(ck["standardiser"]),
                      cal=M.PlattCalibrator.from_state(ck["platt"]))
    return _CACHE["ckpt"]


def _validate(eeg, metadata, inp):
    if not isinstance(eeg, np.ndarray) or eeg.ndim != 3:
        raise ValueError(f"eeg must be a 3-D numpy array [B,C,T], got {getattr(eeg, 'shape', type(eeg))}")
    B, C, T = eeg.shape
    if list(metadata.get("ch_names", [])) != list(inp["ch_names"]):
        raise ValueError("metadata['ch_names'] must match the checkpoint channel order exactly")
    if C != len(inp["ch_names"]) or T != inp["n_times"]:
        raise ValueError(f"expected [B,{len(inp['ch_names'])},{inp['n_times']}], got {eeg.shape}")
    for k in ("sfreq", "units", "preprocessing_version"):
        if metadata.get(k) != inp[k]:
            raise ValueError(f"metadata['{k}']={metadata.get(k)!r}, checkpoint expects {inp[k]!r}")
    ids = metadata.get("event_ids")
    if ids is not None and len(ids) != B:
        raise ValueError("len(event_ids) must equal batch size")


def alignment_whitener(epochs: np.ndarray) -> np.ndarray:
    """Per-user Euclidean-alignment matrix from that user's UNLABELLED preprocessed epochs
    [N, C, T] (e.g. a short calibration recording). Labels are not needed."""
    return M.euclidean_whitener(epochs)


def _aligned(eeg, metadata, ck):
    if ck.get("alignment") != "ea":
        return np.asarray(eeg, np.float32)
    W = metadata.get("alignment_whitener")
    C = len(ck["input"]["ch_names"])
    if W is None:
        raise ValueError("this checkpoint uses Euclidean alignment: pass "
                         "metadata['alignment_whitener'] = alignment_whitener(<user's epochs>)")
    W = np.asarray(W, np.float32)
    if W.shape != (C, C) or not np.isfinite(W).all():
        raise ValueError(f"alignment_whitener must be a finite [{C},{C}] matrix, got {W.shape}")
    return M.apply_whitener(W, eeg)


def predict_event(eeg: np.ndarray, metadata: dict) -> list[dict]:
    """One prediction dict per epoch; never needs raw event labels."""
    ck = load_model(metadata.get("checkpoint"))
    inp = ck["input"]
    _validate(eeg, metadata, inp)
    t0 = time.perf_counter()
    x = _CACHE["std"].transform(_aligned(eeg, metadata, ck))
    finite = np.isfinite(x).all(axis=(1, 2))
    x_safe = np.where(np.isfinite(x), x, 0.0).astype(np.float32)
    quality = finite & (np.abs(x_safe).max(axis=(1, 2)) <= ck["quality"]["max_abs_z"])
    with torch.no_grad():
        prob = _CACHE["cal"].predict(_CACHE["score"](x_safe))
    lat = (time.perf_counter() - t0) * 1000 / len(x)
    ids = metadata.get("event_ids") or [f"epoch-{i:04d}" for i in range(len(x))]
    is_live = bool(metadata.get("is_live", False))
    return [{
        "event_id": str(ids[i]),
        "source": "eeg_alt",
        "prob_perceived_problem": round(float(prob[i]), 4),
        "confidence": round(float(2 * abs(prob[i] - 0.5)), 4) if quality[i] else 0.0,
        "quality_ok": bool(quality[i]),
        "model_version": ck["model_version"],
        "epoch_start_ms_from_event": int(round(inp["tmin_s"] * 1000)),
        "epoch_end_ms_from_event": int(round(inp["tmax_s"] * 1000)),
        "inference_latency_ms": round(lat, 3),
        "is_live": is_live,
    } for i in range(len(x))]


def model_metadata() -> dict:
    """The metadata a caller must pass (minus event_ids / is_live)."""
    inp = load_model()["input"]
    return {k: inp[k] for k in ("ch_names", "sfreq", "units", "preprocessing_version")}
