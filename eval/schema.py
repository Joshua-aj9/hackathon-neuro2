"""Validators for the frozen interface contracts (README section 6)."""

from __future__ import annotations

import math

PREDICTION_FIELDS = {
    "event_id": str,
    "source": str,
    "prob_perceived_problem": float,
    "confidence": float,
    "quality_ok": bool,
    "model_version": str,
    "epoch_start_ms_from_event": (int, float),
    "epoch_end_ms_from_event": (int, float),
    "inference_latency_ms": (int, float),
    "is_live": bool,
}

EVENT_REQUIRED = ["event_id", "participant_id", "session_id", "trial_id", "step_index", "source"]

DECISION_FIELDS = ["step_id", "prompt_id", "step_text", "predictor_source", "trigger_probability",
                   "policy_threshold", "policy_action"]
POLICY_ACTIONS = {"continue", "review", "abstain"}
NO_EEG_SOURCES = {"no_feedback", "manual_feedback"}       # control conditions: no EEG model, so no probability


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_prediction(p: dict) -> list[str]:
    """Return a list of problems (empty list = valid)."""
    errs = []
    for k, typ in PREDICTION_FIELDS.items():
        if k not in p:
            errs.append(f"missing field: {k}")
            continue
        v = p[k]
        if typ is float or typ == (int, float):
            if not _is_num(v):
                errs.append(f"{k} must be a finite number, got {v!r}")
        elif not isinstance(v, typ):
            errs.append(f"{k} must be {typ.__name__}, got {type(v).__name__}")
    for k in ("prob_perceived_problem", "confidence"):
        if _is_num(p.get(k)) and not 0.0 <= p[k] <= 1.0:
            errs.append(f"{k} must be in [0, 1], got {p[k]}")
    if _is_num(p.get("epoch_start_ms_from_event")) and _is_num(p.get("epoch_end_ms_from_event")):
        if p["epoch_end_ms_from_event"] <= p["epoch_start_ms_from_event"]:
            errs.append("epoch_end_ms_from_event must be after epoch_start_ms_from_event")
        if p["epoch_start_ms_from_event"] < 0:
            errs.append("epoch starts before the event (possible leakage of pre-stimulus info is fine, but check)")
    return errs


def validate_event(e: dict) -> list[str]:
    errs = [f"missing field: {k}" for k in EVENT_REQUIRED if k not in e]
    for k in ("api_key", "password", "token"):
        if any(k in str(key).lower() for key in e):
            errs.append(f"event log must not contain secrets ({k})")
    return errs


def validate_decision(d: dict) -> list[str]:
    """trigger_probability may be null only when there is no EEG score to report: the policy abstained,
    or the predictor is a no-EEG control (NO_EEG_SOURCES). For every other source (mock, offline_replay,
    live, ...) a continue/review decision must carry a number in [0, 1]. policy_threshold: always a number."""
    errs = [f"missing field: {k}" for k in DECISION_FIELDS if k not in d]
    for k in ("trigger_probability", "policy_threshold"):
        if k not in d:
            continue
        if k == "trigger_probability" and d[k] is None and (
                d.get("policy_action") == "abstain" or d.get("predictor_source") in NO_EEG_SOURCES):
            continue
        if not (_is_num(d[k]) and 0.0 <= d[k] <= 1.0):
            hint = (" (null is only allowed when policy_action is 'abstain' or predictor_source is one of "
                    f"{sorted(NO_EEG_SOURCES)})") if k == "trigger_probability" else ""
            errs.append(f"{k} must be a number in [0, 1]{hint}, got {d[k]!r}")
    if d.get("policy_action") not in POLICY_ACTIONS:
        errs.append(f"policy_action must be one of {sorted(POLICY_ACTIONS)}")
    return errs
