"""README 6.2/6.3 prediction adapter.

Live mode needs a backend (live_eeg.LiveUnicornPredictor: LSL stream -> 8-channel P2
decoder). Without one it raises NotImplementedError, as before.
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

PREDICTION_FIELDS = {
    "event_id", "source", "prob_perceived_problem", "confidence", "quality_ok",
    "model_version", "epoch_start_ms_from_event", "epoch_end_ms_from_event",
    "inference_latency_ms", "is_live",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def number(value, name, low=0, high=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    if value < low or (high is not None and value > high):
        raise ValueError(f"{name} is out of range.")
    return value


def validate_prediction(record):
    if not isinstance(record, dict) or not PREDICTION_FIELDS <= record.keys():
        raise ValueError("Prediction must contain every README 6.2 field.")
    for key in ("event_id", "source", "model_version"):
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"{key} must be a nonempty string.")
    for key in ("quality_ok", "is_live"):
        if type(record[key]) is not bool:
            raise ValueError(f"{key} must be boolean.")
    for key in ("prob_perceived_problem", "confidence"):
        number(record[key], key, high=1)
    start = number(record["epoch_start_ms_from_event"], "epoch_start_ms_from_event")
    end = number(record["epoch_end_ms_from_event"], "epoch_end_ms_from_event")
    if end <= start:
        raise ValueError("Epoch end must be after epoch start.")
    number(record["inference_latency_ms"], "inference_latency_ms")
    return record


class EEGAdapter:
    def __init__(self, mode="mock", records=None, replay_path=None, live_backend=None):
        if mode not in ("mock", "offline_replay", "live"):
            raise ValueError("Unknown predictor mode.")
        self.mode = mode
        self.records = list(records) if records is not None else None
        self.replay_path = Path(replay_path) if replay_path else None
        self.live_backend = live_backend      # object with predict_step(event_id) -> 6.2 dict
        self.bindings = {}

    @classmethod
    def from_jsonl(cls, content):
        records = [json.loads(line) for line in content.splitlines() if line.strip()]
        for record in records:
            validate_prediction(record)
        ids = [r["event_id"] for r in records]
        if len(ids) != len(set(ids)):
            raise ValueError("Replay contains duplicate event IDs.")
        return cls("offline_replay", records=records)

    def predict_event(self, eeg, metadata):
        """One 6.2 dict per epoch; eeg is [B,C,T] float32 or None for mock/replay.

        metadata is one {step_id, step_number, event_id} mapping or contains an
        `events` list of those mappings. Replay row N explicitly maps to step N.
        Extra step_id binds the response to its current display checkpoint.
        """
        if self.mode == "live" and self.live_backend is None:
            raise NotImplementedError("Live predictor awaits validated hardware/input and synchronisation.")
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a dictionary.")
        events = metadata.get("events", [metadata])
        if not isinstance(events, list) or not events:
            raise ValueError("metadata.events must be a nonempty list.")
        if eeg is not None:
            if getattr(eeg, "ndim", None) != 3 or str(getattr(eeg, "dtype", "")) != "float32":
                raise ValueError("Expected EEG float32 [B,C,T]; no implicit reshaping.")
            if eeg.shape[0] != len(events):
                raise ValueError("One metadata event is required per EEG epoch.")
        if self.mode == "offline_replay" and self.records is None:
            if self.replay_path is None:
                raise ValueError("Choose a replay JSONL file.")
            self.records = self.from_jsonl(self.replay_path.read_text(encoding="utf-8")).records
        outputs = []
        for meta in events:
            if not isinstance(meta, dict):
                raise ValueError("Each event metadata entry must be a dictionary.")
            step_id, step_number = meta.get("step_id"), meta.get("step_number")
            if not isinstance(step_id, str) or not step_id or type(step_number) is not int or step_number < 1:
                raise ValueError("Supply step_id and a positive integer step_number.")
            if self.mode == "live":
                # backend reads the stream itself; onset = now (just after the step is shown)
                record = dict(self.live_backend.predict_step(meta.get("event_id", step_id)))
                if record.get("is_live") is not True:
                    raise ValueError("Live backend returned a non-live prediction.")
                record["step_id"] = step_id
            elif self.mode == "mock":
                record = {"event_id": meta.get("event_id", step_id), "source": "mock",
                          "prob_perceived_problem": (0.10, 0.91, 0.35)[(step_number - 1) % 3],
                          "confidence": 0.90, "quality_ok": True, "model_version": "synthetic-demo-v1",
                          "epoch_start_ms_from_event": 0, "epoch_end_ms_from_event": 600,
                          "inference_latency_ms": 0, "is_live": False, "step_id": step_id}
            else:
                if step_number > len(self.records):
                    raise ValueError(f"Replay has no prediction for step {step_number}.")
                raw = validate_prediction(self.records[step_number - 1])
                bound = self.bindings.get(raw["event_id"])
                if bound is not None and bound != step_id:
                    raise ValueError("Replay event is already bound to another step.")
                self.bindings[raw["event_id"]] = step_id
                record = {k: raw[k] for k in PREDICTION_FIELDS}
                record.update(source="offline_replay", is_live=False, step_id=step_id,
                              original_source=raw["source"], recorded_is_live=raw["is_live"])
            outputs.append(dict(validate_prediction(record)))
        return outputs
