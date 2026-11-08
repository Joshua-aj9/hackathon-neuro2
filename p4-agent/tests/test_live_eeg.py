"""Live mode without hardware: a fake source stands in for the LSL stream (SOFTWARE TEST DATA)."""
from pathlib import Path

import numpy as np
import pytest

from eeg import EEGAdapter, validate_prediction
from workflow import Workflow

CKPT = Path(__file__).resolve().parents[2] / "models" / "eeg_alt_unicorn8.pt"
live_eeg = pytest.importorskip("live_eeg")
pytestmark = pytest.mark.skipif(not CKPT.exists(), reason="8-channel model not in repo")


class FakeSource:
    """Pre-filled 20 s of synthetic 250 Hz, 8-channel EEG on an LSL-like clock."""
    name, sfreq = "fake", 250.0

    def __init__(self, seconds=20.0, scale=8.0, seed=0):
        n = int(seconds * self.sfreq)
        self.ts = 1000.0 + np.arange(n) / self.sfreq
        self.data = np.random.default_rng(seed).normal(scale=scale, size=(8, n))
        self.clock = self.ts[-1] - 1.0          # "now" = 1 s before the newest sample
        self.error = None

    def now(self):
        return self.clock

    def snapshot(self):
        return self.data.copy(), self.ts.copy()


def predictor(source):
    return live_eeg.LiveUnicornPredictor(source, str(CKPT), timeout_s=0.2)


def test_live_prediction_is_valid_and_live():
    out = predictor(FakeSource()).predict_step("step-x")
    validate_prediction(out)
    assert out["is_live"] is True and out["source"] == "eeg_alt"
    assert out["model_version"].endswith("_ch8")
    assert (out["epoch_start_ms_from_event"], out["epoch_end_ms_from_event"]) == (0, 600)


def test_onset_too_early_in_stream_is_refused():
    src = FakeSource()
    src.clock = src.ts[0] + 1.0                 # only 1 s of history before onset
    with pytest.raises(ValueError, match="need 4 s"):
        predictor(src).predict_step("step-x")


def test_no_post_onset_data_times_out():
    src = FakeSource()
    src.clock = src.ts[-1] + 5.0                # the 0.6 s after onset never arrives
    with pytest.raises(ValueError, match="No live EEG"):
        predictor(src).predict_step("step-x")


def test_artefact_epoch_abstains():
    src = FakeSource()
    onset_idx = int(np.searchsorted(src.ts, src.clock))
    # blink-like artefact on Fz only (an artefact equal on all channels would be removed by CAR)
    src.data[0, onset_idx:onset_idx + 100] += 3000.0
    out = predictor(src).predict_step("step-x")
    assert out["quality_ok"] is False and out["confidence"] == 0.0


def test_64_channel_model_is_rejected():
    with pytest.raises(ValueError, match="not an 8-channel"):
        live_eeg.LiveUnicornPredictor(FakeSource(), str(CKPT.with_name("eeg_alt.pt")))


def test_adapter_and_workflow_accept_live_prediction():
    adapter = EEGAdapter("live", live_backend=predictor(FakeSource()))
    w = Workflow("Python function", "EEG-assisted", 1, 0, 1, None, threshold=0.8)
    w.present()
    step = w.current
    out = adapter.predict_event(None, {"event_id": step["step_id"], "step_id": step["step_id"],
                                       "step_number": step["step_number"], "prompt_id": w.task})
    assert out[0]["step_id"] == step["step_id"] and out[0]["is_live"] is True
    assert w.receive(out[0], "live")
    assert w.decision["policy_action"] in ("continue", "review", "abstain")


def test_live_without_backend_still_not_implemented():
    with pytest.raises(NotImplementedError):
        EEGAdapter("live").predict_event(None, {})
