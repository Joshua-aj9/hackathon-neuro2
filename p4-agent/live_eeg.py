"""Live EEG for the P4 demo: Unicorn (or any 8-channel EEG) over Lab Streaming Layer.

    LSL stream ──> LSLSource (background ring buffer) ──> LiveUnicornPredictor
       ──> eeg/unicorn_alt.py (CAR, causal 1-10 Hz, 64 Hz grid, 0-0.6 s epoch)
       ──> eeg/predict_alt.predict_event (8-channel P2 model, is_live=True)
       ──> README 6.2 prediction ──> P4 workflow policy

At each step the app calls predict_event right after it shows the step. The predictor
takes that moment (LSL clock) as the onset, waits until the stream holds 0.6 s after it,
cuts the epoch from a long causal-filter history, and scores it. No raw EEG is written
to disk.

LIMITS, shown in the UI: the onset is server presentation time, not physical screen
onset (browser render delay adds jitter). The model was trained on observed-cursor ErrPs
from a 64-channel gel system (8-channel subset). Live scores are a FEASIBILITY demo, not
evidence of detecting errors in code or maths.

Requires `pip install pylsl` (see requirements-live.txt) and a running stream, e.g. the
g.tec Unicorn LSL app or `python p4-agent/fake_unicorn_lsl.py` for rehearsal.
"""
from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "eeg"))

import predict_alt  # noqa: E402
import unicorn_alt as U  # noqa: E402

DEFAULT_CKPT = os.path.join(REPO, "models", "eeg_alt_unicorn8.pt")


class LSLSource:
    """Pulls an LSL EEG stream into a ring buffer on a background thread.

    eeg_indices: which stream channels are the 8 EEG channels, in UNICORN_CHANNELS order.
    The Unicorn LSL stream carries 8 EEG channels first (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8),
    then accelerometer/gyro/battery/counter. If the stream has channel labels, they are
    used to find the EEG channels by name instead.
    """

    def __init__(self, stream_type: str = "EEG", name: str | None = None,
                 eeg_indices=None, buffer_s: float = 30.0, resolve_timeout: float = 5.0):
        import pylsl
        self._lsl = pylsl
        prop, value = ("name", name) if name else ("type", stream_type)
        found = pylsl.resolve_byprop(prop, value, timeout=resolve_timeout)
        if not found:
            raise RuntimeError(f"No LSL stream with {prop}={value!r} found within {resolve_timeout:g} s.")
        info = found[0]
        self.name, self.sfreq = info.name(), float(info.nominal_srate())
        if self.sfreq <= 0:
            raise RuntimeError("LSL stream has an irregular sampling rate; EEG needs a fixed rate.")
        self.inlet = pylsl.StreamInlet(info, max_buflen=int(buffer_s) + 1,
                                       processing_flags=pylsl.proc_clocksync | pylsl.proc_dejitter)
        self.labels = self._labels(self.inlet.info())
        self.idx = self._eeg_indices(eeg_indices, info.channel_count())
        self.n_max = int(buffer_s * self.sfreq)
        self._data = np.zeros((len(self.idx), 0), np.float64)
        self._ts = np.zeros(0, np.float64)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.error = None
        self._thread = threading.Thread(target=self._pull, daemon=True, name="lsl-eeg")
        self._thread.start()

    @staticmethod
    def _labels(info) -> list:
        labels, ch = [], info.desc().child("channels").child("channel")
        while not ch.empty():
            labels.append(ch.child_value("label"))
            ch = ch.next_sibling()
        return labels

    def _eeg_indices(self, eeg_indices, n_channels) -> list:
        if eeg_indices is not None:
            idx = [int(i) for i in eeg_indices]
        elif self.labels and all(c in self.labels for c in U.UNICORN_CHANNELS):
            idx = [self.labels.index(c) for c in U.UNICORN_CHANNELS]
        else:
            idx = list(range(len(U.UNICORN_CHANNELS)))     # Unicorn LSL layout: EEG first
        if len(idx) != len(U.UNICORN_CHANNELS) or max(idx) >= n_channels:
            raise RuntimeError(f"need {len(U.UNICORN_CHANNELS)} EEG channel indices within "
                               f"{n_channels} stream channels, got {idx}")
        return idx

    def _pull(self):
        try:
            while not self._stop.is_set():
                chunk, ts = self.inlet.pull_chunk(timeout=0.2, max_samples=1024)
                if not ts:
                    continue
                x = np.asarray(chunk, np.float64)[:, self.idx].T
                with self._lock:
                    self._data = np.concatenate([self._data, x], axis=1)[:, -self.n_max:]
                    self._ts = np.concatenate([self._ts, np.asarray(ts)])[-self.n_max:]
        except Exception as exc:        # surfaced to the UI by LiveUnicornPredictor
            self.error = f"LSL stream stopped: {exc}"

    def now(self) -> float:
        return self._lsl.local_clock()

    def snapshot(self):
        with self._lock:
            return self._data.copy(), self._ts.copy()

    def close(self):
        self._stop.set()


class LiveUnicornPredictor:
    """Turns 'a step was just shown' into a README 6.2 prediction from live EEG."""

    def __init__(self, source, checkpoint: str = DEFAULT_CKPT, history_s: float = 10.0,
                 min_history_s: float = 4.0, display_latency_s: float = 0.0,
                 timeout_s: float = 3.0):
        if not os.path.exists(checkpoint):
            raise FileNotFoundError(f"8-channel checkpoint not found: {checkpoint}")
        ck = predict_alt.load_model(checkpoint, force_reload=True)
        if list(ck["input"]["ch_names"]) != U.UNICORN_CHANNELS:
            raise ValueError(f"{checkpoint} is not an 8-channel Unicorn model "
                             f"(channels {ck['input']['ch_names'][:5]}...)")
        self.source, self.checkpoint, self.model_version = source, checkpoint, ck["model_version"]
        self.cfg = U.unicorn_config()
        self.history_s, self.min_history_s = history_s, min_history_s
        self.display_latency_s, self.timeout_s = display_latency_s, timeout_s

    def predict_step(self, event_id: str, onset: float | None = None) -> dict:
        """Blocks until 0.6 s of post-onset EEG has arrived (about 0.6-1 s), then scores it."""
        onset = (self.source.now() if onset is None else onset) + self.display_latency_s
        need = onset + self.cfg.tmax + 1.0 / self.source.sfreq
        deadline = time.monotonic() + self.cfg.tmax + self.timeout_s
        while True:
            if getattr(self.source, "error", None):
                raise ValueError(self.source.error)
            data, ts = self.source.snapshot()
            if ts.size and ts[-1] >= need:
                break
            if time.monotonic() > deadline:
                raise ValueError("No live EEG arrived for this step (check the headset/LSL stream).")
            time.sleep(0.02)
        keep = ts >= onset - self.history_s
        data, ts = data[:, keep], ts[keep]
        if onset - ts[0] < self.min_history_s:
            raise ValueError(f"Only {onset - ts[0]:.1f} s of EEG before this step; need "
                             f"{self.min_history_s:g} s for the filter to settle. Try again shortly.")
        # onset as a fractional sample position on the (dejittered, regular) timestamps
        pos = float(np.interp(onset, ts, np.arange(ts.size)))
        epochs, kept = U.epochs_from_continuous(data, self.source.sfreq, np.array([pos]), self.cfg)
        if not kept[0]:
            raise ValueError("Could not cut a full epoch for this step.")
        out = predict_alt.predict_event(epochs, U.predict_metadata([event_id], is_live=True,
                                                                   checkpoint=self.checkpoint))[0]
        out["live_onset_lsl"] = round(onset, 4)
        out["live_stream"] = getattr(self.source, "name", "unknown")
        return out
