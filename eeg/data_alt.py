"""P2 data pipeline for BNCI2015-013 (Chavarriaga & Millan 2010, observed-cursor ErrP).

Independent of P1's loader (README section 5: same *split spec*, not necessarily the
same physical files). Only needs numpy + scipy, so it runs the same locally, on
Kaggle and on Colab.

Label semantics -- decoded from the raw event codes in the original .mat files:
    TYP 5, 10 -> cursor moved correctly   -> y = 0  ("correct")
    TYP 6, 9  -> cursor moved erroneously -> y = 1  ("error" = perceived-problem class)

WARNING: MOABB's BNCI2015_013 declares events {"Target": 1, "NonTarget": 2} while its
converter writes 1 = correct, 2 = error. So in MOABB's P300 paradigm "Target" means
CORRECT, not error. We bypass MOABB and decode the raw codes ourselves.

Preprocessing is *causal* by default (no zero-phase filtering), so an epoch never
contains information from after its window -- the same thing a live system could do.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import signal
from scipy.io import loadmat

DATASET = "BNCI2015-013"
LICENSE = "CC-BY-NC-ND-4.0 (do not redistribute raw data or derivatives)"
BASE_URLS = [
    "http://bnci-horizon-2020.eu/database/data-sets/013-2015/",
    "https://lampx.tugraz.at/~bci/database/013-2015/",
]
SUBJECTS = [1, 2, 3, 4, 5, 6]
FILES = ["s1", "s2"]
SOURCE_SFREQ_HZ = 512.0
CORRECT_CODES = (5, 10)
ERROR_CODES = (6, 9)
UNITS = "uV"
PREPROC_VERSION = "alt_v1"
MAX_CUTOFF_FRACTION_OF_OUTPUT_NYQUIST = 0.40
MIN_NYQUIST_ATTENUATION_DB = 30.0

# README section 6.6 -- shared with P1.
SPLIT_SPEC = {
    "seed": 42,
    "primary_evaluation": "leave_one_subject_out",
    "within_subject_exploration": "grouped_by_trial_or_session",
    "never_split_across": ["same_trial", "overlapping_epoch"],
    "model_selection": "training_subjects_only",
    "held_out_subjects": "never_used_for_hyperparameter_tuning",
}


def default_data_dir() -> str:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.environ.get("NEURO_DATA_DIR", os.path.join(repo, "data"))


@dataclass
class PreprocConfig:
    l_freq: float = 1.0          # Hz, causal Butterworth band-pass
    h_freq: float = 10.0         # ErrP energy is mostly 1-10 Hz (original paper)
    filter_order: int = 4
    zero_phase: bool = False     # True = offline-only filtfilt (uses future samples)
    target_sfreq: float = 64.0   # decimate 512 -> 64 Hz after the low-pass
    tmin: float = 0.0            # s relative to cursor-movement event
    tmax: float = 0.6
    car: bool = True             # common average reference
    skip_start_s: float = 2.0    # drop events inside the filter start-up transient
    channels: list | None = None  # None = all channels in file order

    def key(self) -> str:
        blob = json.dumps({**asdict(self), "v": PREPROC_VERSION}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:10]

    def n_times(self) -> int:
        return int(round((self.tmax - self.tmin) * self.target_sfreq))


@dataclass
class EpochSet:
    X: np.ndarray                # [N, C, T] float32, uV
    y: np.ndarray                # [N] int64, 1 = error
    subject: np.ndarray          # [N] int
    session: np.ndarray          # [N] str, "s1"/"s2"
    run: np.ndarray              # [N] int, run index within file
    event_id: np.ndarray         # [N] str, unique per epoch
    ch_names: list
    sfreq: float
    cfg: PreprocConfig
    notes: dict = field(default_factory=dict)

    def subset(self, mask) -> "EpochSet":
        return EpochSet(self.X[mask], self.y[mask], self.subject[mask], self.session[mask],
                        self.run[mask], self.event_id[mask], self.ch_names, self.sfreq,
                        self.cfg, self.notes)


# --------------------------------------------------------------------------- download

def download_file(subject: int, sess: str, data_dir: str | None = None) -> str:
    data_dir = data_dir or default_data_dir()
    raw_dir = os.path.join(data_dir, "raw", "bnci2015_013")
    os.makedirs(raw_dir, exist_ok=True)
    fname = f"Subject{subject:02d}_{sess}.mat"
    path = os.path.join(raw_dir, fname)
    if os.path.exists(path):
        return path
    # Reuse the original MOABB acquisition layout when this worktree already has it.
    # This avoids downloading P1's subject-1 source files a second time.
    moabb_path = os.path.join(data_dir, "raw", "MNE-bnci-data", "database",
                              "data-sets", "013-2015", fname)
    if os.path.exists(moabb_path):
        return moabb_path
    last_err = None
    for base in BASE_URLS:
        try:
            print(f"[data_alt] downloading {base}{fname}", flush=True)
            tmp = path + ".part"
            with urllib.request.urlopen(base + fname, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            os.replace(tmp, path)
            return path
        except Exception as e:  # try the mirror
            last_err = e
    raise RuntimeError(f"could not download {fname}: {last_err}")


# --------------------------------------------------------------------------- preprocessing

def _filter_sos(cfg: PreprocConfig, sfreq: float):
    return signal.butter(cfg.filter_order, [cfg.l_freq, cfg.h_freq], btype="bandpass",
                         fs=sfreq, output="sos")


def anti_alias_report(cfg: PreprocConfig, sfreq: float) -> dict:
    """Validate the continuous-time filter before decimation and report its Nyquist margin.

    The existing 1-10 Hz bandpass is also the anti-alias filter: its high corner is
    constrained well below the target Nyquist and its response there must be at least
    30 dB down. Filtering is causal; no samples after the event are used.
    """
    if sfreq <= 0 or cfg.target_sfreq <= 0:
        raise ValueError("source and target sampling rates must be positive")
    if cfg.l_freq <= 0 or cfg.h_freq <= cfg.l_freq:
        raise ValueError("bandpass frequencies must satisfy 0 < l_freq < h_freq")
    if cfg.h_freq >= sfreq / 2:
        raise ValueError(f"h_freq={cfg.h_freq:g} Hz must be below source Nyquist {sfreq / 2:g} Hz")
    output_nyquist = cfg.target_sfreq / 2
    max_cutoff = MAX_CUTOFF_FRACTION_OF_OUTPUT_NYQUIST * output_nyquist
    if cfg.h_freq > max_cutoff:
        raise ValueError(
            f"h_freq={cfg.h_freq:g} Hz is too close to output Nyquist {output_nyquist:g} Hz; "
            f"set h_freq <= {max_cutoff:g} Hz (0.40 of output Nyquist) to leave an anti-alias transition band"
        )
    sos = _filter_sos(cfg, sfreq)
    _, response = signal.sosfreqz(sos, worN=[output_nyquist], fs=sfreq)
    attenuation_db = float(20 * np.log10(max(float(np.abs(response[0])), 1e-15)))
    if attenuation_db > -MIN_NYQUIST_ATTENUATION_DB:
        raise ValueError(
            f"filter attenuates only {attenuation_db:.1f} dB at output Nyquist "
            f"({output_nyquist:g} Hz); at least {MIN_NYQUIST_ATTENUATION_DB:g} dB is required"
        )
    return {
        "source_sfreq_hz": float(sfreq),
        "source_nyquist_hz": float(sfreq / 2),
        "target_sfreq_hz": float(cfg.target_sfreq),
        "output_nyquist_hz": float(output_nyquist),
        "bandpass_h_freq_hz": float(cfg.h_freq),
        "high_cutoff_max_fraction_of_output_nyquist": MAX_CUTOFF_FRACTION_OF_OUTPUT_NYQUIST,
        "attenuation_at_output_nyquist_db": round(attenuation_db, 2),
        "minimum_attenuation_at_output_nyquist_db": -MIN_NYQUIST_ATTENUATION_DB,
        "filter_is_causal": not cfg.zero_phase,
        "status": "pass",
    }


def epoch_continuous(data_uV: np.ndarray, sfreq: float, onsets: np.ndarray,
                     cfg: PreprocConfig) -> tuple[np.ndarray, np.ndarray]:
    """Filter one continuous recording and cut event-locked epochs.

    data_uV : [C, N] continuous EEG in microvolts, channels in model order.
    onsets  : 0-based sample indices of the events.
    Returns (epochs [n, C, T] float32, kept-mask over onsets).
    Usable by P3/P4 for replay/live streams so inference sees identical preprocessing.
    """
    x = np.asarray(data_uV, dtype=np.float64)
    ratio = sfreq / cfg.target_sfreq
    if abs(ratio - round(ratio)) > 1e-9:
        raise ValueError(f"sfreq {sfreq} is not an integer multiple of {cfg.target_sfreq}")
    anti_alias_report(cfg, sfreq)
    if cfg.car:
        x = x - x.mean(axis=0, keepdims=True)
    sos = _filter_sos(cfg, sfreq)
    x = signal.sosfiltfilt(sos, x, axis=1) if cfg.zero_phase else signal.sosfilt(sos, x, axis=1)

    step = int(round(ratio))
    offs = int(round(cfg.tmin * sfreq)) + step * np.arange(cfg.n_times())

    onsets = np.asarray(onsets, dtype=np.int64)
    keep = (onsets + offs[0] >= int(cfg.skip_start_s * sfreq)) & (onsets + offs[-1] < x.shape[1])
    idx = onsets[keep][:, None] + offs[None, :]            # [n, T]
    ep = x[:, idx].transpose(1, 0, 2)                       # [n, C, T]
    return ep.astype(np.float32), keep


def _runs(mat) -> list:
    return list(np.atleast_1d(mat["run"]))


def load_subject(subject: int, cfg: PreprocConfig, data_dir: str | None = None) -> dict:
    Xs, ys, sess_l, run_l, eid_l = [], [], [], [], []
    ch_names, sfreq, n_dropped, other_codes = None, None, 0, {}
    for sess in FILES:
        mat = loadmat(download_file(subject, sess, data_dir), struct_as_record=False,
                      squeeze_me=True)
        for ri, run in enumerate(_runs(mat)):
            eeg = np.asarray(run.eeg, dtype=np.float64)
            labels = [str(l) for l in np.atleast_1d(run.header.Label)]
            if eeg.shape[0] < eeg.shape[1]:          # want [samples, channels]
                eeg = eeg.T
            names = labels[: eeg.shape[1]]
            fs = float(run.header.SampleRate)
            if ch_names is None:
                ch_names, sfreq = names, fs
            if names != ch_names or fs != sfreq:
                raise ValueError(f"subject {subject} {sess} run {ri}: channel/sfreq mismatch")

            typ = np.atleast_1d(run.header.EVENT.TYP).astype(int)
            pos = np.atleast_1d(run.header.EVENT.POS).astype(np.int64) - 1   # 1-based in file
            is_err, is_cor = np.isin(typ, ERROR_CODES), np.isin(typ, CORRECT_CODES)
            for c in np.unique(typ[~(is_err | is_cor)]):
                other_codes[int(c)] = other_codes.get(int(c), 0) + int((typ == c).sum())
            sel = is_err | is_cor
            data = eeg.T
            if cfg.channels:
                data = data[[ch_names.index(c) for c in cfg.channels]]
            ep, keep = epoch_continuous(data, fs, pos[sel], cfg)
            n_dropped += int((~keep).sum())
            ev_idx = np.flatnonzero(sel)[keep]
            Xs.append(ep)
            ys.append(is_err[sel][keep].astype(np.int64))
            sess_l += [sess] * len(ep)
            run_l += [ri] * len(ep)
            eid_l += [f"bnci013-s{subject:02d}-{sess}-r{ri:02d}-e{k:04d}" for k in ev_idx]
    return {
        "X": np.concatenate(Xs), "y": np.concatenate(ys),
        "session": np.array(sess_l), "run": np.array(run_l), "event_id": np.array(eid_l),
        "ch_names": cfg.channels or ch_names, "sfreq": cfg.target_sfreq,
        "source_sfreq": float(sfreq),
        "n_dropped_edge": n_dropped, "other_event_codes": other_codes,
    }


def load_dataset(subjects=None, cfg: PreprocConfig | None = None,
                 data_dir: str | None = None, use_cache: bool = True) -> EpochSet:
    cfg = cfg or PreprocConfig()
    # Validate even on a cache hit, so an unsafe resampling config cannot bypass the guard.
    anti_alias_report(cfg, SOURCE_SFREQ_HZ)
    data_dir = data_dir or default_data_dir()
    subjects = list(subjects or SUBJECTS)
    cache_dir = os.path.join(data_dir, "processed", "alt", cfg.key())
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, "config.json"), "w") as f:
        json.dump({**asdict(cfg), "preprocessing_version": PREPROC_VERSION}, f, indent=2)

    parts, notes = [], {}
    for s in subjects:
        cpath = os.path.join(cache_dir, f"subj{s:02d}.npz")
        if use_cache and os.path.exists(cpath):
            z = np.load(cpath, allow_pickle=False)
            d = {k: z[k] for k in z.files}
            d["ch_names"] = list(d["ch_names"])
            d["other_event_codes"] = json.loads(str(d["other_event_codes"]))
            # Older local caches predate this provenance field; BNCI2015-013 is 512 Hz.
            d.setdefault("source_sfreq", SOURCE_SFREQ_HZ)
        else:
            d = load_subject(s, cfg, data_dir)
            np.savez_compressed(cpath, **{**d, "ch_names": np.array(d["ch_names"]),
                                          "other_event_codes": json.dumps(d["other_event_codes"])})
        notes[s] = {"n_dropped_edge": int(d["n_dropped_edge"]),
                    "source_sfreq_hz": float(d["source_sfreq"]),
                    "other_event_codes": d["other_event_codes"]}
        parts.append((s, d))

    ch = parts[0][1]["ch_names"]
    if any(d["ch_names"] != ch for _, d in parts):
        raise ValueError("channel order differs between subjects")
    cat = lambda k: np.concatenate([d[k] for _, d in parts])
    return EpochSet(
        X=cat("X"), y=cat("y"),
        subject=np.concatenate([np.full(len(d["y"]), s) for s, d in parts]),
        session=cat("session"), run=cat("run"), event_id=cat("event_id"),
        ch_names=ch, sfreq=cfg.target_sfreq, cfg=cfg, notes={"per_subject": notes},
    )


# --------------------------------------------------------------------------- synthetic

def synthetic_dataset(n_subjects=6, n_per_subject=400, n_chans=64, cfg=None, seed=0) -> EpochSet:
    """SOFTWARE TEST DATA ONLY -- never report metrics on this."""
    cfg = cfg or PreprocConfig()
    T = cfg.n_times()
    rng = np.random.default_rng(seed)
    t = np.arange(T) / cfg.target_sfreq
    erp = -4 * np.exp(-((t - 0.25) / 0.05) ** 2) + 6 * np.exp(-((t - 0.35) / 0.07) ** 2)
    topo = np.exp(-((np.arange(n_chans) - n_chans // 2) / 8.0) ** 2)
    Xs, ys, subj = [], [], []
    for s in range(1, n_subjects + 1):
        y = (rng.random(n_per_subject) < 0.25).astype(np.int64)
        X = rng.normal(scale=5.0, size=(n_per_subject, n_chans, T))
        X += rng.normal(scale=2.0) * topo[None, :, None]          # subject offset
        X[y == 1] += (0.6 + 0.4 * rng.random()) * topo[:, None] * erp[None, :]
        Xs.append(X.astype(np.float32)); ys.append(y); subj.append(np.full(n_per_subject, s))
    n = n_subjects * n_per_subject
    return EpochSet(np.concatenate(Xs), np.concatenate(ys), np.concatenate(subj),
                    np.array(["s1"] * n), np.zeros(n, int),
                    np.array([f"synthetic-{i:05d}" for i in range(n)]),
                    [f"CH{i}" for i in range(n_chans)], cfg.target_sfreq, cfg,
                    {"synthetic": True})


# --------------------------------------------------------------------------- splits / audit

def loso_folds(subjects, seed: int = SPLIT_SPEC["seed"]) -> list[dict]:
    """Leave-one-subject-out; one *training* subject is held aside for early stopping,
    calibration and threshold choice. Test subject is never used for any of those."""
    subjects = sorted(int(s) for s in set(subjects))
    order = list(np.random.default_rng(seed).permutation(subjects))
    folds = []
    for test in subjects:
        val = order[(order.index(test) + 1) % len(order)]
        folds.append({"test": test, "val": int(val),
                      "train": [s for s in subjects if s not in (test, val)]})
    return folds


def label_audit(es: EpochSet, probe=("FCz", "Cz")) -> dict:
    """Class counts per subject + error-minus-correct difference wave at a fronto-central
    channel. Raises if the error class is not the minority (labels probably flipped)."""
    out = {"dataset": DATASET, "label_map": {"0": "correct (TYP 5,10)", "1": "error (TYP 6,9)"},
           "n_epochs": int(len(es.y)), "shape_CT": list(es.X.shape[1:]),
           "units": UNITS, "sfreq": es.sfreq, "per_subject": {}}
    for s in np.unique(es.subject):
        m = es.subject == s
        out["per_subject"][int(s)] = {"n": int(m.sum()), "n_error": int(es.y[m].sum()),
                                      "error_rate": round(float(es.y[m].mean()), 3)}
    rate = float(es.y.mean())
    out["error_rate_overall"] = round(rate, 3)
    ch = next((c for c in probe if c in es.ch_names), None)
    if ch is not None:
        i = es.ch_names.index(ch)
        diff = es.X[es.y == 1, i].mean(0) - es.X[es.y == 0, i].mean(0)
        t_ms = (es.cfg.tmin + np.arange(diff.size) / es.sfreq) * 1000
        out["difference_wave"] = {
            "channel": ch, "min_uV": round(float(diff.min()), 3),
            "min_at_ms": round(float(t_ms[diff.argmin()]), 1),
            "max_uV": round(float(diff.max()), 3),
            "max_at_ms": round(float(t_ms[diff.argmax()]), 1),
        }
    if not (0.05 < rate < 0.5):
        raise ValueError(f"error-class rate {rate:.3f} is not a minority -- check label mapping")
    return out
