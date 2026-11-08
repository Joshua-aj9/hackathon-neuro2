"""Event-timeline leakage audit (README sections 4 "Data lifecycle and causality" and 8.4).

    python -m eval.check_timeline data/pilot/events.jsonl
    python -m eval.check_timeline decisions.jsonl --epoch-ms 0 600

Input: JSON lines (or a JSON list) of event-log (README 6.4) and/or decision-log (6.5) records.
Each time point may be given as `<name>_ms` (relative-monotonic ms, preferred) or `<name>_utc` (ISO 8601):

    stimulus_onset   epoch_start   epoch_end   rating_time   decision_time   revision_time

If epoch_start/epoch_end are absent they are derived from stimulus onset plus
epoch_start_ms_from_event / epoch_end_ms_from_event (record fields, else --epoch-ms).

Checks per record ("not before" = equal times are allowed):
  1. stimulus onset is not after the EEG epoch start   (no pre-stimulus information in the epoch)
  2. rating is not before the epoch ends               (explicit response cannot leak into the epoch)
  3. decision is not before the epoch ends             (decoder cannot use an unfinished epoch)
  4. revision is not before the decision               (revision follows the policy decision)
  5. a revision only exists when policy_action == "review"
  6. no other participant response falls inside the EEG epoch [epoch_start, epoch_end) or before onset:
       *_elapsed_ms                 ms since stimulus onset (e.g. P3's noticed_response_elapsed_ms)
       *_response_ms, *_time_ms     absolute times on the same monotonic ms clock as stimulus_onset_ms
     (rating/decision/revision times are covered by checks 2-4 and not repeated here)
Checks whose time points are missing are skipped and counted, never silently passed.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

POINTS = ["stimulus_onset", "epoch_start", "epoch_end", "rating_time", "decision_time", "revision_time"]

# (earlier, later, message) — violation when later < earlier
ORDER_CHECKS = [
    ("stimulus_onset", "epoch_start", "EEG epoch starts before stimulus onset"),
    ("epoch_end", "rating_time", "rating happens before the EEG epoch ends"),
    ("epoch_end", "decision_time", "decision made before the EEG epoch ends"),
    ("decision_time", "revision_time", "revision happens before the decision"),
]


def _record_id(r, i):
    return str(r.get("event_id") or r.get("step_id") or f"record {i + 1}")


def _times(r, default_epoch_ms=None):
    """Return ({point: ms}, problems). Every time in one record must use the same clock."""
    t, clocks, problems = {}, set(), []
    for name in POINTS:
        if r.get(f"{name}_ms") is not None:
            t[name] = float(r[f"{name}_ms"])
            clocks.add("monotonic_ms")
        elif r.get(f"{name}_utc") is not None:
            try:
                t[name] = datetime.fromisoformat(str(r[f"{name}_utc"])).timestamp() * 1000.0
                clocks.add("utc")
            except ValueError:
                problems.append(f"{name}_utc is not an ISO 8601 time: {r[f'{name}_utc']!r}")
    if len(clocks) > 1:
        problems.append("mixes _ms (monotonic) and _utc times in one record; cannot compare")
        return {}, problems
    if "stimulus_onset" in t:
        offsets = {"epoch_start": r.get("epoch_start_ms_from_event"), "epoch_end": r.get("epoch_end_ms_from_event")}
        if default_epoch_ms is not None:
            offsets = {k: (v if v is not None else d) for (k, v), d in zip(offsets.items(), default_epoch_ms)}
        for name, off in offsets.items():
            if name not in t and off is not None:
                t[name] = t["stimulus_onset"] + float(off)
    return t, problems


def _response_times(r, t):
    """Yield (field, absolute ms or None if not comparable) for extra participant-response fields."""
    known = {f"{p}_ms" for p in POINTS} | {"epoch_start_ms_from_event", "epoch_end_ms_from_event",
                                           "inference_latency_ms"}
    onset_is_monotonic = r.get("stimulus_onset_ms") is not None
    for k, v in r.items():
        if k in known or v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        if k.endswith("_elapsed_ms"):
            yield k, (t["stimulus_onset"] + float(v)) if "stimulus_onset" in t else None
        elif k.endswith(("_response_ms", "_time_ms")):
            yield k, float(v) if onset_is_monotonic else None      # absolute ms needs the ms clock


def check_record(r, default_epoch_ms=None) -> tuple[list[str], list[str]]:
    """Return (problems, skipped_checks) for one record."""
    t, problems = _times(r, default_epoch_ms)
    skipped = []
    has_revision = r.get("revision_text") not in (None, "") or "revision_time" in t
    for a, b, msg in ORDER_CHECKS:
        if a in t and b in t:
            if t[b] < t[a]:
                problems.append(f"{msg} ({b} is {t[a] - t[b]:.0f} ms before {a})")
        elif (b in t and a not in t) or (b == "revision_time" and has_revision):
            skipped.append(f"{a} -> {b}")    # later point (or a revision) exists but can't be ordered: say so
    if "epoch_start" in t and "epoch_end" in t and t["epoch_end"] <= t["epoch_start"]:
        problems.append("EEG epoch ends before it starts")
    for field, at in _response_times(r, t):
        if at is None or "epoch_start" not in t or "epoch_end" not in t:
            skipped.append(f"{field} vs EEG epoch")
            continue
        rel = at - t["stimulus_onset"] if "stimulus_onset" in t else float("nan")
        if "stimulus_onset" in t and at < t["stimulus_onset"]:
            problems.append(f"participant response {field} is before stimulus onset ({rel:.0f} ms)")
        elif t["epoch_start"] <= at < t["epoch_end"]:
            problems.append(f"participant response {field} falls inside the EEG epoch "
                            f"({rel:.0f} ms after onset; epoch ends at "
                            f"{t['epoch_end'] - t.get('stimulus_onset', 0):.0f} ms)")
    if has_revision and "policy_action" in r and r["policy_action"] != "review":
        problems.append(f"revision present but policy_action is {r['policy_action']!r}, not 'review'")
    return problems, skipped


def load_records(path):
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def check_timeline(records, default_epoch_ms=None) -> dict:
    out = {"n_records": len(records), "n_with_problems": 0, "problems": {}, "skipped": {}}
    for i, r in enumerate(records):
        probs, skipped = check_record(r, default_epoch_ms)
        rid = _record_id(r, i)
        if probs:
            out["problems"][rid] = probs
            out["n_with_problems"] += 1
        if skipped:
            out["skipped"][rid] = skipped
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="events.jsonl or decision log (.jsonl or .json list)")
    ap.add_argument("--epoch-ms", nargs=2, type=float, metavar=("START", "END"),
                    help="default epoch window relative to stimulus onset, e.g. 0 600")
    a = ap.parse_args()
    res = check_timeline(load_records(a.path), a.epoch_ms)
    print(f"{res['n_records']} records, {res['n_with_problems']} with timeline problems")
    for rid, probs in res["problems"].items():
        print(f"  {rid}:", *probs, sep="\n    - ")
    if res["skipped"]:
        print(f"{len(res['skipped'])} records had checks skipped for missing time fields "
              f"(e.g. {next(iter(res['skipped'].items()))})")
    raise SystemExit(1 if res["n_with_problems"] else 0)
