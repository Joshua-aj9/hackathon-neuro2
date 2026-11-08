"""Fake Unicorn LSL stream for rehearsing the live demo without the headset.

    python p4-agent/fake_unicorn_lsl.py            # 250 Hz, 17 channels like the Unicorn LSL app
    python p4-agent/fake_unicorn_lsl.py --labels   # also publish EEG channel labels

Publishes type "EEG", name "FakeUnicorn": 8 EEG channels (Fz, C3, Cz, C4, Pz, PO7, Oz, PO8,
in uV) followed by 9 auxiliary channels (accelerometer, gyroscope, battery, counter,
validation) filled with placeholders. The EEG is SYNTHETIC noise plus a 10 Hz rhythm, with
an optional blink every few seconds. Its predictions mean nothing; it only tests the plumbing.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

EEG = ["Fz", "C3", "Cz", "C4", "Pz", "PO7", "Oz", "PO8"]
AUX = ["AccX", "AccY", "AccZ", "GyrX", "GyrY", "GyrZ", "Battery", "Counter", "Validation"]


def main(argv=None):
    import pylsl
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--sfreq", type=float, default=250.0)
    p.add_argument("--name", default="FakeUnicorn")
    p.add_argument("--labels", action="store_true", help="publish channel labels in the stream info")
    p.add_argument("--blink-every", type=float, default=7.0, help="seconds between blinks (0 = none)")
    p.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = run until Ctrl+C)")
    a = p.parse_args(argv)

    info = pylsl.StreamInfo(a.name, "EEG", len(EEG) + len(AUX), a.sfreq, "float32", "fake-unicorn-0")
    if a.labels:
        chans = info.desc().append_child("channels")
        for lab in EEG + AUX:
            ch = chans.append_child("channel")
            ch.append_child_value("label", lab)
            ch.append_child_value("unit", "microvolts" if lab in EEG else "")
    outlet = pylsl.StreamOutlet(info, chunk_size=10)
    rng = np.random.default_rng(0)
    print(f"[fake_unicorn] streaming {a.name!r} type EEG at {a.sfreq:g} Hz (SYNTHETIC) -- Ctrl+C to stop",
          flush=True)

    n, t0, chunk = 0, pylsl.local_clock(), int(a.sfreq / 25)       # 40 ms chunks
    while not a.seconds or n < a.seconds * a.sfreq:
        k = np.arange(n, n + chunk)
        t = k / a.sfreq
        x = rng.normal(scale=8.0, size=(chunk, len(EEG)))                       # broadband noise
        x += np.cumsum(rng.normal(scale=0.6, size=(chunk, len(EEG))), axis=0)   # slow drift
        x[:, EEG.index("Oz")] += 12 * np.sin(2 * np.pi * 10 * t)                # alpha at Oz
        x[:, EEG.index("PO7")] += 8 * np.sin(2 * np.pi * 10 * t)
        x[:, EEG.index("PO8")] += 8 * np.sin(2 * np.pi * 10 * t)
        if a.blink_every:
            phase = (t % a.blink_every)
            blink = 150 * np.exp(-((phase - 0.3) / 0.08) ** 2)                  # frontal blink
            x[:, EEG.index("Fz")] += blink
            x[:, EEG.index("C3")] += 0.3 * blink
            x[:, EEG.index("C4")] += 0.3 * blink
        aux = np.zeros((chunk, len(AUX)))
        aux[:, AUX.index("AccZ")] = 1.0
        aux[:, AUX.index("Battery")] = 100.0
        aux[:, AUX.index("Counter")] = k
        aux[:, AUX.index("Validation")] = 1.0
        outlet.push_chunk(np.hstack([x, aux]).astype(np.float32).tolist())
        n += chunk
        sleep = t0 + n / a.sfreq - pylsl.local_clock()
        if sleep > 0:
            time.sleep(sleep)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
