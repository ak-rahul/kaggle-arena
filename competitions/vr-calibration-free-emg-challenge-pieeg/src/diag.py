"""Sampling check: where are the mains-hum lines, in cycles per row, in every file?

If every file has its hum at the same cycles/row (e.g. 0.2 = 50 Hz at 250 rows/s) the rows are
device samples at a fixed clock (host timestamps just jitter / drop). If the hum moves with the
file's rows-per-second, rows are uniform in host time and windows should be resampled in time.
Sensors only, no labels.
"""
import numpy as np
from scipy.signal import welch

from common import EMG, load_cache

train, test, sub = load_cache()


def peaks(x, k=4):
    x = x - x.mean(0)
    f, p = welch(x, fs=1.0, nperseg=1024, axis=0)
    p = np.log(p.mean(1) + 1e-12)
    m = f > 0.12
    base = np.convolve(p, np.ones(31) / 31, mode="same")
    excess = (p - base)[m]
    idx = np.argsort(-excess)[:k]
    return [(round(float(f[m][i]), 4), round(float(excess[i]), 1)) for i in idx]


for name, D in (("train", train), ("test", test)):
    for f, d in D.groupby("file"):
        d = d.sort_values("t", kind="stable") if name == "train" else d
        t = d["t"].to_numpy()
        rps = len(d) / (t.max() - t.min()) if name == "train" else np.nan
        if name == "test":  # concatenated windows, each is short; still fine for line spectra
            x = np.vstack([g[EMG].to_numpy(float) - g[EMG].to_numpy(float).mean(0) for _, g in d.groupby("action_id")])
        else:
            x = d[EMG].to_numpy(float)
            x = x - np.convolve(x.mean(1), np.ones(25) / 25, mode="same")[:, None]  # crude drift removal
        gaps = np.diff(t)
        print(f"RESULT {name}_{f}: rows/s {rps:.1f}  dt>20ms {np.mean(gaps > 0.02):.4f}  "
              f"hum peaks (cyc/row, dB-ish) {peaks(x)}", flush=True)
