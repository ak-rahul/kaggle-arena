"""Paired comparison of runs scored on the same evaluation windows.

  compare.py NAME --base RUN --runs RUN,RUN,...

Bootstraps the 28 recordings: the macro-F1 difference to the base run is recomputed on every
resample, so the interval reflects recording-to-recording noise. It is not corrected for the
number of configurations compared.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import LABELS, find

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--base", required=True)
ap.add_argument("--runs", required=True)
args = ap.parse_args()
M = pd.read_csv(find(f"meta_{args.base}.csv"))
y = M["label"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
files, inv = np.unique(M["file"], return_inverse=True)
rng = np.random.RandomState(0)
draws = [np.bincount(rng.randint(0, len(files), len(files)), minlength=len(files))[inv] for _ in range(1000)]


def load(r):
    assert (pd.read_csv(find(f"meta_{r}.csv")).values == M.values).all(), f"{r}: windows differ"
    return np.load(find(f"oofraw_{r}.npy")).argmax(1)


def mf(p, w=None):
    return f1_score(y, p, average="macro", sample_weight=w)


pb = load(args.base)
base = np.array([mf(pb, w) for w in draws])
print(f"RESULT base {args.base}: {mf(pb):.4f}, 95% [{np.percentile(base, 2.5):.3f}, {np.percentile(base, 97.5):.3f}]")
HUM60 = np.isin(M["file"], [10, 11, 15, 16, 22, 23, 24])  # 60 Hz share > 0.05 in audit.py
print(f"RESULT base {args.base}: 60 Hz group {f1_score(y[HUM60], pb[HUM60], average='macro'):.4f}, "
      f"others {f1_score(y[~HUM60], pb[~HUM60], average='macro'):.4f}")
for r in args.runs.split(","):
    p = load(r)
    d = np.array([mf(p, w) for w in draws]) - base
    print(f"RESULT {r}: {mf(p):.4f}, diff {mf(p) - mf(pb):+.4f}, 95% [{np.percentile(d, 2.5):+.4f}, "
          f"{np.percentile(d, 97.5):+.4f}], share of resamples better {np.mean(d > 0):.2f}; "
          f"60 Hz group {f1_score(y[HUM60], p[HUM60], average='macro'):.4f}, "
          f"others {f1_score(y[~HUM60], p[~HUM60], average='macro'):.4f}", flush=True)
