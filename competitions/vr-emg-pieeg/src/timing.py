"""Where are test windows cut? Finer, label-free version of timing.py.

For train guided runs, the within-window muscle-energy profile (10 bins, each window divided by
its own mean) is computed for crops starting at offsets -0.5 .. 2.5 s after the cue. Test
windows are split by a model's PREDICTED class (rest vs gesture; no test labels exist) and per
file, and the train offset whose mean profile is closest is reported. A consistent shift for
rest and gesture crops would mean our training crops sit at a different position than the
test test windows. Sensors only.
Result: inconclusive. Gesture offsets 0.7-1.4 s fit almost equally well and files disagree.

  timing2.py NAME --pred submission_s_krr_csp.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt

from common import EMG, find, load_cache
from features import SOS

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--pred", default="submission_s_krr_csp.csv")
args = ap.parse_args()
NB, WIN = 10, 1.36

train, test, sub = load_cache()
train = train.sort_values(["file", "t"], kind="stable").reset_index(drop=True)


def env(x):
    x = x - x.mean(0)
    xf = sosfiltfilt(SOS, x, axis=0) if len(x) > 60 else x
    return np.sqrt((xf ** 2).mean(1))


def profile(e, t):
    edges = np.linspace(t[0], t[0] + WIN, NB + 1)
    p = np.array([e[(t >= a) & (t < b)].mean() if ((t >= a) & (t < b)).any() else np.nan
                  for a, b in zip(edges[:-1], edges[1:])])
    return p / np.nanmean(p)


key = train["file"].astype(str) + "|" + train["label"].astype(str) + "|" + train["label_source"].astype(str)
run = (key != key.shift()).cumsum()
g = train["label_source"].eq("guided")
offs = np.round(np.arange(-0.5, 2.51, 0.1), 2)
crop = {(k, o): [] for k in ("gesture", "rest") for o in offs}
for f, d in train.groupby("file"):
    e = env(d[EMG].to_numpy(float))  # filtered over the whole recording, then cropped
    t = d["t"].to_numpy()
    r = run.loc[d.index].to_numpy()
    lab = d["label"].to_numpy()
    for rid in np.unique(r[g.loc[d.index].to_numpy()]):
        m = r == rid
        t0, dur = t[m][0], t[m][-1] - t[m][0]
        kind = "rest" if lab[m][0] == "rest" else "gesture"
        if kind == "rest" and dur < 1.3:
            continue  # short rests: the test has none
        for o in offs:
            w = (t >= t0 + o) & (t < t0 + o + WIN)
            if w.sum() > 100 and t0 + o + WIN <= t[-1]:
                crop[(kind, o)].append(profile(e[w], t[w]))
mean = {k: np.nanmean(v, 0) for k, v in crop.items() if v}

pred = pd.read_csv(find(args.pred)).set_index("action_id")["gesture"]
tp, tf, tk = [], [], []
for a, d in test.groupby("action_id"):
    d = d.sort_values("t", kind="stable")
    # test windows are mean-centred per action; filter inside the window (edge effects are
    # similar for every bin position, train crops were filtered on the whole recording)
    tp.append(profile(env(d[EMG].to_numpy(float)), d["t"].to_numpy()))
    tf.append(int(d["file"].iloc[0]))
    tk.append("rest" if pred.loc[a] == "rest" else "gesture")
tp, tf, tk = np.array(tp), np.array(tf), np.array(tk)

# the same in-window filtering for train crops, to remove the edge-effect difference
crop_w = {(k, o): [] for k in ("gesture", "rest") for o in offs}
for f, d in train.groupby("file"):
    t = d["t"].to_numpy()
    x = d[EMG].to_numpy(float)
    r = run.loc[d.index].to_numpy()
    lab = d["label"].to_numpy()
    rng = np.random.RandomState(f)
    for rid in np.unique(r[g.loc[d.index].to_numpy()]):
        if rng.rand() > 0.35:
            continue  # subsample runs to keep the run time short
        m = r == rid
        t0, dur = t[m][0], t[m][-1] - t[m][0]
        kind = "rest" if lab[m][0] == "rest" else "gesture"
        if kind == "rest" and dur < 1.3:
            continue
        for o in offs:
            w = (t >= t0 + o) & (t < t0 + o + WIN)
            if w.sum() > 100 and t0 + o + WIN <= t[-1]:
                crop_w[(kind, o)].append(profile(env(x[w]), t[w]))
mean_w = {k: np.nanmean(v, 0) for k, v in crop_w.items() if v}


def rank(target, kind, M):
    s = sorted((float(np.nansum((M[(kind, o)] - target) ** 2)), float(o)) for o in offs if (kind, o) in M)
    return [(o, round(d, 4)) for d, o in s[:4]]


for kind in ("gesture", "rest"):
    tgt = np.nanmean(tp[tk == kind], 0)
    print(f"test predicted-{kind} profile (n={np.sum(tk == kind)}):", np.round(tgt, 3))
    print(f"RESULT {kind}: best offsets, in-window filtering {rank(tgt, kind, mean_w)}; "
          f"whole-recording filtering {rank(tgt, kind, mean)}", flush=True)
    for o in (0.0, 0.5, 1.0, 1.5, 2.0):
        if (kind, o) in mean_w:
            print(f"   train {kind} offset {o:.1f}:", np.round(mean_w[(kind, o)], 3))
    for f in np.unique(tf):
        sel = (tf == f) & (tk == kind)
        print(f"RESULT {kind} test file {f} (n={sel.sum()}): {rank(np.nanmean(tp[sel], 0), kind, mean_w)[:2]}")
