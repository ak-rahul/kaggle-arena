"""Signal quality per recording / test file, next to the final model's F1 (train only).

  audit.py NAME --run s_krr_csp

Sensors only, except the per-recording F1 (train labels) and `handedness`, which are printed as
diagnostics and never used as model inputs. Test files get the same statistics without F1.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.signal import sosfiltfilt
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from common import EMG, LABELS, find, load_cache
from features import SOS, val_windows

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--run", default="s_krr_csp")
args = ap.parse_args()
train, test, sub = load_cache()
train = train.sort_values(["file", "t"], kind="stable").reset_index(drop=True)


def stats(w):
    raw = w[EMG].to_numpy(float)
    x = raw - raw.mean(0)
    n = len(x)
    xf = sosfiltfilt(SOS, x, axis=0)
    r = np.sqrt((xf ** 2).mean(0)) + 1e-9
    P = (np.abs(np.fft.rfft(x * np.hanning(n)[:, None], axis=0)) ** 2).sum(1)
    fr = np.fft.rfftfreq(n)
    R = np.corrcoef(xf.T)
    th = [np.sqrt((p ** 2).mean()) for p in np.array_split(xf, 3)]

    def share(a, b):
        return P[(fr >= a) & (fr < b)].sum() / P.sum()

    return dict(rows=n, raw_std=np.log10(x.std() + 1e-9), filt_rms=np.log10(np.sqrt((xf ** 2).mean())),
                low_share=share(0, .08), hum50=share(.194, .206), hum60=share(.234, .246),
                top_ch=(r ** 2).max() / (r ** 2).sum(), dead_ch=float((r < .02 * r.max()).sum()),
                common=np.nanmean(R[np.triu_indices(8, 1)]), spike=np.log10((np.abs(xf) / r).max()),
                repeat=(np.diff(raw, axis=0) == 0).mean(), gap=np.diff(w["t"].to_numpy()).max(),
                edge=th[2] / th[0])


T = pd.DataFrame([dict(file=f, **stats(w)) for w, f, _, _ in val_windows(train, 7)])
E = pd.DataFrame([dict(file=d["file"].iloc[0], **stats(d.sort_values("t", kind="stable")))
                  for _, d in test.groupby("action_id")])


def per_file(D):
    g = D.groupby("file")
    out = g.median()
    out["rms_spread"] = g["filt_rms"].quantile(.9) - g["filt_rms"].quantile(.1)
    return out


A, B = per_file(T), per_file(E)
M = pd.read_csv(find(f"meta_{args.run}.csv"))
pred = np.load(find(f"oofraw_{args.run}.npy")).argmax(1)
y = M["label"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
f1 = pd.Series({f: f1_score(y[g.index], pred[g.index], average="macro") for f, g in M.groupby("file")})
hand = train.groupby("file")["handedness"].agg(
    lambda s: str(s.dropna().mode().iloc[0]) if s.notna().any() else "none")
print("TRAIN files by F1\n", A.assign(F1=f1, hand=hand).sort_values("F1").round(3).to_string())
print("TEST files\n", B.round(3).to_string())
med, mad = A.median(), (A - A.median()).abs().median() * 1.4826 + 1e-6
for f in B.index:
    z = (B.loc[f] - med) / mad
    short = int((E.loc[E["file"] == f, "rows"] < 200).sum())
    print(f"RESULT test_{f} robust z vs train files: {z[z.abs() > 2.5].round(1).to_dict()}; "
          f"windows<200 rows {short}/{int((E['file'] == f).sum())}")
rho = {c: round(float(spearmanr(A[c], f1[A.index])[0]), 2) for c in A.columns if A[c].nunique() > 3}
print("RESULT spearman(stat, F1), 28 recordings:", rho)
print("RESULT F1 by handedness:", f1.groupby(hand).agg(["mean", "count"]).round(3).to_dict("index"))
