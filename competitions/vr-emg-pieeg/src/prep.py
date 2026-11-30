"""Read the Excel files once, save parquet, and print the EDA facts the modelling relies on.

Outputs (kernel /kaggle/working): train.parquet, test.parquet.
"""
import shutil
import subprocess
import sys

# Fast Excel reader. Installed with uv; if the image has no uv, bootstrap it first.
UV = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]
if UV[0] == sys.executable:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=False)
subprocess.run(UV + ["pip", "install", "--system", "-q", "--python", sys.executable, "python-calamine"], check=False)

import re
import time

import numpy as np
import pandas as pd

from common import EMG, IMU, WORK, find, INPUT

t0 = time.time()
engine = "calamine"
try:
    import python_calamine  # noqa: F401
except ImportError:
    engine = "openpyxl"


def read_all(kind):
    files = sorted(INPUT.rglob(f"{kind}_*.xlsx"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    out = []
    for f in files:
        d = pd.read_excel(f, engine=engine)
        d.insert(0, "file", int(re.findall(r"\d+", f.stem)[-1]))
        out.append(d)
    return pd.concat(out, ignore_index=True)


train, test = read_all("train"), read_all("test")
print(f"read with {engine} in {time.time()-t0:.0f}s")
for df in (train, test):
    for c in df.columns:
        if df[c].dtype == object and c not in ("label", "label_source", "gesture"):
            df[c] = pd.to_numeric(df[c], errors="ignore")
train.to_parquet(WORK / "train.parquet", index=False)
test.to_parquet(WORK / "test.parquet", index=False)
sub = pd.read_csv(find("sample_submission.csv"))

print("\n== shapes", train.shape, test.shape, "sample_submission", sub.shape, list(sub.columns))
print("train columns:", list(train.columns))
print("test columns:", list(test.columns))
print(train[["file", "t"] + EMG[:2] + IMU[:2] + ["emg_new", "imu_new", "label", "label_source"]].head(8).to_string())

print("\n== sampling")
for f in [1, 2, 3]:
    d = train[train.file == f]
    dt = np.diff(d.t.values)
    print(f"train_{f}: rows {len(d)}, duration {d.t.iloc[-1]-d.t.iloc[0]:.1f}s, "
          f"rows/s {len(d)/(d.t.iloc[-1]-d.t.iloc[0]):.1f}, median dt {np.median(dt):.5f}, "
          f"emg_new rate {d.emg_new.mean():.3f}, imu_new rate {d.imu_new.mean():.3f}")

print("\n== labels by source (rows)")
print(pd.crosstab(train.label.fillna("<NA>"), train.label_source.fillna("<NA>")))

# guided runs
g = train.label_source.eq("guided")
run_id = (train[["file", "label", "label_source"]].astype(str).agg("|".join, axis=1)
          != train[["file", "label", "label_source"]].astype(str).agg("|".join, axis=1).shift()).cumsum()
runs = (train[g].assign(run=run_id[g]).groupby("run")
        .agg(file=("file", "first"), label=("label", "first"), t0=("t", "first"), t1=("t", "last"),
             n=("t", "size")))
runs["dur"] = runs.t1 - runs.t0
print("\n== guided runs per label: count, duration quantiles (s)")
print(runs.groupby("label").dur.describe(percentiles=[.05, .5, .95]).round(2))
print("runs per file:", runs.groupby("file").size().describe().round(1).to_dict())

print("\n== test structure")
a = test.groupby(["file", "action_id"]).agg(n=("t", "size"), dur=("t", "max"))
print("actions per file:", a.groupby("file").size().to_dict())
print("rows per action:", a.n.describe().round(1).to_dict())
print("duration per action:", a.dur.describe().round(3).to_dict())
print("sample ids in test actions:", sub.iloc[:, 0].isin(test.action_id).mean(), "unique test ids", test.action_id.nunique())
print("per-action channel mean (should be ~0):", round(float(test.groupby("action_id")[EMG].mean().abs().max().max()), 4))

print("\n== EMG scale across recordings (median per-file std of ch1..8 in guided rows)")
s = train[g].groupby("file")[EMG].std().median(axis=1)
print(s.describe().round(1).to_dict())
print("test per-file:", test.groupby("file")[EMG].std().median(axis=1).round(1).to_dict())

print("\n== spectrum (EMG rows only, ch1..8 averaged, guided gestures), cycles per row")
d = train[g & train.emg_new.eq(1) & ~train.label.eq("rest")]
x = d[EMG].values[: 2 ** 17]
x = x - x.mean(0)
P = (np.abs(np.fft.rfft(x * np.hanning(len(x))[:, None], axis=0)) ** 2).mean(1)
fr = np.fft.rfftfreq(len(x))
top = np.argsort(P[fr > 0.01])[::-1][:12]
print("top peaks (cycles/row):", np.round(fr[fr > 0.01][top], 4).tolist())
print(f"RESULT prep done in {time.time()-t0:.0f}s; train {train.shape} test {test.shape} "
      f"actions {test.action_id.nunique()} recordings {train.file.nunique()}")
