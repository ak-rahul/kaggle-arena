# Frozen, self-contained script that produced submission_best_bias.csv (public LB 0.69066).
# Kept only so that submission can be reproduced; train.py has moved on since.
# Declared batch statistics: per-file z-scoring and per-file covariance re-centring.
#   uv run python kaggle_run.py push best_bias.py --after prep -- best_bias
import sys
sys.argv = ['train.py'] + ['best_bias', '--session-norm', '--riemann', '--views', 'more', '--g-off', '0.6,0.8,1.0,1.2', '--r-off', '0,0.15', '--models', 'svm,lgb', '--svm-c', '10', '--bias']
# ---- common.py ----
"""Shared paths and loading. Works on Kaggle (inputs under /kaggle/input) and locally."""
from pathlib import Path

import numpy as np
import pandas as pd

ON_KAGGLE = Path("/kaggle/input").exists()
INPUT = Path("/kaggle/input") if ON_KAGGLE else Path(__file__).resolve().parents[1] / "data"
WORK = Path("/kaggle/working") if ON_KAGGLE else INPUT / "work"
WORK.mkdir(parents=True, exist_ok=True)

EMG = [f"ch{i}" for i in range(1, 9)]
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
LABELS = ["rest", "fist", "open", "point", "pinch", "thumb-up"]
SEED = 42


def find(name):
    """First file called `name` anywhere under the inputs."""
    return next(INPUT.rglob(name))


def load_cache():
    """Parquet tables written by prep.py (attached as a kernel source)."""
    return (pd.read_parquet(find("train.parquet")), pd.read_parquet(find("test.parquet")),
            pd.read_csv(find("sample_submission.csv")))


# ---- features.py ----
"""Window extraction and per-window features. Every feature uses only the window itself,
so the same code runs live on the device (one 1.4 s window in, one feature vector out)."""
import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, tf2sos



FS = 250.0          # inferred device clock (hum peaks at 0.2 / 0.24 cycles per row)
WIN_S = 1.4


def _filters(fs):
    sos = [butter(4, [20, min(110, fs / 2 - 5)], btype="bandpass", fs=fs, output="sos")]
    for f0 in (50, 60, 100):
        if f0 < fs / 2 - 2:
            sos.append(tf2sos(*iirnotch(f0, 30, fs)))
    bands = [butter(4, b, btype="bandpass", fs=fs, output="sos") for b in ((20, 45), (45, 75), (75, 110))]
    return np.vstack(sos), bands


SOS, BANDS = _filters(FS)


def emg_matrix(w):
    """EMG samples of one window (rows where a fresh EMG sample arrived), centred."""
    x = w[EMG].to_numpy(float)
    if "emg_new" in w and w["emg_new"].sum() > 32:
        x = x[w["emg_new"].to_numpy() == 1]
    return x - x.mean(0)


def imu_matrix(w):
    x = w[IMU].to_numpy(float)
    if "imu_new" in w and w["imu_new"].sum() > 8:
        x = x[w["imu_new"].to_numpy() == 1]
    return x - x.mean(0)


def _logm_spd(c):
    v, u = np.linalg.eigh(c)
    return (u * np.log(np.maximum(v, 1e-8))) @ u.T


def _cov(x):
    C = (x.T @ x) / len(x)
    return C / np.trace(C) + 1e-6 * np.eye(8)


def window_cov(w):
    """Trace-normalised 8x8 covariance of the filtered EMG window (for session alignment)."""
    x = emg_matrix(w)
    xf = sosfiltfilt(SOS, x, axis=0) if len(x) > 60 else x
    return _cov(xf)


def window_covs(w):
    """Covariance views for alignment: full band, three sub-bands, first and second half."""
    x = emg_matrix(w)
    ok = len(x) > 60
    xf = sosfiltfilt(SOS, x, axis=0) if ok else x
    views = [_cov(xf)]
    for sos in BANDS:
        views.append(_cov(sosfiltfilt(sos, x, axis=0) if ok else x))
    h = len(xf) // 2
    views += [_cov(xf[:h]), _cov(xf[h:])]
    views += [_cov(p) for p in np.array_split(xf, 3)]   # views 6-8: thirds
    return np.stack(views)


def _powm(c, p):
    v, u = np.linalg.eigh(c)
    return (u * np.maximum(v, 1e-10) ** p) @ u.T


def aligned_tangent(covs, groups):
    """Riemannian re-centring: whiten each covariance by its group's log-Euclidean mean,
    then take the matrix log. Groups are recordings / test files (no labels used)."""
    out = np.zeros((len(covs), 36))
    iu = np.triu_indices(8)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
    for gval in np.unique(groups):
        m = groups == gval
        L = np.mean([_logm_spd(c) for c in covs[m]], axis=0)
        v, u = np.linalg.eigh(L)
        isq = (u * np.exp(-0.5 * v)) @ u.T          # mean^(-1/2)
        for i in np.where(m)[0]:
            out[i] = _logm_spd(isq @ covs[i] @ isq)[iu] * scale
    return out


def window_features(w):
    x = emg_matrix(w)
    xf = sosfiltfilt(SOS, x, axis=0) if len(x) > 60 else x
    n = len(xf)
    rms = np.sqrt((xf ** 2).mean(0)) + 1e-6
    tot = np.sqrt((rms ** 2).sum())
    f = {}
    # amplitude pattern, scale-free (divides out per-person gain)
    for i, c in enumerate(EMG):
        f[f"rel_rms_{c}"] = rms[i] / tot
        f[f"log_rms_{c}"] = np.log(rms[i])
    f["log_total_rms"] = np.log(tot)
    d = np.diff(xf, axis=0)
    for i, c in enumerate(EMG):
        f[f"wl_{c}"] = np.abs(d[:, i]).mean() / rms[i]                       # waveform length / rms
        f[f"zc_{c}"] = (np.diff(np.sign(xf[:, i])) != 0).mean()               # zero crossings
        f[f"ssc_{c}"] = (np.diff(np.sign(d[:, i])) != 0).mean()               # slope sign changes
        k = ((xf[:, i] - xf[:, i].mean()) ** 4).mean() / (rms[i] ** 4)
        f[f"kurt_{c}"] = np.log(k)
    # band energy shares
    for b, sos in enumerate(BANDS):
        xb = sosfiltfilt(sos, x, axis=0) if len(x) > 60 else x
        e = (xb ** 2).mean(0) + 1e-9
        for i, c in enumerate(EMG):
            f[f"band{b}_{c}"] = e[i] / (rms[i] ** 2)
    # time course: energy in thirds of the window (onset/offset of the gesture)
    for j, part in enumerate(np.array_split(xf, 3)):
        r = np.sqrt((part ** 2).mean(0)) + 1e-6
        for i, c in enumerate(EMG):
            f[f"third{j}_{c}"] = np.log(r[i] / rms[i])
    # spatial covariance (normalised by trace), log-matrix upper triangle
    C = (xf.T @ xf) / n
    C = C / np.trace(C) + 1e-6 * np.eye(8)
    L = _logm_spd(C)
    iu = np.triu_indices(8)
    for a, b in zip(*iu):
        f[f"cov_{a}{b}"] = L[a, b] * (1.0 if a == b else np.sqrt(2))
    # correlation of neighbouring channels (rotation-robust summary)
    R = np.corrcoef(xf.T)
    for k in (1, 2, 3, 4):
        f[f"corr_lag{k}"] = np.nanmean([R[i, (i + k) % 8] for i in range(8)])
    # classic EMG features robust across sessions: Hjorth, spectral moments, AR(4)
    spec = np.abs(np.fft.rfft(xf * np.hanning(n)[:, None], axis=0)) ** 2
    fr = np.fft.rfftfreq(n, 1 / FS)
    ps = spec / (spec.sum(0) + 1e-12)
    cum = np.cumsum(ps, axis=0)
    dd = np.diff(d, axis=0)
    for i, c in enumerate(EMG):
        v0, v1, v2 = xf[:, i].var() + 1e-12, d[:, i].var() + 1e-12, dd[:, i].var() + 1e-12
        mob = np.sqrt(v1 / v0)
        f[f"hj_mob_{c}"] = mob
        f[f"hj_cpx_{c}"] = np.sqrt(v2 / v1) / mob
        f[f"mnf_{c}"] = (fr * ps[:, i]).sum()
        f[f"mdf_{c}"] = fr[min(np.searchsorted(cum[:, i], 0.5), len(fr) - 1)]
        xi = xf[:, i] / rms[i]
        if n > 20:
            A = np.column_stack([xi[4 - k - 1:n - k - 1] for k in range(4)])
            coef = np.linalg.lstsq(A, xi[4:], rcond=None)[0]
            for k in range(4):
                f[f"ar{k}_{c}"] = coef[k]
    # IMU motion (window-centred, so orientation is gone; motion energy remains)
    m = imu_matrix(w)
    for i, c in enumerate(IMU):
        f[f"imu_std_{c}"] = m[:, i].std()
        f[f"imu_rng_{c}"] = np.ptp(m[:, i]) if len(m) else 0.0
    acc, gyr = m[:, :3], m[:, 3:]
    f["acc_mag_std"] = np.linalg.norm(acc, axis=1).std() if len(m) else 0.0
    f["gyr_mag_mean"] = np.linalg.norm(gyr, axis=1).mean() if len(m) else 0.0
    return f


# ---- train.py ----
"""Window features + models with recording-held-out CV, then test predictions.

  train.py NAME [--session-norm] [--models lgb,lr,svm] [--crops 5]

Windows: every guided run is cut into 1.4 s crops (gestures: --crops evenly spaced starts;
rests: start and end of the 1.55 s rests; 0.73 s rests are skipped, test has none of them).
CV: 7 folds x 4 recordings, all crops of a recording on one side (proxy for unseen people).
--session-norm z-scores every feature within each recording/test file using that file's
unlabelled windows: better transfer, but needs a batch of the user's windows (declared).
Prints RESULT lines; writes oof/test probabilities and submission_<NAME>.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC




ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--session-norm", action="store_true")
ap.add_argument("--riemann", action="store_true", help="add session-aligned tangent covariances")
ap.add_argument("--views", default="full", choices=["full", "all", "more"], help="covariance views to align")
ap.add_argument("--models", default="lgb,lr,svm")
ap.add_argument("--crops", type=int, default=5)
ap.add_argument("--svm-c", type=float, default=3.0)
ap.add_argument("--bias", action="store_true", help="learn per-class weights on OOF (nested)")
ap.add_argument("--shift-aug", action="store_true", help="train on +-1 circular channel shifts too")
ap.add_argument("--g-off", default="", help="gesture crop starts (s after cue), e.g. 1.2,1.4,1.6")
ap.add_argument("--r-off", default="", help="rest crop starts (s after cue)")
args = ap.parse_args()
t0 = time.time()

train, test, sub = load_cache()
train = train.sort_values(["file", "t"], kind="stable").reset_index(drop=True)

# ---- guided runs -> 1.4 s crops
key = train["file"].astype(str) + "|" + train["label"].astype(str) + "|" + train["label_source"].astype(str)
run = (key != key.shift()).cumsum()
g = train["label_source"].eq("guided")
g_off = [float(v) for v in args.g_off.split(",")] if args.g_off else None
r_off = [float(v) for v in args.r_off.split(",")] if args.r_off else None
by_file = {f: (d, d["t"].to_numpy()) for f, d in train.groupby("file")}
rows, meta, covs = [], [], []
for rid, r in train[g].groupby(run[g], sort=False):
    t = r["t"].to_numpy()
    dur = t[-1] - t[0]
    if dur < WIN_S - 0.1:
        continue
    rest = r["label"].iloc[0] == "rest"
    fixed = r_off if rest else g_off
    if fixed:  # offsets from the run start; windows may run past the run end
        starts = fixed
    else:
        starts = np.linspace(0, max(dur - WIN_S, 0), 2 if rest else args.crops)
    d, tf = by_file[int(r["file"].iloc[0])]
    for s in np.unique(np.round(starts, 3)):
        w = d[(tf >= t[0] + s) & (tf < t[0] + s + WIN_S)]
        if len(w) < 120:  # shortest test window has 120 rows
            continue
        rows.append(window_features(w))
        covs.append(window_covs(w))
        meta.append((int(r["file"].iloc[0]), r["label"].iloc[0], int(rid)))
X = pd.DataFrame(rows)
M = pd.DataFrame(meta, columns=["file", "label", "run"])
y = M["label"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
print(f"train windows {X.shape} from {M.run.nunique()} runs, {time.time()-t0:.0f}s", flush=True)
print(M.label.value_counts().to_dict())

ids = sub.iloc[:, 0].to_numpy()
tw = test.sort_values(["file", "action_id", "t"], kind="stable").groupby("action_id", sort=False)
XT = pd.DataFrame([window_features(tw.get_group(a)) for a in ids])
covs_t = np.array([window_covs(tw.get_group(a)) for a in ids])
FT = tw["file"].first().loc[ids].to_numpy()
print(f"test windows {XT.shape}, {time.time()-t0:.0f}s", flush=True)

X = X.replace([np.inf, -np.inf], np.nan).fillna(0)
XT = XT.replace([np.inf, -np.inf], np.nan).fillna(0)[X.columns]
if args.riemann:  # per-recording / per-test-file re-centred covariances (no labels)
    C = np.array(covs)
    nv = {"full": 1, "all": 6, "more": C.shape[1]}[args.views]
    A = np.hstack([aligned_tangent(C[:, v], M.file.to_numpy()) for v in range(nv)])
    AT = np.hstack([aligned_tangent(covs_t[:, v], FT) for v in range(nv)])
    names = [f"rcov{v}_{i}" for v in range(nv) for i in range(36)]
    X = pd.concat([X, pd.DataFrame(A, columns=names)], axis=1)
    XT = pd.concat([XT, pd.DataFrame(AT, columns=names)], axis=1)
if args.session_norm:  # unsupervised, per recording / per test file
    zs = lambda D, F: D.groupby(F).transform(lambda c: (c - c.mean()) / (c.std() + 1e-9))
    X, XT = zs(X, M.file.to_numpy()), zs(XT, FT)


def fit_predict(kind, Xtr, ytr, Xva_list):
    w = pd.Series(ytr).map(1 / pd.Series(ytr).value_counts(normalize=True)).to_numpy()
    if kind == "lgb":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=15,
                               min_child_samples=20, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, reg_lambda=2.0, random_state=SEED,
                               verbose=-1, n_jobs=4)
        m.fit(Xtr, ytr, sample_weight=w)
        return [m.predict_proba(v) for v in Xva_list]
    sc = StandardScaler().fit(Xtr)
    Z = lambda v: np.clip(sc.transform(v), -6, 6)
    if kind == "lr":
        m = LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")
    else:
        m = SVC(C=args.svm_c, gamma="scale", probability=True, class_weight="balanced", random_state=SEED)
    m.fit(Z(Xtr), ytr)
    return [m.predict_proba(Z(v)) for v in Xva_list]


models = args.models.split(",")
oof = {k: np.zeros((len(X), 6)) for k in models}
tp = {k: np.zeros((len(XT), 6)) for k in models}
folds = GroupKFold(n_splits=7)
for k, (tr, va) in enumerate(folds.split(X, y, M.file)):
    for kind in models:
        pv, pt = fit_predict(kind, X.iloc[tr], y[tr], [X.iloc[va], XT])
        oof[kind][va] = pv
        tp[kind] += pt / 7
    print(f"fold {k} files {sorted(M.file.iloc[va].unique())} " + " ".join(
        f"{kind} {f1_score(y[va], oof[kind][va].argmax(1), average='macro'):.3f}" for kind in models),
        f"{time.time()-t0:.0f}s", flush=True)


def report(name, P):
    pred = P.argmax(1)
    f = f1_score(y, pred, average="macro")
    per_file = M.assign(ok=pred == y).groupby("file").apply(
        lambda d: f1_score(y[d.index], pred[d.index], average="macro"))
    print(f"RESULT {args.name} {name}: CV macro-F1 {f:.4f} (per-recording mean {per_file.mean():.4f}, "
          f"min {per_file.min():.3f})", flush=True)
    return f


scores = {k: report(k, oof[k]) for k in models}
ens = sum(oof[k] for k in models) / len(models)
scores["ens"] = report("ens(mean)", ens)
print("per-class F1 (ens):", dict(zip(LABELS, np.round(f1_score(y, ens.argmax(1), average=None), 3))))
print("confusion (rows true, cols pred) order", LABELS)
print(confusion_matrix(y, ens.argmax(1)))

best = max(scores, key=scores.get)
P = sum(tp[k] for k in models) / len(models) if best == "ens" else tp[best]
PO = ens if best == "ens" else oof[best]


def fit_bias(Po, yo, iters=3):
    """Per-class log-weights maximising macro-F1 of argmax(P * w), coordinate search."""
    lw = np.zeros(6)
    grid = np.linspace(-1.5, 1.5, 31)
    for _ in range(iters):
        for c in range(1, 6):  # rest stays the reference
            best_v, best_s = lw[c], -1
            for v in grid:
                lw[c] = v
                s = f1_score(yo, (np.log(Po + 1e-9) + lw).argmax(1), average="macro")
                if s > best_s:
                    best_v, best_s = v, s
            lw[c] = best_v
    return lw


if args.bias:  # learned on OOF only; nested so the reported score is out-of-sample
    nested = np.zeros(len(y), int)
    fold_id = np.zeros(len(y), int)
    for k, (tr, va) in enumerate(folds.split(X, y, M.file)):
        fold_id[va] = k
    for k in range(7):
        lw = fit_bias(PO[fold_id != k], y[fold_id != k])
        nested[fold_id == k] = (np.log(PO[fold_id == k] + 1e-9) + lw).argmax(1)
    print(f"RESULT {args.name} bias(nested): CV macro-F1 {f1_score(y, nested, average='macro'):.4f}; "
          f"per-class {dict(zip(LABELS, np.round(f1_score(y, nested, average=None), 3)))}", flush=True)
    lw = fit_bias(PO, y)
    print("bias log-weights:", dict(zip(LABELS, np.round(lw, 2))))
    P = np.exp(np.log(P + 1e-9) + lw)
pred = np.array(LABELS)[P.argmax(1)]
out = pd.DataFrame({sub.columns[0]: ids, sub.columns[1]: pred})
out.to_csv(WORK / f"submission_{args.name}.csv", index=False)
np.save(WORK / f"oof_{args.name}.npy", ens)
np.save(WORK / f"test_{args.name}.npy", P)
print(f"RESULT {args.name}: using {best}; test prediction counts {pd.Series(pred).value_counts().to_dict()}")
