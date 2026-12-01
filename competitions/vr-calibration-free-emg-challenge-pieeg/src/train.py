"""Window features + models with recording-held-out CV, then test predictions.

  train.py NAME --session-norm --riemann --views more --crops 5 --models svm,lgb,krr --csp --smooth

Training windows: every guided run cut into 1.4 s crops (--g-off / --r-off starts, or --crops
evenly spaced). Evaluation windows: ONE crop per guided run at a seeded random offset
(--val-seed), i.e. ~60 windows and ~50% rest per recording, like a test file. Every config is
scored on the same evaluation windows, so CV numbers are comparable across crop settings.
CV: 7 folds x 4 recordings; a recording is never on both sides.
Batch statistics (declared): --session-norm z-scores features per recording / test file and
--riemann / --csp re-centre covariances per file, krr weights training recordings by their
similarity to the target file, and --smooth averages votes with similar windows of the same
file. For a training recording the statistics come from its test-like evaluation windows
(same class mix as a test file); for a test file from its own windows. No labels are used.
CSP filters and all models are fitted on the training folds only.
Prints RESULT lines; writes oofraw_/testraw_/meta_ and submission_<NAME>.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import LABELS, SEED, WORK, load_cache
from features import aligned_covs, aligned_tangent, csp_features, fit_csp
from features import train_windows, val_windows, window_covs, window_features

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--session-norm", action="store_true")
ap.add_argument("--riemann", action="store_true", help="add session-aligned tangent covariances")
ap.add_argument("--views", default="full", choices=["full", "all", "more"], help="covariance views to align")
ap.add_argument("--models", default="svm,lgb")
ap.add_argument("--crops", type=int, default=5)
ap.add_argument("--svm-c", type=float, default=10.0)
ap.add_argument("--g-off", default="", help="gesture crop starts (s after cue), e.g. 0.6,0.8,1.0,1.2")
ap.add_argument("--r-off", default="", help="rest crop starts (s after cue)")
ap.add_argument("--val-seed", type=int, default=7)
ap.add_argument("--val-at", default="", help="fixed evaluation crop start 'gesture,rest' in s after cue")
ap.add_argument("--beta", type=float, default=1.0, help="krr source-recording weighting strength (0 = uniform)")
ap.add_argument("--drop-train", default="", help="recordings never trained on (still evaluated), e.g. 5,9")
ap.add_argument("--csp", action="store_true", help="add one-vs-rest CSP log-variances, fitted inside each fold")
ap.add_argument("--smooth", action="store_true", help="average votes with 2 similar windows of the same file (batch)")
args = ap.parse_args()
t0 = time.time()
LIDX = {l: i for i, l in enumerate(LABELS)}

train, test, sub = load_cache()
train = train.sort_values(["file", "t"], kind="stable").reset_index(drop=True)


def build(gen):
    rows, meta, covs = [], [], []
    for w, f, lab, rid in gen:
        rows.append(window_features(w))
        covs.append(window_covs(w))
        meta.append((f, lab, rid))
    M = pd.DataFrame(meta, columns=["file", "label", "run"])
    return pd.DataFrame(rows), M, np.array(covs), M["label"].map(LIDX).to_numpy()


g_off = [float(v) for v in args.g_off.split(",")] if args.g_off else None
r_off = [float(v) for v in args.r_off.split(",")] if args.r_off else None
X, M, C, y = build(train_windows(train, g_off, r_off, args.crops))          # training windows
va_g, va_r = ([float(v) for v in args.val_at.split(",")] if args.val_at else (None, None))
XV, MV, CV, yv = build(val_windows(train, args.val_seed, va_g, va_r))                   # evaluation windows
print(f"train windows {X.shape} {M.label.value_counts().to_dict()}", flush=True)
print(f"eval windows {XV.shape} {MV.label.value_counts().to_dict()}, {time.time()-t0:.0f}s", flush=True)

ids = sub.iloc[:, 0].to_numpy()
tw = test.sort_values(["file", "action_id", "t"], kind="stable").groupby("action_id", sort=False)
XT = pd.DataFrame([window_features(tw.get_group(a)) for a in ids])
CT = np.array([window_covs(tw.get_group(a)) for a in ids])
FT = tw["file"].first().loc[ids].to_numpy()
print(f"test windows {XT.shape}, {time.time()-t0:.0f}s", flush=True)

clean = lambda D: D.replace([np.inf, -np.inf], np.nan).fillna(0)[X.columns]
X, XV, XT = clean(X), clean(XV), clean(XT)
F, FV = M.file.to_numpy(), MV.file.to_numpy()
if args.riemann:
    nv = {"full": 1, "all": 6, "more": C.shape[1]}[args.views]
    names = [f"rcov{v}_{i}" for v in range(nv) for i in range(36)]
    tang = lambda Cs, G, R, RG: pd.DataFrame(
        np.hstack([aligned_tangent(Cs[:, v], G, R[:, v], RG) for v in range(nv)]), columns=names)
    X = pd.concat([X, tang(C, F, CV, FV)], axis=1)
    XV = pd.concat([XV, tang(CV, FV, CV, FV)], axis=1)
    XT = pd.concat([XT, tang(CT, FT, CT, FT)], axis=1)
if args.csp:  # full band + 3 sub-bands, re-centred per file like the tangent features
    ac = lambda Cs, G, R, RG: np.stack([aligned_covs(Cs[:, v], G, R[:, v], RG) for v in range(4)], 1)
    CA, CAV, CAT = ac(C, F, CV, FV), ac(CV, FV, CV, FV), ac(CT, FT, CT, FT)
if args.session_norm:
    def zs(D, G, R, RG):
        out = D.copy()
        for gv in np.unique(G):
            ref = R[RG == gv]
            out.loc[G == gv] = ((D[G == gv] - ref.mean()) / (ref.std() + 1e-9)).to_numpy()
        return out
    X, XV, XT = zs(X, F, XV, FV), zs(XV, FV, XV, FV), zs(XT, FT, XT, FT)


def krr_predict(Xtr, ytr, gtr, Xev_list, gev_list):
    """Adapted from Arsen Zakaryan's public notebook (Apache-2.0), see README.
    Changed: class-balanced sample weights, inputs clipped at 6 std, other features.
    RBF kernel ridge on one-hot targets, class-balanced. Each target file gets its own
    source-recording weights from a kernel mean distance between that file's windows and
    every training recording (no labels of the target file are used)."""
    sc = StandardScaler().fit(Xtr)
    A = np.clip(sc.transform(Xtr), -6, 6)
    d, sq = A.shape[1], (A * A).sum(1)
    dist = lambda B: np.maximum((B * B).sum(1)[:, None] + sq[None, :] - 2 * B @ A.T, 0) / d
    D = dist(A)
    _, inv = np.unique(gtr, return_inverse=True)
    H = np.eye(inv.max() + 1)[inv]
    H /= H.sum(0)
    Y = np.eye(6)[ytr]
    cw = (len(ytr) / (6 * np.bincount(ytr, minlength=6)))[ytr]
    outs = []
    for Xe, ge in zip(Xev_list, gev_list):
        B = np.clip(sc.transform(Xe), -6, 6)
        Dt = dist(B)
        out = np.zeros((len(B), 6))
        for gamma in (0.5, 1.0):
            K, Kt = np.exp(-gamma * D), np.exp(-gamma * Dt)
            self_sim = np.diag(H.T @ K @ H)
            for gv in np.unique(ge):
                ix = np.flatnonzero(ge == gv)
                mmd = self_sim - 2 * (Kt[ix].mean(0) @ H)
                z = (mmd - mmd.mean()) / (mmd.std(ddof=1) + 1e-12)
                w = np.exp(np.clip(-args.beta * z, -3, 3))
                w = np.clip(w / w.mean(), 0.1, 4)[inv] * cw
                w /= w.mean()
                for alpha in (0.01, 0.03):
                    Kr = K.copy()
                    Kr.flat[::len(Kr) + 1] += alpha / w
                    coef = cho_solve(cho_factor(Kr, overwrite_a=True, check_finite=False), Y, check_finite=False)
                    out[ix] += softmax(4 * (Kt[ix] @ coef), axis=1) / 4
        outs.append(out)
    return outs


def fit_predict(kind, tr, ev, Xb=None):
    """ev: list of (features, file groups) to predict. Xb: training features of this fold (default X)."""
    Xtr, ytr = (X if Xb is None else Xb).iloc[tr], y[tr]
    if kind == "krr":
        return krr_predict(Xtr.to_numpy(), ytr, F[tr], [e.to_numpy() for e, _ in ev], [g for _, g in ev])
    w = pd.Series(ytr).map(1 / pd.Series(ytr).value_counts(normalize=True)).to_numpy()  # balanced
    if kind == "lgb":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=15,
                               min_child_samples=20, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.5, reg_lambda=2.0, random_state=SEED,
                               verbose=-1, n_jobs=4)
        m.fit(Xtr, ytr, sample_weight=w)
        return [m.predict_proba(e) for e, _ in ev]
    sc = StandardScaler().fit(Xtr)
    Z = lambda v: np.clip(sc.transform(v), -6, 6)
    m = SVC(C=args.svm_c, gamma="scale", probability=True, random_state=SEED)
    m.fit(Z(Xtr), ytr, sample_weight=w / w.mean())
    return [m.predict_proba(Z(e)) for e, _ in ev]


models = args.models.split(",")
assert set(models) <= {"svm", "lgb", "krr"}, models


def ensemble(D):
    """Mean of per-model log-votes, each scaled to unit spread (krr votes are flatter)."""
    S = [np.log(D[k] + 1e-9) for k in models]
    return softmax(sum(s / s.std() for s in S) / len(S), axis=1)


oof = {k: np.zeros((len(XV), 6)) for k in models}
tp = {k: np.zeros((len(XT), 6)) for k in models}
files = np.unique(F)
dropped = [int(v) for v in args.drop_train.split(",") if v]
fold_of = {f: k for k, (_, va) in enumerate(GroupKFold(n_splits=7).split(files, groups=files)) for f in files[va]}
fold_v = np.array([fold_of[f] for f in FV])
for k in range(7):
    tr = np.flatnonzero((np.array([fold_of[f] for f in F]) != k) & ~np.isin(F, dropped))
    va = np.flatnonzero(fold_v == k)
    ev = [(XV.iloc[va], FV[va]), (XT, FT)]
    Xb = None
    if args.csp:  # filters from this fold's training windows and labels only
        W = fit_csp(CA[tr], y[tr])
        cn = [f"csp{i}" for i in range(72)]
        add = lambda D, Cs: pd.concat([D.reset_index(drop=True), pd.DataFrame(csp_features(Cs, W), columns=cn)], axis=1)
        Xb = add(X, CA)
        ev = [(add(XV.iloc[va], CAV[va]), FV[va]), (add(XT, CAT), FT)]
    pred = {kind: fit_predict(kind, tr, ev, Xb=Xb) for kind in models}
    for kind in models:
        oof[kind][va] = pred[kind][0]
        tp[kind] += pred[kind][1] / 7
    print(f"fold {k} files {sorted(set(FV[va]))} " + " ".join(
        f"{kind} {f1_score(yv[va], oof[kind][va].argmax(1), average='macro'):.3f}" for kind in models),
        f"{time.time()-t0:.0f}s", flush=True)


def report(name, P):
    pred = P.argmax(1)
    f = f1_score(yv, pred, average="macro")
    per_file = [f1_score(yv[FV == g], pred[FV == g], average="macro") for g in np.unique(FV)]
    print(f"RESULT {args.name} {name}: CV macro-F1 {f:.4f} (per-recording mean {np.mean(per_file):.4f}, "
          f"std {np.std(per_file):.3f}, min {np.min(per_file):.3f})", flush=True)
    return f


def smooth(P, Fe, G):
    """Adapted from Arsen Zakaryan's public notebook (Apache-2.0), see README.
    Changed: neighbours are searched on this pipeline's re-centred covariance features.
    Within each file, average every window's votes 50/50 with its 2 nearest windows
    (feature distance + vote distance), weighted by their confidence. Evaluation files have
    one window per run, like test files, so no near-duplicate crops can be neighbours."""
    out = P.copy()
    for gv in np.unique(G):
        m = np.flatnonzero(G == gv)
        x, p = Fe[m], P[m]
        D = cdist(x, x, "sqeuclidean") / x.shape[1] + 2 * cdist(np.sqrt(p), np.sqrt(p), "sqeuclidean")
        np.fill_diagonal(D, np.inf)
        ps = np.sort(p, axis=1)
        conf = ps[:, -1] - ps[:, -2]
        idx = np.argsort(D, axis=1)[:, :2]
        w = np.exp(-np.take_along_axis(D, idx, axis=1) / 0.5) * (conf[idx] + 0.05)
        w /= w.sum(1, keepdims=True) + 1e-12
        out[m] = 0.5 * p + 0.5 * (p[idx] * w[:, :, None]).sum(1)
    return out


for kind in models:
    report(kind, oof[kind])
    np.save(WORK / f"oofraw_{args.name}-{kind}.npy", oof[kind])
    np.save(WORK / f"testraw_{args.name}-{kind}.npy", tp[kind])


PO, P = ensemble(oof), ensemble(tp)
report("ens", PO)
if args.smooth:
    cols = [c for c in X.columns if c.startswith("rcov")] or list(X.columns)
    sc = StandardScaler().fit(X[cols])
    PO = smooth(PO, sc.transform(XV[cols]), FV)
    P = smooth(P, sc.transform(XT[cols]), FT)
    report("ens+smooth", PO)
print("per-recording F1:", {int(g): round(f1_score(yv[FV == g], PO.argmax(1)[FV == g], average="macro"), 2)
                            for g in np.unique(FV)})
print("per-class F1:", dict(zip(LABELS, np.round(f1_score(yv, PO.argmax(1), average=None), 3))))
print("confusion (rows true, cols pred) order", LABELS)
print(confusion_matrix(yv, PO.argmax(1)))
np.save(WORK / f"oofraw_{args.name}.npy", PO)
np.save(WORK / f"testraw_{args.name}.npy", P)
MV.to_csv(WORK / f"meta_{args.name}.csv", index=False)


pred = np.array(LABELS)[P.argmax(1)]
pd.DataFrame({sub.columns[0]: ids, sub.columns[1]: pred}).to_csv(WORK / f"submission_{args.name}.csv", index=False)
print(f"RESULT {args.name}: test prediction counts {pd.Series(pred).value_counts().to_dict()}")
