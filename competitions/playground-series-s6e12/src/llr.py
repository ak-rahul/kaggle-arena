"""CPU members on top of samet's per-token log-likelihood ratios (public dataset, see README credits).

  kaggle_run.py push llr.py --data sametsssx/s6e12-oof-bank-glmboost-token-te -- llr_a --folds 0,1,2,3,4
  kaggle_run.py push llr.py --data sametsssx/s6e12-oof-bank-glmboost-token-te -- llr_b --folds 5,6,7,8,9

fo10_tokllr holds, for each of 39 value tokens, log P(token | earlier tokens, yes) - log P(... | no) from
a generative transformer, out of fold on StratifiedKFold(10, rs=42). Models here use the same 10
folds, so every row is scored by models that never saw its label. Writes part_NAME.npz with the
out-of-fold scores of the folds run and the summed test logits; stack_bank.py joins the parts.
"""
import argparse
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import INPUT, NUM_COLS, TARGET, WORK, load
from features import base_frame, fold_te, key_codes, pair_codes, rules

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--folds", required=True)
args = ap.parse_args()
t0 = time.time()

train, test = load()
y = train[TARGET].to_numpy()
src = next(INPUT.rglob("fo10_tokllr_oof.npy")).parent
cols = ["llr_" + c for c in pd.read_csv(src / "fo10_tokllr_columns.csv").token]
ORDERS = ["driver", "csv", "rev", "perm"]


def llr(part):
    d = pd.DataFrame(np.load(src / f"fo10_tokllr_{part}.npy").astype(np.float32), columns=cols)
    for o in ORDERS:
        d[f"llr_row_{o}"] = np.load(src / f"fo10_{o}_{part}.npy").astype(np.float32)
    return d


L, LT = llr("oof"), llr("test")
codes, codes_t, sizes, knames = key_codes(train, test)
pcodes, pcodes_t = pair_codes(train, test)
codes, codes_t = np.hstack([codes, pcodes]), np.hstack([codes_t, pcodes_t])
sizes = codes.max(0).clip(codes_t.max(0)) + 1
te_cols = [f"te_{n}" for n in knames] + [f"te_pair{j}" for j in range(pcodes.shape[1])]
B, BT = base_frame(train, test)
B, BT = pd.concat([B, rules(train), L], axis=1), pd.concat([BT, rules(test), LT], axis=1)


def linear(X, yy, Xs, C):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = LogisticRegression(C=C, solver="newton-cholesky", max_iter=100).fit((X - mu) / sd, yy)
    return [m.decision_function((v - mu) / sd) for v in (X, *Xs)]


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


NAMES = ["llr_lr", "llr_te_lr", "llr_xgb_d3", "llr_lgb_l4", "llr_te_xgb_d3", "llr_only_xgb_d2"]
oof, bag, done = np.zeros((len(y), len(NAMES)), np.float32), np.zeros((len(test), len(NAMES))), []
for k, (a, b) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)):
    if k not in [int(v) for v in args.folds.split(",")]:
        continue
    ta, (tb, tt) = fold_te(codes[a], y[a], [codes[b], codes_t], sizes)
    X, V, T = (pd.concat([f.reset_index(drop=True), pd.DataFrame(t, columns=te_cols)], axis=1)
               for f, t in ((B.iloc[a], ta), (B.iloc[b], tb), (BT, tt)))
    lc = list(L.columns)
    P = {}
    lin = linear(X[lc].to_numpy(np.float64), y[a], [V[lc].to_numpy(np.float64), T[lc].to_numpy(np.float64)], 0.01)
    P["llr_lr"] = lin[1:]
    wide = [np.hstack([d[lc].to_numpy(np.float64), logit(d[te_cols].to_numpy(np.float64)),
                       d[NUM_COLS].to_numpy(np.float64)]) for d in (X, V, T)]
    lin2 = linear(wide[0], y[a], wide[1:], 0.01)
    P["llr_te_lr"] = lin2[1:]
    del wide

    def boost(lib, use, start, size, lr, rounds):
        m0, mb, mt = start if start else (None, None, None)
        if lib == "xgb":
            p = dict(objective="binary:logistic", learning_rate=lr, max_depth=size, min_child_weight=20, subsample=0.8,
                     colsample_bytree=0.4, reg_lambda=5.0, tree_method="hist", max_cat_to_onehot=64, seed=42)
            m = xgb.train(p, xgb.DMatrix(X[use], y[a], base_margin=m0, enable_categorical=True), rounds)
            return [m.predict(xgb.DMatrix(F[use], base_margin=s, enable_categorical=True), output_margin=True)
                    for F, s in ((V, mb), (T, mt))]
        p = dict(objective="binary", learning_rate=lr, num_leaves=size, min_child_samples=200, feature_fraction=0.4,
                 bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, max_cat_to_onehot=64, verbose=-1, seed=42)
        m = lgb.train(p, lgb.Dataset(X[use], y[a], init_score=m0), rounds)
        return [m.predict(F[use], raw_score=True) + s for F, s in ((V, mb), (T, mt))]

    every = list(X.columns)
    no_te = [c for c in every if c not in te_cols]
    P["llr_xgb_d3"] = boost("xgb", no_te, lin, 3, 0.03, 500)
    P["llr_lgb_l4"] = boost("lgb", every, lin2, 4, 0.03, 600)
    P["llr_te_xgb_d3"] = boost("xgb", every, lin2, 3, 0.03, 500)
    P["llr_only_xgb_d2"] = boost("xgb", lc, None, 2, 0.08, 800)
    for j, n in enumerate(NAMES):
        oof[b, j], bag[:, j] = P[n][0], bag[:, j] + P[n][1]
    done.append(b)
    print(f"fold {k} {time.time() - t0:.0f}s", {n: round(roc_auc_score(y[b], P[n][0]), 6) for n in NAMES}, flush=True)
rows = np.concatenate(done)
for j, n in enumerate(NAMES):
    print(f"{n:16s} mean fold AUC {np.mean([roc_auc_score(y[b], oof[b, j]) for b in done]):.6f}")
np.savez(WORK / f"part_{args.name}.npz", oof=oof, bag=bag, rows=rows, n=len(done), names=np.array(NAMES))
print(f"{args.name} OOF part written", flush=True)
