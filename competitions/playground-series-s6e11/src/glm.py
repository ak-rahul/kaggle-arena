"""Sparse logistic regression on one-hot keys (exact values, int/decimal parts, pairs)
plus cubic splines on the numeric columns. Pushed to Kaggle with kaggle_run.py.

  glm.py NAME [--C 0.1] [--min-freq 20] [--ote]

Each one-hot level is a learnable weight, which is a jointly-fitted version of target
encoding. --ote appends the original-dataset fraud rates (standardised).
"""
import argparse
import time

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from common import NUM_COLS, TARGET, folds, load, save_preds
from features import add_orig_te, te_keys

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--C", type=float, default=0.1)
ap.add_argument("--min-freq", type=int, default=20)
ap.add_argument("--ote", action="store_true")
args = ap.parse_args()

train, test, orig = load()
y = train[TARGET].values
fold = folds(y)
K = fold.max() + 1
keys_tr = te_keys(train).astype(str)
keys_te = te_keys(test).astype(str)
if args.ote:
    ote_cols = add_orig_te(train, test, orig)

oof, pred, t0 = np.zeros(len(train)), np.zeros(len(test)), time.time()
for k in range(K):
    tr, va = fold != k, fold == k
    enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=args.min_freq,
                        dtype=np.float32)
    spl = SplineTransformer(n_knots=10, degree=3, knots="quantile")
    num_tr, num_te = train[NUM_COLS].astype(float).values, test[NUM_COLS].astype(float).values
    spl.fit(num_tr[tr])
    Xtr = sp.hstack([enc.fit_transform(keys_tr[tr]), sp.csr_matrix(spl.transform(num_tr[tr]))]).tocsr()
    Xva = sp.hstack([enc.transform(keys_tr[va]), sp.csr_matrix(spl.transform(num_tr[va]))]).tocsr()
    Xte = sp.hstack([enc.transform(keys_te), sp.csr_matrix(spl.transform(num_te))]).tocsr()
    if args.ote:
        sc = StandardScaler().fit(train.loc[tr, ote_cols])
        Xtr, Xva, Xte = (sp.hstack([X, sp.csr_matrix(sc.transform(d[ote_cols]).astype(np.float32))]).tocsr()
                         for X, d in ((Xtr, train[tr]), (Xva, train[va]), (Xte, test)))
    m = LogisticRegression(C=args.C, solver="liblinear", max_iter=500)
    m.fit(Xtr, y[tr])
    oof[va] = m.predict_proba(Xva)[:, 1]
    pred += m.predict_proba(Xte)[:, 1] / K
    print(f"fold {k}: {roc_auc_score(y[va], oof[va]):.5f} cols {Xtr.shape[1]} {time.time()-t0:.0f}s", flush=True)

print(f"{args.name} OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
save_preds(args.name, oof, pred)
