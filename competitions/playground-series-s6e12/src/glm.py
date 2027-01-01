"""Sparse logistic regression on one-hot value keys plus splines. Pushed with kaggle_run.py.

  glm.py NAME [--C 0.1] [--min-freq 20] [--pairs]

Each one-hot level gets its own weight, a jointly fitted version of target encoding.
"""
import argparse
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from common import TARGET, folds, load, save_preds
from features import glm_fit, glm_inputs

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--C", type=float, default=0.1)
ap.add_argument("--min-freq", type=int, default=20)
ap.add_argument("--pairs", action="store_true", help="add PAIRS cells")
args = ap.parse_args()

train, test = load()
y = train[TARGET].to_numpy()
fold = folds(y)
ctr, cte, ntr, nte = glm_inputs(train, test, args.pairs)

oof, pred, t0 = np.zeros(len(y)), np.zeros(len(test)), time.time()
K = fold.max() + 1
for k in range(K):
    tr, va = fold != k, fold == k
    oof[va], p = glm_fit(ctr[tr], ntr[tr], y[tr], [(ctr[va], ntr[va]), (cte, nte)], args.C, args.min_freq)
    pred += p / K
    print(f"fold {k}: {roc_auc_score(y[va], oof[va]):.5f} {time.time() - t0:.0f}s", flush=True)
print(f"{args.name} OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
save_preds(args.name, oof, pred)  # logits
