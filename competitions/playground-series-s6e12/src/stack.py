"""Blend saved OOF predictions with a logistic regression on rank logits, scored by nested CV.

  kaggle_run.py push stack.py --after s6e12-a,s6e12-b -- stack_v1 --members a b [--base a] [--C 0.01]

Members are read from attached kernel outputs (oof_NAME.npy / test_NAME.npy); a member written
a+b+c is the mean of those runs' logits (seed bags). For each fold the
blend is learned on the other four folds and scored on it, so no fold scores weights it helped
fit. Prints per-fold AUC of the blend against the base member. Ranks: OOF within OOF, test within
test (a per-set statistic over the test rows, declared in the README).
"""
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import INPUT, TARGET, folds, load, save_preds

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--members", nargs="+", required=True)
ap.add_argument("--base", help="member to compare against (default: first)")
ap.add_argument("--C", type=float, default=0.01)
args = ap.parse_args()

train, _ = load()
y = train[TARGET].to_numpy()
fold = folds(y)


def find(f):
    hits = list(INPUT.rglob(f))
    assert hits, f
    return hits[0]


def rank_logit(cols):
    R = np.column_stack([(np.argsort(np.argsort(c)) + 1) / (len(c) + 1) for c in cols])
    return np.log(R / (1 - R))


def member(kind, m):
    return np.mean([np.load(find(f"{kind}_{p}.npy")) for p in m.split("+")], axis=0)


O = [member("oof", m) for m in args.members]
T = [member("test", m) for m in args.members]
for m, o in zip(args.members, O):
    print(f"{m}: OOF AUC {roc_auc_score(y, o):.5f}")
LO, LT = rank_logit(O), rank_logit(T)
base = O[args.members.index(args.base or args.members[0])]

K = fold.max() + 1
oof, wins = np.zeros(len(y)), 0
for k in range(K):
    tr, va = fold != k, fold == k
    s = LogisticRegression(C=args.C, max_iter=1000).fit(LO[tr], y[tr])
    oof[va] = s.decision_function(LO[va])
    a, b = roc_auc_score(y[va], oof[va]), roc_auc_score(y[va], base[va])
    wins += a > b
    print(f"fold {k}: blend {a:.5f} base {b:.5f} diff {a - b:+.5f} weights {np.round(s.coef_[0], 3).tolist()}")
fold_auc = [roc_auc_score(y[fold == k], oof[fold == k]) for k in range(K)]
print(f"mean fold AUC {np.mean(fold_auc):.5f}, wins {wins}/{K}")
full = LogisticRegression(C=args.C, max_iter=1000).fit(LO, y)
print("full weights", dict(zip(args.members, np.round(full.coef_[0], 3).tolist())))
print(f"{args.name} OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
save_preds(args.name, oof, full.decision_function(LT))  # logits
