"""Stack OOF predictions with a rank-logit logistic regression. Runs on Kaggle.

  python stack.py NAME --own slug1,slug2,... [--public all|none] [--Cs 0.003,0.03,0.3]
                  [--exclude regex]

--own lists our kernel slugs; their oof_*.npy / test_*.npy outputs are attached as kernel
sources. Every member is rank-transformed to (0,1) then logit, so scales match.
Score is nested: the meta-model is fitted on 4 folds and scored on the 5th, on the same
folds the members were trained on, so no weight sees the row it scores.
Writes submission_<NAME>.csv with the best C, plus oof/test of the stack itself.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import DATA, ON_KAGGLE, TARGET, WORK, folds, save_preds
from public import load_public

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--own", default="")
ap.add_argument("--public", default="all", choices=["all", "none"])
ap.add_argument("--Cs", default="0.003,0.03,0.3")
ap.add_argument("--exclude", default="own_stack_", help="regex of member names to drop")
args = ap.parse_args()

y = pd.read_csv(DATA / "train.csv", usecols=[TARGET])[TARGET].astype(int).values
fold = folds(y)
ids = pd.read_csv(DATA / "test.csv", usecols=["id"])["id"].values

members = {}
for slug in filter(None, args.own.split(",")):
    d = (next((p for p in Path("/kaggle/input").rglob(slug) if p.is_dir()), None)
         if ON_KAGGLE else WORK)
    if d is None:
        print(f"own source {slug} not mounted, skipping")
        continue
    for f in sorted(d.rglob("oof_*.npy")):
        t = f.with_name(f"test_{f.stem[4:]}.npy")
        if t.exists():
            members[f"own_{f.stem[4:]}"] = (np.load(f), np.load(t))
if args.public == "all":
    members.update(load_public(ids))
if args.exclude:
    members = {k: v for k, v in members.items() if not re.search(args.exclude, k)}


def rl(x):
    return logit(rankdata(x) / (len(x) + 1)).astype(np.float32)


names = list(members)
O = np.column_stack([rl(members[n][0]) for n in names])
T = np.column_stack([rl(members[n][1]) for n in names])
del members
auc = {n: roc_auc_score(y, O[:, j]) for j, n in enumerate(names)}
print(f"{len(names)} members; top 15 single:")
for n in sorted(auc, key=auc.get, reverse=True)[:15]:
    print(f"  {auc[n]:.5f} {n}")
print(f"own members: {[(n, round(a, 5)) for n, a in auc.items() if n.startswith('own_')]}")
print(f"mean rank-logit {roc_auc_score(y, O.mean(1)):.5f}", flush=True)

best = (0, None)
for C in map(float, args.Cs.split(",")):
    nested = np.zeros(len(y))
    for k in range(fold.max() + 1):
        tr, va = fold != k, fold == k
        m = LogisticRegression(C=C, max_iter=3000).fit(O[tr], y[tr])
        nested[va] = m.decision_function(O[va])
        fa = [roc_auc_score(y[fold == i], nested[fold == i]) for i in range(fold.max() + 1)]
    s = roc_auc_score(y, nested)
    print(f"C={C}: STACK nested OOF {s:.5f} folds {np.round(fa, 5).tolist()}", flush=True)
    if s > best[0]:
        best = (s, C, nested.copy())

s, C, nested = best
m = LogisticRegression(C=C, max_iter=3000).fit(O, y)
w = sorted(zip(m.coef_[0], names), key=lambda t: -abs(t[0]))
print(f"best C={C} nested {s:.5f}; top weights:", [(n, round(float(c), 3)) for c, n in w[:20]])
p = 1 / (1 + np.exp(-m.decision_function(T)))
out = WORK / f"submission_{args.name}.csv"
pd.DataFrame({"id": ids, TARGET: p}).to_csv(out, index=False)
save_preds(f"stack_{args.name}", nested, p)
print("wrote", out, len(p), f"{args.name} OOF AUC {s:.5f}")
