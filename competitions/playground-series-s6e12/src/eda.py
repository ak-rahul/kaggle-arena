"""Data checks: structure, leaks, drift, signal per column, generator traces. Prints only.

  eda.py eda
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import FEATURES, FLOAT_COLS, INT_COLS, NUM_COLS, TARGET, folds, load
from features import base_frame, key_codes, rules

train, test, orig = load(original=True)
y = train[TARGET].to_numpy()
fold = folds(y)
print("shapes", train.shape, test.shape, orig.shape, "rates", round(y.mean(), 5), round(orig[TARGET].mean(), 5))
print("missing", int(train.isna().sum().sum()), int(test.isna().sum().sum()), int(orig.isna().sum().sum()))
print("one decimal:", all(np.allclose(train[c] * 10, np.round(train[c] * 10)) for c in FLOAT_COLS),
      "integers:", all(np.allclose(train[c], np.round(train[c])) for c in INT_COLS))
h = [pd.util.hash_pandas_object(d[FEATURES].astype(str), index=False) for d in (train, test, orig)]
print("duplicate feature rows: train", int(h[0].duplicated().sum()), "test", int(h[1].duplicated().sum()),
      "train in test", int(h[0].isin(h[1]).sum()), "train in original", int(h[0].isin(h[2]).sum()))
print("AUC of id", round(roc_auc_score(y, train["id"]), 5), "AUC of the previous row's label",
      round(roc_auc_score(y[1:], y[:-1]), 5), flush=True)

# drift: can a model tell train rows from test rows?
tr, te = base_frame(train, test)
n = 150_000
X = pd.concat([tr.sample(n, random_state=0), te.sample(n, random_state=0)], ignore_index=True)
z, p = np.r_[np.zeros(n), np.ones(n)], np.zeros(2 * n)
for a, b in StratifiedKFold(3, shuffle=True, random_state=0).split(X, z):
    m = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=31, verbose=-1),
                  lgb.Dataset(X.iloc[a], z[a]), 150)
    p[b] = m.predict(X.iloc[b])
print("train-vs-test AUC", round(roc_auc_score(z, p), 4), flush=True)

rows = []
for c in NUM_COLS:
    rows.append((c, train[c].nunique(), orig[c].nunique(), train[c].min(), train[c].max(),
                 round(roc_auc_score(y, train[c]), 4), round(roc_auc_score(orig[TARGET], orig[c]), 4),
                 round(float(train[c].isin(set(orig[c])).mean()), 4)))
t = pd.DataFrame(rows, columns=["col", "n_train", "n_orig", "min", "max", "auc", "auc_orig", "seen_in_orig"])
print(t.sort_values("auc", key=lambda s: -(s - 0.5).abs()).to_string(index=False))
for c in [c for c in FEATURES if c not in NUM_COLS]:
    t = pd.DataFrame({"train": train.groupby(c)[TARGET].mean(), "orig": orig.groupby(c)[TARGET].mean(),
                      "share": train[c].value_counts(normalize=True)})
    print(t.round(4).to_string())

# out-of-fold rate of each key on its own
ctr, _, sizes, names = key_codes(train, test)
res = []
for j, nm in enumerate(names):
    o = np.zeros(len(y))
    for k in range(5):
        i, v = fold != k, fold == k
        s = np.bincount(ctr[i, j], weights=y[i], minlength=sizes[j])
        c = np.bincount(ctr[i, j], minlength=sizes[j])
        o[v] = ((s + 20 * y[i].mean()) / (c + 20))[ctr[v, j]]
    res.append((nm, int(sizes[j]), round(roc_auc_score(y, o), 5)))
print(pd.DataFrame(res, columns=["key", "levels", "oof_auc"]).to_string(index=False))

# size of the rate change at integers against the other 0.1 steps
for c in FLOAT_COLS:
    g = train.groupby(np.round(train[c] * 10).astype(int))[TARGET].agg(["mean", "size"])
    g = g[g["size"] > 200]
    at = {True: [], False: []}
    for i in g.index:
        if i + 1 in g.index:
            at[(i + 1) % 10 == 0].append((g["mean"][i + 1] - g["mean"][i], min(g["size"][i], g["size"][i + 1])))
    avg = {q: round(float(np.average([a for a, _ in v], weights=[b for _, b in v])), 4) for q, v in at.items() if v}
    print(f"{c}: rate step at integers {avg.get(True)}, other 0.1 steps {avg.get(False)}")

r, rt = rules(train), rules(test)
for c in ("promo_eq_tenure", "promo_gt_tenure", "exp_at_cap"):
    print(c, "share train/test", round(r[c].mean(), 4), round(rt[c].mean(), 4), "rate in/out",
          round(y[r[c] == 1].mean(), 4), round(y[r[c] == 0].mean(), 4))
