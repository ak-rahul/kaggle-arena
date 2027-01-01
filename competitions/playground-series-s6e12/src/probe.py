"""What does stack_ext_llr still miss, and how much of a leaderboard gap is luck?

  kaggle_run.py push probe.py --after s6e12-stack-ext,s6e12-bank-v1 --data sametsssx/s6e12-oof-bank-glmboost-token-te -- probe

1. Noise: AUC differences between stack and single members on random draws the size of the public (60k) and
   private (240k) test parts, against how far apart their rankings are.
2. Generative transformers: AUC of the mean of k seeds, to see what more seeds would give.
3. Residual signal: corrections fitted on top of the stack's out-of-fold logit. Rows of other folds were
   predicted by models that saw the scored row's label, so a correction learned across folds leaks. Here it is
   learned and scored inside one block of the 10-fold split: no model that predicted a block saw any of
   its labels. The same corrections on top of a single LightGBM are the control: they must find something there.
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from common import CAT_COLS, FLAG_COLS, FLOAT_COLS, INPUT, INT_COLS, TARGET, load
from features import base_frame, rule_codes, rules

t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


train, test = load()
y = train[TARGET].to_numpy()
N = len(y)
stack = np.load(next(INPUT.rglob("oof_stack_ext_llr.npy"))).astype(np.float64)
O = np.load(next(INPUT.rglob("O.npy")), mmap_mode="r")
info = pd.read_csv(next(p for p in INPUT.rglob("members.csv") if (p.parent / "O.npy").exists()))
log("stack AUC pooled", round(roc_auc_score(y, stack), 6), "members", O.shape)


def rank(v):
    return pd.Series(v).rank().to_numpy() / len(v)


# 1. noise of a leaderboard gap
rng = np.random.default_rng(42)
pick = np.r_[info.auc.nlargest(15).index, rng.choice(info.index[info.auc > 0.834], 25, replace=False)]
P = [np.array(O[:, j], dtype=np.float32) for j in dict.fromkeys(pick)]
names = [info.name[j] for j in dict.fromkeys(pick)]
rs = rank(stack)
rows = {n: {"cv_gap": (roc_auc_score(y, p) - roc_auc_score(y, stack)) * 1e5,
            "1-rho_1e5": (1 - np.corrcoef(rank(p), rs)[0, 1]) * 1e5} for n, p in zip(names, P)}
for size, lab in ((60000, "public"), (240000, "private")):
    D = []
    for _ in range(60 if size < 1e5 else 30):
        i = rng.choice(N, size, replace=False)
        b = roc_auc_score(y[i], stack[i])
        D.append([roc_auc_score(y[i], p[i]) - b for p in P])
    sd = np.std(D, axis=0, ddof=1) * 1e5 / np.sqrt(1 - size / N)
    for n, s in zip(names, sd):
        rows[n][f"sd_{lab}"] = s
tab = pd.DataFrame(rows).T
tab["z_of_+61"] = (61 - tab.cv_gap) / tab.sd_public
print(tab.sort_values("1-rho_1e5").round(1).to_string(), flush=True)
log("noise done (gaps and sd in 1e-5 AUC, sd corrected for drawing without replacement)")

# 2. seeds of one generative transformer
fam = {"goodpjw e20+big": info.index[info.name.str.contains("goodpjw2008_gtf_")],
       "all 5-fold gentf": info.index[info.name.str.contains("gen_tf_|goodpjw2008_gtf_") & ~info.name.str.contains("bag")],
       "samet orders": info.index[info.name.str.contains("samet_fo10")]}
for lab, idx in fam.items():
    G = np.array(O[:, list(idx)], dtype=np.float32)
    out = []
    for k in (1, 2, 3, 4, 6, 8, 12, 16, 20):
        if k > len(idx):
            break
        sets = [rng.choice(len(idx), k, replace=False) for _ in range(8 if k < len(idx) else 1)]
        out.append(f"k={k}: {np.mean([roc_auc_score(y, G[:, s].mean(1)) for s in sets]):.6f}")
    print(f"{lab} ({len(idx)})", "  ".join(out), flush=True)
log("seed curve done")

# 3. residual signal inside 10-fold blocks
blocks = [b for _, b in StratifiedKFold(10, shuffle=True, random_state=42).split(y, y)]
B, _ = base_frame(train, test)
R = rules(train)
tok = np.load(next(INPUT.rglob("fo10_tokllr_oof.npy"))).astype(np.float32)
ints = np.column_stack([np.round(train[c] * 10).astype(int) // 10 for c in FLOAT_COLS]
                       + [train[c] for c in INT_COLS if c != "monthly_income"] + [train.monthly_income // 500]
                       + [pd.factorize(train[c])[0] for c in CAT_COLS + FLAG_COLS])
digits = np.column_stack([np.round(train[c] * 10).astype(int) % 10 for c in FLOAT_COLS]
                         + [train.monthly_income % 10, train.monthly_income % 100])
strong = ["engagement_score", "burnout_score", "manager_support_score", "work_life_balance_score",
          "overtime_hours_per_week", "performance_rating", "salary_hike_pct", "perceived_ai_job_risk"]
q3 = np.column_stack([pd.qcut(train[c], 4, labels=False, duplicates="drop") for c in strong])
pairs = np.column_stack([q3[:, i] * 10 + q3[:, j] for i in range(len(strong)) for j in range(i)])
triples = np.column_stack([q3[:, i] * 100 + q3[:, j] * 10 + q3[:, k] for i in range(5) for j in range(i) for k in range(j)])


def hot(codes):
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, dtype=np.float32).fit_transform(codes)


def ridge_offset(X, yy, off, lam):
    """Logistic regression with a fixed offset and an L2 penalty, by Newton steps on the (small) feature set."""
    w, X = np.zeros(X.shape[1]), sp.csr_matrix(X)
    for _ in range(4):
        p = 1 / (1 + np.exp(-(off + X @ w)))
        H = (X.T @ X.multiply((p * (1 - p))[:, None])).toarray() + lam * np.eye(len(w))
        w -= np.linalg.solve(H, X.T @ (p - yy) + lam * w)
    return w


def linear_fix(X, lam):
    return lambda a, b, off: off[b] + X[b] @ ridge_offset(X[a], y[a], off[a], lam)


def sloped(codes, lam):
    """Lets the slope of the stack logit differ by cell: is the stack over- or under-confident somewhere?"""
    H = hot(codes)

    def f(a, b, off):
        z = (off - off[a].mean()) / off[a].std()
        X = sp.csr_matrix(H.multiply(z[:, None]))
        return off[b] + X[b] @ ridge_offset(X[a], y[a], off[a], lam)
    return f


def boosted(F, leaves):
    def f(a, b, off):
        p = dict(objective="binary", learning_rate=0.03, num_leaves=leaves, min_child_samples=500, feature_fraction=0.4,
                 lambda_l2=50.0, max_cat_to_onehot=64, verbose=-1, seed=42)
        m = lgb.train(p, lgb.Dataset(F.iloc[a], y[a], init_score=off[a]), 120)
        return off[b] + m.predict(F.iloc[b], raw_score=True)
    return f


T39 = pd.DataFrame(tok, columns=[f"t{j}" for j in range(tok.shape[1])])
TZ = sp.csr_matrix((tok - tok.mean(0)) / (tok.std(0) + 1e-6))
tests = {"whole-number cells": linear_fix(hot(ints), 300), "decimal digits": linear_fix(hot(digits), 300),
         "career-rule gaps": linear_fix(hot(rule_codes(train)), 300), "pair cells": linear_fix(hot(pairs), 1000),
         "triple cells": linear_fix(hot(triples), 1000), "slope by whole number": sloped(ints, 1000),
         "39 token ratios": linear_fix(TZ, 1000), "LightGBM raw+rules, 4 leaves": boosted(pd.concat([B, R], axis=1), 4),
         "LightGBM raw+rules, 15 leaves": boosted(pd.concat([B, R], axis=1), 15), "LightGBM token ratios, 4 leaves": boosted(T39, 4)}
bases = {"stack": stack}
j = info.index[info.name.str.contains("own_lgb_raw")]
if len(j):
    bases["control: own_lgb_raw"] = np.array(O[:, j[0]], dtype=np.float64)
for blab, s in bases.items():
    # calibrate to a logit: members are stored as logits or ratios
    z = (s - s.mean()) / s.std()
    off = np.zeros(N)
    for b in blocks:
        X = sp.csr_matrix(np.column_stack([np.ones(len(b)), z[b]]))
        off[b] = X @ ridge_offset(X, y[b].astype(float), np.zeros(len(b)), 1e-3)
    res = {}
    for lab, f in tests.items():
        d = []
        for b in blocks:
            s2 = np.zeros(N)
            for a, v in StratifiedKFold(5, shuffle=True, random_state=1).split(b, y[b]):
                s2[b[v]] = f(b[a], b[v], off)
            d.append((roc_auc_score(y[b], s2[b]) - roc_auc_score(y[b], off[b])) * 1e5)
        res[lab] = {"gain_1e5": np.mean(d), "se": np.std(d, ddof=1) / np.sqrt(10), "wins of 10": np.sum(np.array(d) > 0)}
        log(blab, lab, {k: round(float(v), 1) for k, v in res[lab].items()})
    print(f"\non top of {blab}\n", pd.DataFrame(res).T.round(1).to_string(), flush=True)
print(f"{sys.argv[1]} OOF probe done")
