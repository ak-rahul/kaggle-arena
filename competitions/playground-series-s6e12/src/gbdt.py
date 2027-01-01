"""5-fold GBDT with OOF + test predictions. Pushed to Kaggle with kaggle_run.py.

  gbdt.py NAME --model lgb|xgb|cat [--te] [--rules] [--glm-init | --glm-te] [--glm-pairs] [--leaves 3] [--depth 2] [--lr 0.05]
               [--rounds 3000] [--seed 42] [--gpu]

--glm-init starts the trees from the sparse GLM's logit (glm.py), cross-fitted inside each outer
fold, so the trees model what the GLM misses. --glm-te (needs --te) instead starts them from a small
GLM on the in-fold TE columns (training rows carry inner out-of-fold rates, so the GLM is fitted on
them directly); with --glm-pairs it also gets TE of the PAIRS cells, which the trees do not see.

Rounds are fixed in advance (no early stopping on the scored fold). The log shows the pooled
OOF AUC at 40/60/80/100% of the rounds.
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import FEATURES, TARGET, folds, load, save_preds
from features import base_frame, fold_te, glm_cross_fit, glm_inputs, glm_te_margins, key_codes, orig_features, pair_codes, rules  # noqa: E501

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--model", default="lgb", choices=["lgb", "xgb", "cat"])
ap.add_argument("--te", action="store_true", help="in-fold target encoding of value keys")
ap.add_argument("--rules", action="store_true", help="career-timeline columns")
ap.add_argument("--glm-init", action="store_true", help="start from cross-fitted GLM logits")
ap.add_argument("--glm-te", action="store_true", help="start from a GLM on the TE columns")
ap.add_argument("--glm-pairs", action="store_true", help="GLM also gets PAIRS cells")
ap.add_argument("--orig", action="store_true", help="rates and kNN rates from the labelled original dataset")
ap.add_argument("--leaves", type=int, default=31, help="LightGBM num_leaves")
ap.add_argument("--depth", type=int, default=3, help="XGBoost / CatBoost depth")
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--rounds", type=int, default=1000)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--gpu", action="store_true")
args = ap.parse_args()
assert not (args.glm_te and args.glm_init) and (args.te or not args.glm_te)

train, test = load()
y = train[TARGET].to_numpy()
fold = folds(y)
XA, XT = base_frame(train, test)
if args.rules:
    XA, XT = pd.concat([XA, rules(train)], axis=1), pd.concat([XT, rules(test)], axis=1)
if args.orig:
    train, test, orig = load(original=True)
    assert set(orig.columns) >= set(FEATURES) | {TARGET}, set(FEATURES) - set(orig.columns)
    oa, ot = orig_features(train, test, orig)
    XA, XT = pd.concat([XA, oa], axis=1), pd.concat([XT, ot], axis=1)
    print("orig features", list(oa.columns)[-3:], [round(roc_auc_score(y, oa[c]), 5) for c in list(oa.columns)[-3:]])
if args.te:
    ctr, cte, sizes, names = key_codes(train, test)
if args.glm_init:
    gtr, gte, ntr, nte = glm_inputs(train, test, args.glm_pairs)
if args.glm_te and args.glm_pairs:
    ptr, pte = pair_codes(train, test)
    psizes = np.maximum(ptr.max(0), pte.max(0)) + 1
marks = [int(args.rounds * f) for f in (0.4, 0.6, 0.8, 1.0)]


def fit(X, yy, m0):
    """Train from margin m0 and return a function (frame, margin, rounds) -> logits."""
    if args.model == "lgb":
        import lightgbm as lgb
        p = dict(objective="binary", learning_rate=args.lr, num_leaves=args.leaves, min_child_samples=100,
                 feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                 max_cat_to_onehot=64, cat_smooth=10, verbose=-1, seed=args.seed)
        m = lgb.train(p, lgb.Dataset(X, yy, init_score=m0), args.rounds)
        return lambda Z, mz, r: m.predict(Z, num_iteration=r, raw_score=True) + (0 if mz is None else mz)
    if args.model == "cat":
        from catboost import CatBoostClassifier, Pool
        cats = [c for c in X.columns if str(X[c].dtype) == "category"]
        m = CatBoostClassifier(iterations=args.rounds, learning_rate=args.lr, depth=args.depth, l2_leaf_reg=3,
                               rsm=0.5, random_seed=args.seed, verbose=0, thread_count=-1,
                               task_type="GPU" if args.gpu else "CPU")
        m.fit(Pool(X, yy, cat_features=cats, baseline=m0))
        return lambda Z, mz, r: (m.predict(Pool(Z, cat_features=cats), prediction_type="RawFormulaVal", ntree_end=r)
                                 + (0 if mz is None else mz))
    import xgboost as xgb
    p = dict(objective="binary:logistic", learning_rate=args.lr, max_depth=args.depth, min_child_weight=5,
             subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0, tree_method="hist", max_cat_to_onehot=64,
             seed=args.seed, device="cuda" if args.gpu else "cpu")
    m = xgb.train(p, xgb.DMatrix(X, yy, base_margin=m0, enable_categorical=True), args.rounds)
    return lambda Z, mz, r: m.predict(xgb.DMatrix(Z, base_margin=mz, enable_categorical=True),
                                      iteration_range=(0, r), output_margin=True)


def add_te(X, t):
    return pd.concat([X, pd.DataFrame(t, columns=[f"te_{n}" for n in names], index=X.index)], axis=1)


oof, pred, t0 = np.zeros((len(y), len(marks))), np.zeros(len(test)), time.time()
K = fold.max() + 1
for k in range(K):
    tr, va = fold != k, fold == k
    Xtr, Xva, Xte = XA[tr], XA[va], XT
    if args.te:
        a, (b, c) = fold_te(ctr[tr], y[tr], [ctr[va], cte], sizes)
        Xtr, Xva, Xte = add_te(Xtr, a), add_te(Xva, b), add_te(Xte, c)
    mtr = mva = mte = None
    if args.glm_init:
        mtr, (mva, mte) = glm_cross_fit(gtr[tr], ntr[tr], y[tr], [(gtr[va], ntr[va]), (gte, nte)])
        print(f"fold {k}: GLM {roc_auc_score(y[va], mva):.5f} {time.time() - t0:.0f}s", flush=True)
    if args.glm_te:
        G = [Xtr, Xva, Xte]
        if args.glm_pairs:
            pa, (pb, pc) = fold_te(ptr[tr], y[tr], [ptr[va], pte], psizes)
            G = [pd.concat([g, pd.DataFrame(v, columns=[f"te_pair{i}" for i in range(v.shape[1])], index=g.index)],
                           axis=1) for g, v in zip(G, (pa, pb, pc))]
        mtr, (mva, mte) = glm_te_margins(G[0], y[tr], G[1:])
        print(f"fold {k}: GLM {roc_auc_score(y[va], mva):.5f} {time.time() - t0:.0f}s", flush=True)
    f = fit(Xtr, y[tr], mtr)
    for j, r in enumerate(marks):
        oof[va, j] = f(Xva, mva, r)
    pred += f(Xte, mte, args.rounds) / K
    print(f"fold {k}: {[round(roc_auc_score(y[va], oof[va, j]), 5) for j in range(len(marks))]} "
          f"{Xtr.shape[1]} columns {time.time() - t0:.0f}s", flush=True)
print("pooled by rounds", {r: round(roc_auc_score(y, oof[:, j]), 5) for j, r in enumerate(marks)})
print(f"{args.name} OOF AUC {roc_auc_score(y, oof[:, -1]):.5f}", flush=True)
save_preds(args.name, oof[:, -1], pred)  # logits
