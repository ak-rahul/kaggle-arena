"""5-fold GBDT with OOF + test predictions. Pushed to Kaggle with kaggle_run.py.

  gbdt.py NAME --model lgb|xgb|cat [--feats domain,ote,cnt] [--te [--digits]]
               [--leaves 63] [--depth 6] [--lr 0.03] [--seed 42] [--gpu]
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import CAT_COLS, TARGET, folds, load, save_preds
from features import build, fold_te, te_keys

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--model", default="lgb", choices=["lgb", "xgb", "cat"])
ap.add_argument("--feats", default="")
ap.add_argument("--te", action="store_true", help="in-fold target encoding of values/parts/pairs")
ap.add_argument("--digits", action="store_true", help="add digit keys to --te")
ap.add_argument("--lr", type=float, default=0.03)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--gpu", action="store_true")
ap.add_argument("--leaves", type=int, default=63, help="LightGBM num_leaves")
ap.add_argument("--depth", type=int, default=6, help="XGBoost/CatBoost depth")
args = ap.parse_args()

train, test, orig = load()
feats = build(train, test, orig, set(filter(None, args.feats.split(","))))
y = train[TARGET].values
fold = folds(y)
K = fold.max() + 1


def fit_predict(Xtr, ytr, Xva, yva, Xte):
    if args.model == "lgb":
        import lightgbm as lgb
        p = dict(objective="binary", metric="auc", learning_rate=args.lr, num_leaves=args.leaves,
                 min_child_samples=100, feature_fraction=0.7, bagging_fraction=0.8,
                 bagging_freq=1, lambda_l2=5.0, verbose=-1, seed=args.seed,
                 cat_smooth=20, max_cat_to_onehot=8)
        m = lgb.train(p, lgb.Dataset(Xtr, ytr), 20000, valid_sets=[lgb.Dataset(Xva, yva)],
                      callbacks=[lgb.early_stopping(300, verbose=False)])
        it = m.best_iteration
        return m.predict(Xva, num_iteration=it), m.predict(Xte, num_iteration=it), it
    if args.model == "xgb":
        import xgboost as xgb
        p = dict(objective="binary:logistic", eval_metric="auc", learning_rate=args.lr,
                 max_depth=args.depth, min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
                 reg_lambda=5.0, tree_method="hist", max_cat_to_onehot=8, seed=args.seed,
                 device="cuda" if args.gpu else "cpu")
        dtr = xgb.DMatrix(Xtr, ytr, enable_categorical=True)
        dva = xgb.DMatrix(Xva, yva, enable_categorical=True)
        m = xgb.train(p, dtr, 20000, evals=[(dva, "va")], early_stopping_rounds=300,
                      verbose_eval=False)
        r = (0, m.best_iteration + 1)
        return (m.predict(dva, iteration_range=r),
                m.predict(xgb.DMatrix(Xte, enable_categorical=True), iteration_range=r),
                m.best_iteration)
    from catboost import CatBoostClassifier, Pool
    cats = [f for f in Xtr.columns if f in CAT_COLS]
    conv = lambda X: X.assign(**{c: X[c].astype(str) for c in cats})
    m = CatBoostClassifier(iterations=20000, learning_rate=args.lr, depth=args.depth, l2_leaf_reg=5,
                           eval_metric="AUC", od_type="Iter", od_wait=300, random_seed=args.seed,
                           task_type="GPU" if args.gpu else "CPU", verbose=0)
    m.fit(Pool(conv(Xtr), ytr, cat_features=cats), eval_set=Pool(conv(Xva), yva, cat_features=cats),
          use_best_model=True)
    return (m.predict_proba(conv(Xva))[:, 1], m.predict_proba(conv(Xte))[:, 1],
            m.get_best_iteration())


if args.te:
    keys_train, keys_test = te_keys(train, args.digits), te_keys(test, args.digits)

oof, pred, t0 = np.zeros(len(train)), np.zeros(len(test)), time.time()
for k in range(K):
    tr, va = fold != k, fold == k
    Xtr, ytr = train.loc[tr, feats], y[tr]
    Xva, Xte = train.loc[va, feats], test[feats]
    if args.te:
        te_tr, (te_va, te_te) = fold_te(keys_train[tr], ytr, [keys_train[va], keys_test])
        Xtr, Xva, Xte = (pd.concat([a, b], axis=1) for a, b in
                         ((Xtr, te_tr), (Xva, te_va), (Xte, te_te)))
        if k == 0:
            print(f"{Xtr.shape[1]} features after TE ({time.time()-t0:.0f}s)", flush=True)
    oof[va], p, it = fit_predict(Xtr, ytr, Xva, y[va], Xte)
    pred += p / K
    print(f"fold {k}: {roc_auc_score(y[va], oof[va]):.5f} iters {it} {time.time()-t0:.0f}s", flush=True)

print(f"{args.name} OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
save_preds(args.name, oof, pred)
