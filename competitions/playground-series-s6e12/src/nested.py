"""Clean test bed for the stacker: 23 cheap members refitted inside one outer fold.

  kaggle_run.py push nested.py -- nested_k0 --outer 0

Public out-of-fold files share one split, so they cannot show how a stack behaves on rows no
member has seen. Here outer fold k plays the test set: every member is trained on the other four
folds only, with its own inner 5 folds. Output nested_kK.npz holds, per member, the inner
out-of-fold logits of the training rows (what a stacker learns from) and the mean logit of the five
inner models on the held-out fold (what a stacker is applied to, like real test predictions).
stack_lab.py compares stackers on these files.
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import TARGET, WORK, folds, load
from features import base_frame, fold_te, glm_fit, glm_inputs, glm_te_margins, key_codes, pair_codes, rules

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--outer", type=int, required=True)
args = ap.parse_args()

train, _ = load()
y, t0 = train[TARGET].to_numpy(), time.time()
fold = folds(y)
hold = np.where(fold == args.outer)[0]
fit_rows = np.where(fold != args.outer)[0]
A = pd.concat([base_frame(train, train)[0], rules(train)], axis=1)
raw_cols = list(A.columns)
codes, _, sizes, knames = key_codes(train, train)
pcodes, _ = pair_codes(train, train)
psizes = pcodes.max(0) + 1
gcodes, _, gnum, _ = glm_inputs(train, train)
hcodes, _, hnum, _ = glm_inputs(train, train, pairs=True)

# name: (library, columns, start margin, depth or leaves, learning rate, rounds, seed)
TREES = {
    "xgb_te_d3": ("xgb", "te", None, 3, 0.05, 1600, 1), "xgb_te_d2": ("xgb", "te", None, 2, 0.08, 2000, 1),
    "xgb_te_d5": ("xgb", "te", None, 5, 0.04, 700, 1), "xgb_raw_d3": ("xgb", "raw", None, 3, 0.08, 1600, 1),
    "xgb_raw_d6": ("xgb", "raw", None, 6, 0.04, 600, 1), "xgb_teonly_d3": ("xgb", "teonly", None, 3, 0.05, 1600, 1),
    "xgb_te_d3_s2": ("xgb", "te", None, 3, 0.05, 1600, 2), "xgb_g_d3": ("xgb", "te", "g", 3, 0.04, 1200, 1),
    "xgb_gp_d3": ("xgb", "te", "gp", 3, 0.04, 1200, 1), "xgb_gp_d3_s2": ("xgb", "te", "gp", 3, 0.04, 1200, 2),
    "xgb_gp_raw_d4": ("xgb", "raw", "gp", 4, 0.04, 700, 1), "xgb_hot_d3": ("xgb", "raw", "hot", 3, 0.04, 700, 1),
    "lgb_te_l3": ("lgb", "te", None, 3, 0.08, 2500, 1), "lgb_te_l15": ("lgb", "te", None, 15, 0.04, 800, 1),
    "lgb_raw_l31": ("lgb", "raw", None, 31, 0.05, 600, 1), "lgb_raw_l5": ("lgb", "raw", None, 5, 0.08, 1500, 1),
    "lgb_gp_l4": ("lgb", "te", "gp", 4, 0.06, 1500, 1),
}
NAMES = ["nb", "glm_te", "glm_te_pairs", "glm_hot_c10", "glm_hot_c02", "glm_hot_pairs", *TREES]
NAMES.remove("xgb_hot_d3")  # its start would need a second level of cross-fitting
TREES.pop("xgb_hot_d3")


def tree(spec, X, yy, m0, Xv, mv):
    lib, _, _, size, lr, rounds, seed = spec
    if lib == "xgb":
        import xgboost as xgb
        p = dict(objective="binary:logistic", learning_rate=lr, max_depth=size, min_child_weight=5, subsample=0.8,
                 colsample_bytree=0.5, reg_lambda=1.0, tree_method="hist", max_cat_to_onehot=64, seed=seed)
        m = xgb.train(p, xgb.DMatrix(X, yy, base_margin=m0, enable_categorical=True), rounds)
        return m.predict(xgb.DMatrix(Xv, base_margin=mv, enable_categorical=True), output_margin=True)
    import lightgbm as lgb
    p = dict(objective="binary", learning_rate=lr, num_leaves=size, min_child_samples=100, feature_fraction=0.5,
             bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_cat_to_onehot=64, cat_smooth=10, verbose=-1,
             seed=seed)
    m = lgb.train(p, lgb.Dataset(X, yy, init_score=m0), rounds)
    return m.predict(Xv, raw_score=True) + (0 if mv is None else mv)


def naive_bayes(c, yy, cv, a=5.0):
    out = np.zeros(len(cv))
    for j, n in enumerate(sizes):
        if knames[j].startswith("v_"):
            p1 = np.bincount(c[:, j], weights=yy, minlength=n) + a / n
            p0 = np.bincount(c[:, j], weights=1 - yy, minlength=n) + a / n
            out += (np.log(p1 / p1.sum()) - np.log(p0 / p0.sum()))[cv[:, j]]
    return out


oof = np.zeros((len(fit_rows), len(NAMES)), np.float32)
bag = np.zeros((len(hold), len(NAMES)))
yf = y[fit_rows]
for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(yf, yf)):
    tr, va = fit_rows[a], fit_rows[b]
    ap_rows = np.concatenate([va, hold])  # predict inner validation and outer fold together
    P = {"nb": naive_bayes(codes[tr], y[tr], codes[ap_rows])}
    te_a, (te_b,) = fold_te(codes[tr], y[tr], [codes[ap_rows]], sizes)
    pt_a, (pt_b,) = fold_te(pcodes[tr], y[tr], [pcodes[ap_rows]], psizes)
    cols, pcols = [f"te_{n}" for n in knames], [f"te_pair{j}" for j in range(pt_a.shape[1])]
    X = pd.concat([A.iloc[tr].reset_index(drop=True), pd.DataFrame(te_a, columns=cols)], axis=1)
    V = pd.concat([A.iloc[ap_rows].reset_index(drop=True), pd.DataFrame(te_b, columns=cols)], axis=1)
    m0, mv = {None: None}, {None: None}
    m0["g"], (mv["g"],) = glm_te_margins(X, y[tr], [V])
    m0["gp"], (mv["gp"],) = glm_te_margins(pd.concat([X, pd.DataFrame(pt_a, columns=pcols)], axis=1), y[tr],
                                           [pd.concat([V, pd.DataFrame(pt_b, columns=pcols)], axis=1)])
    P["glm_te"], P["glm_te_pairs"] = mv["g"], mv["gp"]
    P["glm_hot_c10"], = glm_fit(gcodes[tr], gnum[tr], y[tr], [(gcodes[ap_rows], gnum[ap_rows])], C=0.1)
    P["glm_hot_c02"], = glm_fit(gcodes[tr], gnum[tr], y[tr], [(gcodes[ap_rows], gnum[ap_rows])], C=0.02)
    P["glm_hot_pairs"], = glm_fit(hcodes[tr], hnum[tr], y[tr], [(hcodes[ap_rows], hnum[ap_rows])], C=0.05)
    print(f"inner {i}: GLMs done {time.time() - t0:.0f}s", flush=True)
    use = {"raw": raw_cols, "te": raw_cols + cols, "teonly": cols}
    for n, s in TREES.items():
        P[n] = tree(s, X[use[s[1]]], y[tr], m0[s[2]], V[use[s[1]]], mv[s[2]])
    for j, n in enumerate(NAMES):
        oof[b, j] = P[n][:len(va)]
        bag[:, j] += P[n][len(va):] / 5
    print(f"inner {i}: {time.time() - t0:.0f}s", flush=True)
for j, n in enumerate(NAMES):
    print(f"{n:15s} inner OOF {roc_auc_score(yf, oof[:, j]):.5f}  bag on outer fold {roc_auc_score(y[hold], bag[:, j]):.5f}")
np.savez(WORK / f"nested_k{args.outer}.npz", oof=oof, bag=bag.astype(np.float32), y_fit=yf, y_hold=y[hold],
         fit_rows=fit_rows, hold=hold, names=np.array(NAMES))
print(f"{args.name} OOF files written, {len(NAMES)} members", flush=True)
