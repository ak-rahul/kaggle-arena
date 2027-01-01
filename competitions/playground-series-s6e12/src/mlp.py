"""RealMLP (pytabkit) on the fixed 5 folds. Needs internet (installs pytabkit); a GPU, or --device cpu (slow):

  kaggle_run.py push mlp.py --gpu --internet -- realmlp --seeds 42

Recipe (features, in-fold TE, settings) from Vladimir Demidov's public notebook
"PS|S6|E12: RealMLP - PyTabKit", rewritten here. Change: a fixed 3 epochs on the last epoch;
the scored fold is passed only for the per-epoch log, never to pick an epoch.
"""
import argparse
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import CAT_COLS, FLAG_COLS, FLOAT_COLS, INT_COLS, NUM_COLS, TARGET, folds, load, save_preds

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--seeds", type=int, nargs="+", default=[42])
ap.add_argument("--device", default="cuda", help="cuda or cpu")
args = ap.parse_args()

UV = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]
if not shutil.which("uv"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=False)
subprocess.run(UV + ["pip", "install", "--system", "-q", "--python", sys.executable, "pytabkit"], check=True)

import torch  # noqa: E402
from pytabkit import RealMLP_TD_Classifier  # noqa: E402
from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder  # noqa: E402

train, test = load()
y = train[TARGET].to_numpy()
fold = folds(y)


def frame(df):
    out = df[NUM_COLS + FLAG_COLS + CAT_COLS].copy()
    for c in CAT_COLS:
        out[c] = out[c].astype(object)
    return out


XA, XT = frame(train), frame(test)
# integer part of every numeric column as a category code, coded on train (unseen test values -> -1)
for c in NUM_COLS:
    codes, uniq = np.floor(XA[c]).factorize()
    XA[f"{c}_code_"] = pd.Series(codes, index=XA.index).astype("category")
    XT[f"{c}_code_"] = pd.Series(pd.Categorical(np.floor(XT[c]), categories=uniq).codes, index=XT.index).astype("category")
# income in 400 quantile bins, edges from train
kb = KBinsDiscretizer(n_bins=400, encode="ordinal", strategy="quantile", subsample=None)
XA["income_bin_"] = pd.Series(kb.fit_transform(XA[["monthly_income"]]).ravel().astype(np.int64), index=XA.index).astype("category")
XT["income_bin_"] = pd.Series(kb.transform(XT[["monthly_income"]]).ravel().astype(np.int64), index=XT.index).astype("category")

SCORES = ["overtime_hours_per_week", "manager_support_score", "burnout_score", "engagement_score",
          "work_life_balance_score", "last_review_score", "perceived_ai_job_risk"]
TE_COLS = INT_COLS + [f"{c}_code_" for c in FLOAT_COLS] + SCORES + CAT_COLS + FLAG_COLS + ["income_bin_"]

PARAMS = dict(
    verbosity=1, val_metric_name="1-auc_ovr", device=args.device,
    n_ens=8, n_epochs=3, batch_size=288, use_early_stopping=False, stop_epoch=3,
    lr=0.073, wd=0.038, sq_mom=0.988, lr_sched="flat_anneal", wd_sched="cos_log_15", first_layer_lr_factor=0.25,
    embedding_size=5, max_one_hot_cat_size=16, hidden_sizes=[512, 256, 128], act="silu",
    p_drop=0.05, p_drop_sched="pow5", plr_hidden_1=16, plr_hidden_2=8, plr_act_name="gelu",
    plr_lr_factor=0.1151, plr_sigma=0.75, ls_eps=0.01, ls_eps_sched="sqrt_cos", add_front_scale=False,
    bias_init_mode="neg-uniform-dynamic-2",
    tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"],
)


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


K, t0 = fold.max() + 1, time.time()
oof, pred = np.zeros(len(y)), np.zeros(len(test))
for seed in args.seeds:
    o, t = np.zeros(len(y)), np.zeros(len(test))
    for k in range(K):
        random.seed(seed * 100 + k)
        np.random.seed(seed * 100 + k)
        torch.manual_seed(seed * 100 + k)
        tr, va = fold != k, fold == k
        Xtr, Xva, Xte = XA[tr].copy(), XA[va].copy(), XT.copy()
        te = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=seed)  # inner folds on training rows
        names = [f"_{c}TE" for c in TE_COLS]
        Xtr[names] = te.fit_transform(Xtr[TE_COLS], y[tr])
        Xva[names], Xte[names] = te.transform(Xva[TE_COLS]), te.transform(Xte[TE_COLS])
        m = RealMLP_TD_Classifier(**PARAMS, random_state=seed)
        m.fit(Xtr, y[tr], Xva, y[va])  # stop_epoch fixes the epoch: validation never picks one
        o[va] = m.predict_proba(Xva)[:, 1]
        t += m.predict_proba(Xte)[:, 1] / K
        print(f"seed {seed} fold {k}: {roc_auc_score(y[va], o[va]):.5f} {time.time() - t0:.0f}s", flush=True)
        torch.cuda.empty_cache()
    print(f"seed {seed} OOF AUC {roc_auc_score(y, o):.5f}", flush=True)
    oof += logit(o) / len(args.seeds)
    pred += logit(t) / len(args.seeds)
print(f"{args.name} OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
save_preds(args.name, oof, pred)  # logits, mean over seeds
