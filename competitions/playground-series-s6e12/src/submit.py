"""Turn a stack's saved test logits into a submission file and check it. Submits nothing.

  kaggle_run.py push submit.py --after s6e12-stack-ext -- sub_stack_ext_llr --stack stack_ext_llr
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import INPUT, TARGET, WORK, data_dir, folds, load

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--stack", required=True)
args = ap.parse_args()

train, test = load()
y = train[TARGET].to_numpy()
fold = folds(y)
oof = np.load(next(INPUT.rglob(f"oof_{args.stack}.npy")))
logit = np.load(next(INPUT.rglob(f"test_{args.stack}.npy")))
auc = [roc_auc_score(y[fold == k], oof[fold == k]) for k in range(5)]
print(f"{args.stack}: mean fold AUC {np.mean(auc):.6f}, pooled {roc_auc_score(y, oof):.6f}, folds {np.round(auc, 5).tolist()}")

sample = pd.read_csv(data_dir() / "sample_submission.csv")
sub = pd.DataFrame({"id": test["id"], sample.columns[1]: 1 / (1 + np.exp(-logit))})
assert list(sub.columns) == list(sample.columns) and len(sub) == len(sample)
assert (sub["id"].to_numpy() == sample["id"].to_numpy()).all()
assert sub.iloc[:, 1].between(0, 1).all() and sub.iloc[:, 1].nunique() > 0.99 * len(sub)
sub.to_csv(WORK / f"{args.name}.csv", index=False)
print(sub.describe().to_string())
print(f"train rate {y.mean():.4f}, mean prediction on train {np.mean(1 / (1 + np.exp(-oof))):.4f}, on test {sub.iloc[:, 1].mean():.4f}")

mine = pd.Series(logit).rank()
for p in sorted(INPUT.rglob("*.csv")):
    if p.name.startswith("submission") and "competitions" not in str(p):
        d = pd.read_csv(p)
        if len(d) == len(test):
            r = mine.corr(d.set_index("id").iloc[:, -1].loc[test["id"]].reset_index(drop=True).rank())
            print(f"distance (1 - Spearman, 1e-5) {(1 - r) * 1e5:8.1f}  {'/'.join(p.parts[-2:])}")
print(f"{args.name} submission file written, OOF AUC {np.mean(auc):.6f}")
