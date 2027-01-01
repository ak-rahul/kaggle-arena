"""How far our stacks' test rankings are from the public files, and what the public stacks score.

  kaggle_run.py push compare.py --after s6e12-stack-bank-v1,OWNER/KERNEL,... -- compare_v1

Prints 1 - Spearman (1e-5) between every pair of test files, and for public stacks that publish
out-of-fold predictions their fold AUCs next to ours. Writes no submission.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import INPUT, TARGET, folds, load

train, test = load()
y = train[TARGET].to_numpy()
fold = folds(y)
T, O = {}, {}
for p in sorted(INPUT.rglob("*")):
    if "playground-series-s6e12/" in str(p) and p.name in ("train.csv", "test.csv", "sample_submission.csv"):
        continue
    src = next((s for s in p.parts if s.startswith(("s6e12", "narwhal", "employee"))), "")[:26]
    if p.name.startswith("submission") and p.suffix == ".csv":
        d = pd.read_csv(p)
        if len(d) == len(test):
            T[f"{src}/{p.stem[:34]}"] = d.set_index("id").iloc[:, -1].loc[test["id"]].to_numpy()
    elif p.suffix == ".npy" and (p.stem.startswith(("oof", "test"))):
        v = np.load(p)
        (O if len(v) == len(y) else T)[f"{src}/{p.stem}"] = v
for n, o in O.items():
    f = [roc_auc_score(y[fold == k], o[fold == k]) for k in range(5)]
    print(f"{n:62s} mean fold {np.mean(f):.6f}  {np.round(f, 5).tolist()}")
D = (1 - pd.DataFrame(T).rank().corr()) * 1e5
D.columns = range(len(D))
D.index = [f"{i:2d} {n}" for i, n in enumerate(D.index)]
pd.set_option("display.width", 250)
print(D.round(1).to_string())
print("compare OOF done")
