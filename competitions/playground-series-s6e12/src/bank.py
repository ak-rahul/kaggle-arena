"""Collect public and own single-model predictions into one checked bank of logits.

  kaggle_run.py push bank.py --data dariushafshar/s6e12-oof-super-bank,... --after ... -- bank_v1

Writes O.npy / T.npy (float32 logits, rows in train / test order, one column per member) and
members.csv (name, author, folds it was trained on, OOF AUC, test-over-OOF ratio).
Only single models enter. A member is dropped when its test file is on another scale than its OOF
file, when it copies an earlier member (r > 0.9999), or when the part of it that the other members
do not explain is over 1.5 times as large on test as out of fold (Davut Kursun's pair check: the
test file is then not the model the OOF file describes).
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import INPUT, TARGET, WORK, folds, load

t0 = time.time()
train, test = load()
y, fold = train[TARGET].to_numpy(), folds(train[TARGET].to_numpy())
N, M = len(train), len(test)


def log(*a):
    print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


def to_logit(v):
    v = np.asarray(v, dtype=np.float64).ravel()
    if v.min() >= 0 and v.max() <= 1:
        v = np.clip(v, 1e-7, 1 - 1e-7)
        v = np.log(v / (1 - v))
    return v


names, info, O, T, dropped = [], [], [], [], []


def add(name, author, split, o, t):
    o, t = to_logit(o), to_logit(t)
    if len(o) != N or len(t) != M or not (np.isfinite(o).all() and np.isfinite(t).all()) or o.std() == 0:
        return dropped.append((name, "bad shape or values"))
    if abs(t.mean() - o.mean()) > 0.35 * o.std() or not 0.7 < t.std() / o.std() < 1.4:
        return dropped.append((name, f"test scale: shift {t.mean() - o.mean():.2f} sd ratio {t.std() / o.std():.2f}"))
    names.append(name)
    info.append((name, author, split, roc_auc_score(y, o)))
    O.append(o.astype(np.float32))
    T.append(t.astype(np.float32))


def files(slug, pattern):
    return sorted(p for p in INPUT.rglob(pattern) if slug in str(p))


# our own members first, so that a public copy of ours would be the one dropped
OWN = ["glm_hot", "glm_pairs", "lgb_raw", "lgb_te_l3", "xgb_te_d3", "glmte_lgb_l4", "glmte_pairs_lgb_l4",
       "glmte_pairs_xgb_d3_r1600", "glmte_pairs_cat_d4", "glmte_pairs_orig_lgb_l4"]
for m in OWN:
    hit = files("s6e12", f"oof_{m}.npy")
    if not hit:
        dropped.append((m, "not attached"))
        continue
    add("own_" + m, "own", 5, np.load(hit[0]), np.load(hit[0].with_name(f"test_{m}.npy")))

sb = files("oof-super-bank", "members.csv")[0].parent
mem = pd.read_csv(sb / "members.csv")
for r in mem[mem.group.isin(["shared", "other_folds"])].itertuples():
    d = sb if r.group == "shared" else sb / "other_folds"
    add(r.name, str(r.original_author).split(" ")[0], 5 if r.group == "shared" else 10,
        np.load(d / "oof" / f"{r.name}.npy"), np.load(d / "test" / f"{r.name}.npy"))
log(f"super-bank read, {len(names)} members")

for s in ["fieldllr_lr", "fo10_csv", "fo10_driver", "fo10_perm", "fo10_rev"]:
    f = files("glmboost-token-te", f"{s}_oof.npy")[0]
    add(f"samet_{s}", "sametsssx", 10, np.load(f), np.load(f.with_name(f"{s}_test.npy")))
for f in files("attrition-v2-artifacts", "oof_*.npy"):
    t = f.with_name(f.name.replace("oof_", "test_"))
    if t.exists():
        add(f"sadam_{f.stem[4:]}", "sadamtorres", 5, np.load(f), np.load(t))
for f in files("golden-signal", "own_dfm_s0_oof.npy"):
    add("lucifer_dfm", "lucifer19", 5, np.load(f), np.load(f.with_name("own_dfm_s0_test.npy")))
for f in files("employee-attrition-single-xgb", "XGB3_18_oof.npy"):
    add("mikhail_xgb3_18", "mikhailnaumov", 5, np.load(f), np.load(f.with_name("XGB3_18_test.npy")))
for f in files("narwhal", "oof_narwhal.csv"):
    a = pd.read_csv(f).set_index("id").loc[train["id"]]
    b = pd.read_csv(f.with_name("test_members.csv")).set_index("id").loc[test["id"]]
    for c in ["halnet", "halnet_g"]:
        add(f"narwhal_{c}", "omralinovtllama", 5, a[c], b[c])

# members published after bank_v2: GPT-2 and larger generative transformers. exact: their fold column is our split
old, exact = set(names), set()


def same_split(f):
    """True if f cuts the rows into the same five folds as ours, whatever the folds are called."""
    return (pd.crosstab(np.asarray(f), fold).to_numpy() > 0).sum() == 5


def add_new(prefix, author, a, b, cols, f, split=5):
    ok = f is not None and same_split(f)
    for c in cols:
        add(f"{prefix}_{c}", author, split, a[c].to_numpy(), b[c].to_numpy())
        if ok:
            exact.add(f"{prefix}_{c}")
    log(f"{prefix}: {len(cols)} columns, folds {'equal to ours' if ok else 'NOT verified'}")


def by_id(f, ids):
    d = pd.read_csv(f) if f.suffix == ".csv" else pd.read_parquet(f)
    return d.set_index("id").loc[ids].reset_index()


for f in files("gpt2-fixed-order-oof", "gpt2_oof.parquet"):
    a = pd.read_parquet(f)
    add_new("vedant", "vedant26s", a, pd.read_parquet(f.with_name("gpt2_test.parquet")), ["gpt2_llr"], a["fold"])
for f in files("oof-judge", "base_oof.csv"):
    a, b = by_id(f, train["id"]), by_id(f.with_name("base_test.csv"), test["id"])
    add_new("judge", "next2060", a, b, ["gentf_fixed_bag4", "gentf_random", "gpt2"], a["fold"])
    a, b = by_id(f.with_name("gpt2_own_oof.csv"), train["id"]), by_id(f.with_name("gpt2_own_test.csv"), test["id"])
    add_new("judge_own", "next2060", a, b, ["gpt2_llr"], a["fold"])
for f in files("oof-18-models", "oof.parquet"):  # seeds after the first use other splits: never "exact"
    a, b = by_id(f, train["id"]), by_id(f.with_name("test.parquet"), test["id"])
    add_new("subodh", "subodhdahal", a, b, [c for c in a.columns if c != "id"], None)
for f in files("employee-attrition-oof-and-test-predictions", "predictions.parquet"):
    if f.parent.name == "oof":
        a, b = by_id(f, train["id"]), by_id(f.parent.parent / "test" / f.name, test["id"])
        add_new("manman", "manmandeai", a, b, [c for c in a.columns if c.startswith("gentf_large")], a["fold_id"])

O, T = np.column_stack(O), np.column_stack(T)
info = pd.DataFrame(info, columns=["name", "author", "split", "auc"])
log(f"{O.shape[1]} members read")

mu, sd = O.mean(0), O.std(0)
Z, ZT = (O - mu) / sd, (T - mu) / sd
R = (Z.T @ Z).astype(np.float64) / N
keep = []
for j in range(len(info)):
    twin = next((i for i in keep if R[i, j] > 0.9999), None)
    if twin is None:
        keep.append(j)
    else:
        dropped.append((info.name[j], f"copy of {info.name[twin]}"))
ZT -= ZT.mean(0)
RT = (ZT.T @ ZT).astype(np.float64) / M


def own_part_ratio(idx):
    """Size of what the other members do not explain of each member, test over OOF."""
    a, b = R[np.ix_(idx, idx)], RT[np.ix_(idx, idx)]
    B = np.linalg.inv(a + 1e-4 * np.eye(len(idx)))
    B = B / np.diag(B)
    return np.sqrt((B * (b @ B)).sum(0) / (B * (a @ B)).sum(0))


for _ in range(30):
    r = own_part_ratio(keep)
    j = int(np.argmax(r))
    if r[j] <= 1.5:
        break
    dropped.append((info.name[keep[j]], f"test file does not match its OOF file: ratio {r[j]:.2f}"))
    keep.pop(j)
info = info.loc[keep].assign(ratio=own_part_ratio(keep)).reset_index(drop=True)
O, T = O[:, keep], T[:, keep]
info["new"], info["exact"] = ~info["name"].isin(old), info["name"].isin(exact)
if info["new"].any():
    print(info[info["new"]].round(5).to_string())
np.save(WORK / "O.npy", O)
np.save(WORK / "T.npy", T)
info.to_csv(WORK / "members.csv", index=False)
pd.DataFrame(dropped, columns=["name", "why"]).to_csv(WORK / "dropped.csv", index=False)
for n, w in dropped:
    print("dropped", n, "|", w)
print(info.groupby(["author", "split"]).agg(n=("auc", "size"), best=("auc", "max"), ratio=("ratio", "median")).round(5).to_string())
print(info.sort_values("auc", ascending=False).head(25).round(5).to_string())
log(f"{sys.argv[1]} {O.shape[1]} members kept, best single OOF AUC {info.auc.max():.5f}")
