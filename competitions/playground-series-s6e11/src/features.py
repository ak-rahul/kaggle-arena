"""Feature builders. All of them use only inputs, or labels from the original dataset,
so they're safe to build once over train+test (no fold leakage on competition labels)."""
import numpy as np
import pandas as pd

from common import BOOL_COLS, CAT_COLS, FEATURES, TARGET


def add_orig_te(train, test, orig, cols=FEATURES, a=20.0):
    """Smoothed fraud rate of each value in the original dataset."""
    prior, new = orig[TARGET].mean(), []
    for c in cols:
        g = orig.groupby(c)[TARGET].agg(["sum", "count"])
        rate = (g["sum"] + a * prior) / (g["count"] + a)
        for df in (train, test, orig):
            df[f"ote_{c}"] = df[c].map(rate).astype(float).fillna(prior)
        new.append(f"ote_{c}")
    return new


def add_counts(train, test, orig, cols=FEATURES):
    """How often each value occurs across train+test+orig."""
    allx = pd.concat([train[cols], test[cols], orig[cols]])
    new = []
    for c in cols:
        vc = allx[c].value_counts()
        for df in (train, test, orig):
            df[f"cnt_{c}"] = df[c].map(vc).astype(float)
        new.append(f"cnt_{c}")
    return new


def add_domain(train, test, orig):
    """Hand-built risk features."""
    for df in (train, test, orig):
        df["risk_flags"] = df[BOOL_COLS].sum(axis=1) + (df["cvv_retry_count"] > 0) \
            + (df["auth_method"] == "No Authentication")
        df["amt_to_balance"] = df["amount_usd"] / (df["account_balance_usd"] + 1)
        df["log_amount"] = np.log1p(df["amount_usd"])
        df["night"] = df["time_of_day_hour"].isin([0, 1, 2, 3, 4, 5]).astype(np.int8)
        df["txn_per_hour"] = df["txn_count_last_24h"] / (df["hours_since_last_txn"] + 0.1)
    return ["risk_flags", "amt_to_balance", "log_amount", "night", "txn_per_hour"]


FLOAT_COLS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km",
              "account_balance_usd", "velocity_score", "merchant_risk_score"]
NUM_COLS_ALL = FLOAT_COLS + ["txn_count_last_24h", "card_age_months", "customer_age"]
PAIRS = [("auth_method", "merchant_category"), ("auth_method", "cvv_retry_count"),
         ("merchant_category", "channel"), ("auth_method", "channel"),
         ("cvv_retry_count", "is_new_merchant"), ("merchant_category", "is_new_merchant")]


def te_keys(df, digits=False):
    """Grouping keys for target encoding: exact values of every column, integer and
    two-digit decimal parts of float columns, and a few categorical pairs.
    digits=True adds each decimal digit floor(x/10**p) mod 10 (p=-2..3) of every numeric
    column, alone and as a leading-digits prefix floor(x/10**p): the synthetic generator
    leaves fraud signal in individual digits."""
    k = {}
    if digits:
        for c in NUM_COLS_ALL:
            x = np.round(df[c].astype(float) * 100).astype(np.int64)  # value in cents
            for p in range(-2, 4):
                s = 10 ** (p + 2)
                k[f"{c}_d{p}"] = (x // s) % 10
                if p > -2:  # p=-2 prefix is the exact value, already a key
                    k[f"{c}_lead{p}"] = x // s
    for c in FEATURES:
        k[c] = df[c].astype(str) if c in CAT_COLS else df[c]
    for c in FLOAT_COLS:
        x = df[c].astype(float)
        k[f"{c}_int"] = np.floor(x)
        k[f"{c}_dec"] = np.round((x - np.floor(x)) * 100).astype(int)
    for a, b in PAIRS:
        k[f"{a}__{b}"] = df[a].astype(str) + "|" + df[b].astype(str)
    return pd.DataFrame(k, index=df.index)


def _rate(key, y, prior, a):
    g = pd.DataFrame({"k": key.values, "y": y}).groupby("k")["y"].agg(["sum", "count"])
    return (g["sum"] + a * prior) / (g["count"] + a)


def fold_te(keys_tr, y_tr, keys_apply, a=20.0, inner=5, seed=42):
    """Target encoding inside one outer fold.

    Training rows get inner out-of-fold encodings, so no row sees its own label.
    Every frame in keys_apply (validation, test) gets encodings fitted on all of keys_tr.
    Returns (train_te, [apply_te, ...]) as float32 DataFrames named te_<key>.
    """
    from sklearn.model_selection import StratifiedKFold
    prior = y_tr.mean()
    cols = list(keys_tr.columns)
    tr_out = np.zeros((len(keys_tr), len(cols)), dtype=np.float32)
    skf = StratifiedKFold(inner, shuffle=True, random_state=seed)
    for itr, iva in skf.split(keys_tr, y_tr):
        for j, c in enumerate(cols):
            r = _rate(keys_tr[c].iloc[itr], y_tr[itr], prior, a)
            tr_out[iva, j] = keys_tr[c].iloc[iva].map(r).fillna(prior).values
    rates = {c: _rate(keys_tr[c], y_tr, prior, a) for c in cols}
    outs = []
    for kd in keys_apply:
        o = np.zeros((len(kd), len(cols)), dtype=np.float32)
        for j, c in enumerate(cols):
            o[:, j] = kd[c].map(rates[c]).fillna(prior).values
        outs.append(o)
    names = [f"te_{c}" for c in cols]
    return (pd.DataFrame(tr_out, columns=names, index=keys_tr.index),
            [pd.DataFrame(o, columns=names, index=kd.index) for o, kd in zip(outs, keys_apply)])


def as_category(train, test, orig, cols=CAT_COLS):
    for c in cols:
        cats = sorted(pd.concat([train[c], test[c]]).unique())
        for df in (train, test, orig):
            df[c] = pd.Categorical(df[c], categories=cats)


def build(train, test, orig, spec):
    """spec: set of feature-group names. Returns feature list."""
    feats = list(FEATURES)
    if "domain" in spec:
        feats += add_domain(train, test, orig)
    if "ote" in spec:
        feats += add_orig_te(train, test, orig)
    if "cnt" in spec:
        feats += add_counts(train, test, orig)
    as_category(train, test, orig)
    return feats
