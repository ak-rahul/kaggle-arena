"""Shared data loading, folds and OOF helpers for experiment scripts."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ON_KAGGLE = Path("/kaggle/input").exists()
if ON_KAGGLE:
    _inp = Path("/kaggle/input")
    DATA = next(_inp.rglob("train.csv")).parent
    ORIG_CSV = next(_inp.rglob("credit_card_fraud_2026.csv"))
    WORK = Path("/kaggle/working")
else:
    DATA = Path(__file__).resolve().parents[1] / "data"
    ORIG_CSV = DATA / "original" / "credit_card_fraud_2026.csv"
    WORK = DATA / "work"
WORK.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5
TARGET = "is_fraud"

CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL_COLS = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
             "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
NUM_COLS = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
            "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
            "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score",
            "prior_disputes"]
FEATURES = NUM_COLS + CAT_COLS + BOOL_COLS


def _clean(df):
    df = df.copy()
    for c in BOOL_COLS:
        df[c] = df[c].astype(str).str.lower().eq("true").astype(np.int8)
    return df


def load():
    """Return train, test, original with booleans as 0/1."""
    train = _clean(pd.read_csv(DATA / "train.csv"))
    test = _clean(pd.read_csv(DATA / "test.csv"))
    orig = _clean(pd.read_csv(ORIG_CSV))
    orig = orig.drop(columns=["transaction_id"])
    train[TARGET] = train[TARGET].astype(int)
    orig[TARGET] = orig[TARGET].astype(int)
    return train, test, orig


def folds(y):
    """Fixed fold ids so every model's OOF is comparable and blendable.

    Deterministic from SEED, so local runs and Kaggle kernels get identical folds.
    """
    f = np.zeros(len(y), dtype=np.int8)
    for i, (_, va) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(y, y)):
        f[va] = i
    return f


def save_preds(name, oof, test_pred):
    np.save(WORK / f"oof_{name}.npy", oof)
    np.save(WORK / f"test_{name}.npy", test_pred)
