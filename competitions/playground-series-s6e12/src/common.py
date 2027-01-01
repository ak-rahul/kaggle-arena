"""Shared data loading, folds and OOF helpers for experiment scripts."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
SEED = 42
N_FOLDS = 5
TARGET = "attrition"

CAT_COLS = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode"]
FLAG_COLS = ["uses_ai_tools_at_work"]
FLOAT_COLS = ["salary_hike_pct", "years_at_company", "total_working_years", "years_since_promotion",
              "overtime_hours_per_week", "manager_support_score", "burnout_score",
              "engagement_score", "work_life_balance_score", "last_review_score",
              "perceived_ai_job_risk"]  # written with one decimal
INT_COLS = ["age", "job_level", "monthly_income", "stock_option_level", "num_prior_companies",
            "commute_minutes", "business_travel_days_per_year", "training_hours",
            "performance_rating"]
NUM_COLS = FLOAT_COLS + INT_COLS
FEATURES = NUM_COLS + FLAG_COLS + CAT_COLS


def data_dir():
    return next(p.parent for p in INPUT.rglob("sample_submission.csv") if "s6e12" in str(p))


def _clean(df):
    df = df.copy()
    for c in FLAG_COLS:
        df[c] = df[c].astype(str).str.lower().eq("true").astype(np.int8)
    if TARGET in df:
        assert set(df[TARGET].unique()) == {"Yes", "No"}
        df[TARGET] = df[TARGET].eq("Yes").astype(int)
    return df


def load(original=False):
    """Return train, test (and the original dataset if asked) with 0/1 flags and target."""
    d = data_dir()
    out = [_clean(pd.read_csv(d / "train.csv")), _clean(pd.read_csv(d / "test.csv"))]
    assert set(out[1].columns) == {"id", *FEATURES}, set(out[1].columns) ^ {"id", *FEATURES}
    if original:
        out.append(_clean(pd.read_csv(next(INPUT.rglob("employee_attrition_hr_2026.csv")))))
    return out


def folds(y):
    """Fixed fold ids: the split the community's public OOF libraries use."""
    f = np.zeros(len(y), dtype=np.int8)
    for i, (_, va) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(y, y)):
        f[va] = i
    return f


def save_preds(name, oof, test_pred):
    np.save(WORK / f"oof_{name}.npy", oof)
    np.save(WORK / f"test_{name}.npy", test_pred)
