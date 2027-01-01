"""Feature builders. Keys and rule columns use inputs only; target encoding is fitted in-fold."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from common import CAT_COLS, FEATURES, FLAG_COLS, FLOAT_COLS, NUM_COLS, TARGET


def rules(df):
    """Career-timeline relations between columns."""
    d = pd.DataFrame(index=df.index)
    d["gap_age_exp"] = df["age"] - 20 - df["total_working_years"]
    d["gap_exp_tenure"] = df["total_working_years"] - df["years_at_company"]
    d["gap_tenure_promo"] = df["years_at_company"] - df["years_since_promotion"]
    d["promo_eq_tenure"] = (d["gap_tenure_promo"].abs() < 0.05).astype(np.int8)
    d["promo_gt_tenure"] = (d["gap_tenure_promo"] < -0.05).astype(np.int8)
    d["exp_at_cap"] = (d["gap_age_exp"].abs() < 0.05).astype(np.int8)
    return d


def rule_codes(df):
    """rules() as integers for one-hot encoding: gaps rounded to whole years."""
    return np.round(rules(df).to_numpy(dtype=float)).astype(np.int64)


def key_codes(train, test):
    """Integer codes of grouping keys, one column per key: the exact value of every column,
    the integer part and decimal digit of one-decimal columns, and the income cut into
    chunks. Codes are shared by train and test (no labels).
    Returns (codes_train, codes_test, sizes, names)."""
    a = pd.concat([train[FEATURES], test[FEATURES]], ignore_index=True)
    k = {f"v_{c}": a[c] for c in FEATURES}
    for c in FLOAT_COLS:
        x = np.round(a[c].to_numpy() * 10).astype(np.int64)
        k[f"i_{c}"], k[f"d_{c}"] = x // 10, x % 10
    v = a["monthly_income"].to_numpy().astype(np.int64)
    five = v >= 10000
    k["inc_lead3"] = np.where(five, v // 100, v // 10) + 100000 * five
    k["inc_tail"] = np.where(five, v % 100, v % 10) + 100 * five
    k["inc_100"], k["inc_1000"] = v // 100, v // 1000
    codes = np.column_stack([pd.factorize(pd.Series(np.asarray(s)))[0] for s in k.values()])
    return codes[:len(train)], codes[len(train):], codes.max(0) + 1, list(k)


def _rates(codes, y, sizes, a):
    prior, out = y.mean(), []
    for j, n in enumerate(sizes):
        s = np.bincount(codes[:, j], weights=y, minlength=n)
        c = np.bincount(codes[:, j], minlength=n)
        out.append((s + a * prior) / (c + a))
    return out


def _apply(codes, rates):
    return np.column_stack([r[codes[:, j]] for j, r in enumerate(rates)]).astype(np.float32)


def fold_te(codes_tr, y_tr, codes_apply, sizes, a=20.0, inner=5, seed=42):
    """Target encoding inside one outer fold. Training rows get inner out-of-fold rates, so no
    row sees its own label; the other frames get rates fitted on all of codes_tr."""
    out = np.zeros(codes_tr.shape, dtype=np.float32)
    for i, j in StratifiedKFold(inner, shuffle=True, random_state=seed).split(codes_tr, y_tr):
        out[j] = _apply(codes_tr[j], _rates(codes_tr[i], y_tr[i], sizes, a))
    full = _rates(codes_tr, y_tr, sizes, a)
    return out, [_apply(c, full) for c in codes_apply]


def base_frame(train, test):
    """Raw columns (categoricals as category dtype) for trees."""
    tr, te = train[FEATURES].copy(), test[FEATURES].copy()
    for c in CAT_COLS:
        cats = sorted(set(tr[c]) | set(te[c]))
        tr[c], te[c] = pd.Categorical(tr[c], cats), pd.Categorical(te[c], cats)
    return tr, te


# Pairs whose joint effect departs most from additive (megayak's list): "q:" = train decile,
# "i:" = integer part of a one-decimal column, otherwise the exact value.
PAIRS = [("i:engagement_score", "performance_rating"), ("i:salary_hike_pct", "i:engagement_score"),
         ("q:overtime_hours_per_week", "department"), ("q:overtime_hours_per_week", "i:work_life_balance_score"),
         ("i:manager_support_score", "performance_rating"), ("i:manager_support_score", "i:engagement_score"),
         ("q:overtime_hours_per_week", "job_role"), ("i:work_life_balance_score", "work_mode"),
         ("i:salary_hike_pct", "department"), ("i:salary_hike_pct", "job_role")]


def pair_codes(train, test):
    """Integer codes of the PAIRS cells, shared by train and test. Decile edges come from train only."""
    a = pd.concat([train[FEATURES], test[FEATURES]], ignore_index=True)

    def part(c):
        if c.startswith("q:"):
            edges = np.unique(np.quantile(train[c[2:]], np.linspace(0, 1, 11)[1:-1]))
            return np.searchsorted(edges, a[c[2:]].to_numpy(), side="right")
        if c.startswith("i:"):
            return np.round(a[c[2:]].to_numpy() * 10).astype(np.int64) // 10
        return pd.factorize(a[c])[0]

    codes = np.column_stack([pd.factorize(pd.Series(part(x).astype(str)) + "_" + pd.Series(part(y).astype(str)))[0]
                             for x, y in PAIRS])
    return codes[:len(train)], codes[len(train):]


def glm_inputs(train, test, pairs=False):
    """Integer codes (value keys + rule gaps [+ pair cells]) and numeric matrices for the sparse GLM."""
    ctr, cte, _, _ = key_codes(train, test)
    ctr, cte = np.hstack([ctr, rule_codes(train)]), np.hstack([cte, rule_codes(test)])
    if pairs:
        ptr, pte = pair_codes(train, test)
        ctr, cte = np.hstack([ctr, ptr]), np.hstack([cte, pte])
    return ctr, cte, train[NUM_COLS].to_numpy(dtype=float), test[NUM_COLS].to_numpy(dtype=float)


def glm_fit(c_tr, n_tr, y_tr, apply, C=0.1, min_freq=20):
    """Sparse logistic regression on one-hot codes plus splines, fitted on (c_tr, n_tr).
    apply is a list of (codes, numeric) pairs; returns their logits."""
    enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_freq,
                        dtype=np.float32).fit(c_tr)
    spl = SplineTransformer(n_knots=10, degree=3, knots="quantile").fit(n_tr)

    def design(c, n):
        return sp.hstack([enc.transform(c), sp.csr_matrix(spl.transform(n).astype(np.float32))]).tocsr()

    m = LogisticRegression(C=C, solver="liblinear", max_iter=500).fit(design(c_tr, n_tr), y_tr)
    return [m.decision_function(design(c, n)) for c, n in apply]


def glm_cross_fit(c_tr, n_tr, y_tr, apply, inner=5, seed=42, **kw):
    """GLM logits inside one outer fold. Training rows get inner out-of-fold logits, so no row's
    margin saw its own label; the apply frames get logits from a GLM fitted on all training rows."""
    out = np.zeros(len(y_tr))
    for i, j in StratifiedKFold(inner, shuffle=True, random_state=seed).split(c_tr, y_tr):
        out[j] = glm_fit(c_tr[i], n_tr[i], y_tr[i], [(c_tr[j], n_tr[j])], **kw)[0]
    return out, glm_fit(c_tr, n_tr, y_tr, apply, **kw)


def glm_te_margins(F_tr, y_tr, F_apply, C=1.0):
    """Small GLM on target-encoded columns. F_* hold te_* rates (training rows: inner out-of-fold),
    raw numeric and categorical columns. TE rates enter as standardised logits, income as log,
    categoricals one-hot. Returns logits for F_tr and each frame in F_apply."""
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    te = [c for c in F_tr.columns if c.startswith("te_")]
    num = [c for c in NUM_COLS if c != "monthly_income"] + ["uses_ai_tools_at_work"]
    lg = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
        ("te", make_pipeline(FunctionTransformer(lg), StandardScaler()), te),
        ("inc", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), ["monthly_income"]),
        ("num", StandardScaler(), num)])
    m = make_pipeline(pre, LogisticRegression(C=C, solver="lbfgs", max_iter=1000)).fit(F_tr, y_tr)
    return m.decision_function(F_tr), [m.decision_function(F) for F in F_apply]


def orig_features(train, test, orig, ks=(10, 50, 200), a=10.0):
    """Features from the labelled original dataset (public external data, its labels only):
    per-value attrition rate of every column in the original, and the attrition rate among each
    row's k nearest original rows (numeric columns scaled by the original's mean and std).
    Named te_o_* / te_knn* so the TE-GLM reads them as rates."""
    from sklearn.neighbors import NearestNeighbors
    yo = orig[TARGET].to_numpy().astype(float)
    prior, out = yo.mean(), []
    for df in (train, test):
        d = pd.DataFrame(index=df.index)
        for c in FEATURES:
            st = pd.DataFrame({"k": orig[c].astype(str), "y": yo}).groupby("k")["y"].agg(["sum", "count"])
            rate = (st["sum"] + a * prior) / (st["count"] + a)
            d[f"te_o_{c}"] = df[c].astype(str).map(rate).fillna(prior).to_numpy(dtype=np.float32)
        out.append(d)
    cols = NUM_COLS + FLAG_COLS
    mu, sd = orig[cols].mean(), orig[cols].std().replace(0, 1)
    nn = NearestNeighbors(n_neighbors=max(ks)).fit(((orig[cols] - mu) / sd).to_numpy())
    for d, df in zip(out, (train, test)):
        Z = ((df[cols] - mu) / sd).to_numpy()
        idx = np.vstack([nn.kneighbors(Z[i:i + 100000], return_distance=False) for i in range(0, len(Z), 100000)])
        for k in ks:
            d[f"te_knn{k}"] = ((yo[idx[:, :k]].sum(1) + a * prior) / (k + a)).astype(np.float32)
    return out
