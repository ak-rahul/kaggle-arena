"""Logistic stackers on logits: compared on the clean test bed, then fitted on the member bank.

  kaggle_run.py push stack_bank.py --after s6e12-nested-k0,... -- stack_lab --mode nested
  kaggle_run.py push stack_bank.py --after s6e12-bank-v1 -- stack_bank_v1 --mode bank

  kaggle_run.py push stack_bank.py --after s6e12-bank-v1,s6e12-llr-a,s6e12-llr-b --data sametsssx/... -- stack_ext --mode extend

  kaggle_run.py push stack_bank.py --after s6e12-bank-v1,s6e12-llr-a,s6e12-llr-b --data sametsssx/...,dariushafshar/s6e12-oof-super-bank -- stack_trust --mode trust

mode bakeoff (same push, -- stack_bakeoff --mode bakeoff) scores hill climbing and a LightGBM stacker against the
logistic stack on the bank + llr members.
mode trust compares the extended stack with one on trusted members only: our own, samet's, and Super-Bank members
whose folds were checked against the shared split (exact, declared 10-fold, partition); also weights >= 0 on both.
mode refresh scores the verified members added since bank_v2 on the shared folds and on a second split of the rows, in the whole
bank and among members that never saw their fold (fold fingerprint), and runs a label-free copy check (push as for mode trust,
after s6e12-bank-v2 and s6e12-bank-v3).
mode extend adds the llr.py members and samet's 39 per-token columns to the bank and tries shrinking
towards the nonneg solution. mode nested reads nested_k*.npz (nested.py): fit on the inner out-of-fold logits, score on the outer
fold, which no member and no stacker has seen. mode bank reads O.npy / T.npy (bank.py) and scores by
cross-validation over the shared folds.

Stackers: L2 logistic regression on standardised logits with free weights ("signed"), the same with
weights >= 0 ("nonneg"), and "fixed": signed weights corrected for test members being averages of
fold models. A fold average carries less noise than the single fold model the weights were learned
on, so w' = (H_test + l)^-1 (H_oof + l) w, with H the weighted second moments of the members. H_test
uses the test inputs without labels (a statistic over the batch of test rows).
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import INPUT, TARGET, WORK, folds, load, save_preds

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--mode", choices=["nested", "bank", "extend", "trust", "bakeoff", "refresh"], required=True)
args = ap.parse_args()
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


def moments(X, w):
    """X'diag(w)X / n in chunks, in double precision."""
    H = np.zeros((X.shape[1],) * 2)
    for s in range(0, len(X), 50000):
        B = X[s:s + 50000].astype(np.float64)
        H += (B * w[s:s + 50000, None]).T @ B
    return H / len(X)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit(X, y, C, nonneg=False, w=None, b=None, steps=8, offset=0.0):
    """Logistic regression with penalty |w|^2 / (2C) on the summed loss, by Newton steps. offset is added to
    every row's logit, so passing X @ w0 shrinks towards w0 instead of towards zero."""
    n, p = X.shape
    lam = 1 / (C * n)
    w, b = (np.zeros(p) if w is None else w.copy()), (np.log(y.mean() / (1 - y.mean())) if b is None else b)
    for _ in range(steps):
        z = X @ w.astype(np.float32) + b + offset
        pr = sigmoid(z.astype(np.float64))
        v = pr * (1 - pr)
        g = X.T @ (pr - y).astype(np.float32) / n + lam * w
        H, hb, hbb = moments(X, v), X.T @ v.astype(np.float32) / n, v.mean()
        H = H - np.outer(hb, hb) / hbb + lam * np.eye(p)  # intercept eliminated
        gb = (pr - y).mean()
        rhs = H @ w - (g - hb * gb / hbb)
        L = np.linalg.cholesky(H)
        new = nnls(L.T, np.linalg.solve(L, rhs), maxiter=20 * p)[0] if nonneg else np.linalg.solve(H, rhs)
        b -= (gb + hb @ (new - w)) / hbb
        done = np.abs(new - w).max() < 1e-5
        w = new
        if done:
            break
    return w, b


def fixed(w, b, X, XT, C, strength=1.0, ridge=None):
    """Signed weights re-solved for the test members' own second moments; a larger ridge keeps them nearer w."""
    lam = np.eye(len(w)) * (1 / (C * len(X)) if ridge is None else ridge)
    HH = []
    for A in (X, XT):
        pr = sigmoid((A @ w.astype(np.float32) + b).astype(np.float64))
        v = pr * (1 - pr)
        m = (A * v[:, None].astype(np.float32)).mean(0).astype(np.float64)
        HH.append((moments(A, v) - np.outer(m, m) / v.mean()) / v.mean())
    H_oof, H_test = HH
    H_mix = (1 - strength) * H_oof + strength * H_test
    return np.linalg.solve(H_mix + lam, (H_oof + lam) @ w)


def z(v):
    return (v - v.mean()) / v.std()


def table(S, base, unit=1e5):
    S = pd.DataFrame(S)
    D = S.sub(S[base], axis=0) * unit
    out = pd.DataFrame({"mean_auc": S.mean(), "vs_base_1e5": D.mean(), "se": D.std() / np.sqrt(len(S)), "wins": (D > 0).sum()})
    print(out.round(6).to_string(), flush=True)


if args.mode == "nested":
    clean, naive = {}, {}

    def put(store, k, v):
        store.setdefault(k, []).append(v)

    for f in sorted(INPUT.rglob("nested_k*.npz")):
        d = np.load(f)
        mu, sd = d["oof"].mean(0), d["oof"].std(0)
        X, XT = (d["oof"] - mu) / sd, (d["bag"] - mu) / sd
        y, yh = d["y_fit"].astype(float), d["y_hold"]
        ratio = np.sqrt(np.diag(np.linalg.inv(np.corrcoef(X.T) + 1e-4 * np.eye(len(mu)))))
        auc = lambda s: roc_auc_score(yh, s)
        put(clean, "best single", max(auc(XT[:, j]) for j in range(XT.shape[1])))
        put(clean, "plain mean", auc(XT.mean(1)))
        P = {}
        for C in (0.001, 0.01, 0.1, 1.0):
            w, b = fit(X, y, C)
            P[f"signed C={C}"] = XT @ w
            for s in (0.5, 1.0):
                P[f"fixed{s} C={C}"] = XT @ fixed(w, b, X, XT, C, s)
            for r in (0.01, 0.1, 1.0):
                P[f"fixed ridge={r} C={C}"] = XT @ fixed(w, b, X, XT, C, ridge=r)
            P[f"nonneg C={C}"] = XT @ fit(X, y, C, nonneg=True)[0]
        P["signed+nonneg C=0.01"] = z(P["signed C=0.01"]) + z(P["nonneg C=0.01"])
        P["fixed+nonneg C=0.01"] = z(P["fixed1.0 C=0.01"]) + z(P["nonneg C=0.01"])
        for k, v in P.items():
            put(clean, k, auc(v))
        # what cross-validation over the inner out-of-fold rows alone would have said
        inner = list(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y))
        for nn in (False, True):
            s = [roc_auc_score(y[b], X[b] @ fit(X[a], y[a], 0.01, nonneg=nn)[0]) for a, b in inner]
            put(naive, "nonneg C=0.01" if nn else "signed C=0.01", np.mean(s))
        put(naive, "plain mean", np.mean([roc_auc_score(y[b], X[b].mean(1)) for _, b in inner]))
        log(f.name, "done; signed weights", dict(zip(d["names"], np.round(fit(X, y, 0.01)[0], 2))))
    print("\nscored on the outer fold (clean), 1e-5 AUC against signed C=0.01")
    table(clean, "signed C=0.01")
    print("\nthe same comparison by cross-validation on the inner out-of-fold rows")
    table(naive, "signed C=0.01")
    print(f"{args.name} OOF comparison done")
else:
    bank_dir = max((p.parent for p in INPUT.rglob("O.npy")), key=str)  # the newest bank if two are attached
    O, T = np.load(bank_dir / "O.npy"), np.load(bank_dir / "T.npy")
    info = pd.read_csv(bank_dir / "members.csv")
    y = load()[0][TARGET].to_numpy()
    fold = folds(y)
    mu, sd = O.mean(0), O.std(0)
    X, XT = (O - mu) / sd, (T - mu) / sd
    del O, T
    yf = y.astype(float)
    every = np.ones(len(info), bool)
    log(f"{len(info)} members")

    def nested_oof(cols, C, nonneg=False, fold=fold):
        """Fold-wise out-of-fold stack scores on the members in cols, and the five fold AUCs."""
        s, idx = np.zeros(len(y)), np.where(cols)[0]
        for k in range(5):
            A = X[np.ix_(fold != k, idx)]
            w, b = fit(A, yf[fold != k], C, nonneg)
            s[fold == k] = X[np.ix_(fold == k, idx)] @ w + b
        return s, [roc_auc_score(y[fold == k], s[fold == k]) for k in range(5)]

    OOF, S = {}, {}

    def run(label, cols, C=0.01, nonneg=False):
        OOF[label], S[label] = nested_oof(cols, C, nonneg)
        log(f"{label:34s} {cols.sum():4d} members  mean fold {np.mean(S[label]):.6f}  "
            f"pooled {roc_auc_score(y, OOF[label]):.6f}")

    if args.mode in ("extend", "trust", "bakeoff", "refresh"):
        parts = [np.load(f) for f in sorted(INPUT.rglob("part_llr_*.npz"))]
        assert sum(int(d["n"]) for d in parts) == 10, "llr parts must cover the ten folds"
        assert len(np.unique(np.concatenate([d["rows"] for d in parts]))) == len(y)
        lo, lt = sum(d["oof"] for d in parts), sum(d["bag"] for d in parts) / 10
        src = next(INPUT.rglob("fo10_tokllr_oof.npy")).parent
        to, tt = (np.load(src / f"fo10_tokllr_{s}.npy").astype(np.float32) for s in ("oof", "test"))
        for j, n in enumerate(parts[0]["names"]):
            log(f"{n:16s} OOF AUC {roc_auc_score(y, lo[:, j]):.6f}  test/OOF sd {lt[:, j].std() / lo[:, j].std():.3f}")
        A, AT = np.hstack([lo, to]), np.hstack([lt, tt])
        m, sdv = A.mean(0), A.std(0) + 1e-6
        X, XT = np.hstack([X, (A - m) / sdv]).astype(np.float32), np.hstack([XT, (AT - m) / sdv]).astype(np.float32)
        kind = np.r_[np.repeat("bank", len(info)), np.repeat("llr", lo.shape[1]), np.repeat("token", to.shape[1])]
        bank_, llr_, tok_ = kind == "bank", kind == "llr", kind == "token"
        if args.mode == "refresh":
            train, test = load()
            pad = np.zeros(len(kind) - len(info), bool)
            v2 = set(pd.read_csv(min((p.parent for p in INPUT.rglob("O.npy")), key=str) / "members.csv").name)
            assert len(v2) == 448, "attach s6e12-bank-v2 as well: it says which members are old"
            sb = pd.read_csv(min((p for p in INPUT.rglob("members.csv") if "oof-super-bank" in str(p)), key=lambda p: len(p.parts)))
            check = info.name.map(sb.set_index("name").folds_check).fillna("")
            flagged = info.author.isin(["amanatar", "subodhdahal"])  # reported to carry label information: never used
            late = ~info.name.isin(v2) & check.isin(["exact", "partition"]) & ~flagged  # new in the Super-Bank, folds checked there
            text = np.r_[(info.exact & ~flagged).to_numpy(bool), pad]  # GPT-2 and generative models, folds checked by bank.py
            new = np.r_[~info.name.isin(v2).to_numpy(bool), pad]
            exact = text | np.r_[late.to_numpy(bool), pad]
            log(f"{flagged.sum()} flagged members left out; {text.sum()} new text members, {late.sum()} other new members with checked folds")
            names_ = np.r_[info.name.to_numpy(), [f"llr_{i}" for i in range(lo.shape[1])], [f"tok_{i}" for i in range(to.shape[1])]]
            # fold fingerprint (idea: vedant26s, this form dhananjayk2609): mean residual of the other rows of the same fold with the
            # same value. A model that never saw the fold cannot follow it; one trained on part of the fold does.
            base = X[:, np.r_[info.author.eq("own").to_numpy(), pad]].mean(1)
            w0, b0 = fit(base[:, None], yf, 1.0)
            res, V = y - sigmoid(base * w0[0] + b0), []
            for c in ["monthly_income", "salary_hike_pct", "years_at_company", "total_working_years", "years_since_promotion",
                      "overtime_hours_per_week", "age", "commute_minutes", "training_hours", "manager_support_score", "burnout_score", "engagement_score"]:
                g = pd.factorize(train[c])[0].astype(np.int64) * 5 + fold
                v = (np.bincount(g, res)[g] - res) / (np.bincount(g)[g] + 19.0)
                V.append((v - v.mean()) / np.linalg.norm(v - v.mean()))
            V, A0 = np.array(V), np.column_stack([base, np.ones(len(y))])
            G0, fp = np.linalg.pinv(A0), np.zeros(X.shape[1])
            for i in range(X.shape[1]):
                r = X[:, i].astype(np.float64)
                r -= A0 @ (G0 @ r)
                fp[i] = (V @ r).sum() / r.std() / np.sqrt(len(V))
            low = fp <= 0  # reported only: it also rejects models known to be clean, so it does not choose members
            five = np.r_[((info.split.eq(5) & check.eq("exact")) | info.author.eq("own")).to_numpy(bool), pad] | text
            for lab, m in (("own", np.r_[info.author.eq("own").to_numpy(), pad]), ("declared 10-fold", np.r_[info.split.eq(10).to_numpy(), pad]),
                           ("declared 5-fold", np.r_[info.split.eq(5).to_numpy(), pad]), ("llr", llr_), ("new", new)):
                log(f"fingerprint {lab}: {m.sum()} members, {low[m].sum()} at or below 0, median {np.median(fp[m]):.1f}, range {fp[m].min():.1f} to {fp[m].max():.1f}")
            log("new members:", {n: (round(float(f), 1), bool(e)) for n, f, e in zip(names_[new], fp[new], exact[new])})
            old = (bank_ & ~new) | llr_
            log(f"5-fold set: {(old & five).sum()} old members with checked folds, {(exact & five).sum()} new; by author",
                info.author[(old & five)[:len(info)]].value_counts().to_dict())
            assert (exact & five).sum() == exact.sum(), "every new verified member must be in the 5-fold set"
            sets = {"5-fold": old & five, "5-fold + new": (old | exact) & five,
                    "5-fold + text": (old | text) & five}
            second = np.zeros(len(y), int)
            for i, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=7).split(y, y)):
                second[va] = i
            prev = np.load(next(INPUT.rglob("oof_stack_ext_llr.npy"))).astype(np.float64)
            S["stack_ext_llr"], S2, TEST = [roc_auc_score(y[fold == k], prev[fold == k]) for k in range(5)], {}, {}
            old_test = pd.Series(np.load(next(INPUT.rglob("test_stack_ext_llr.npy")))).rank()
            for lab, cols in sets.items():
                run(lab, cols, 0.005)
                S2[lab] = nested_oof(cols, 0.005, fold=second)[1]
                w, b = fit(X[:, cols], yf, 0.005)
                TEST[lab] = XT[:, cols] @ w + b
                log(f"{lab:14s} second split {np.mean(S2[lab]):.6f}; test ranking {(1 - old_test.corr(pd.Series(TEST[lab]).rank())) * 1e5:.1f} (1e-5) "
                    "from stack_ext_llr; new weights", {n: round(float(v), 3) for n, v, k in zip(names_[cols], w, new[cols]) if k})
                save_preds(f"{args.name}_{lab.replace(' + ', '_').replace('5-fold', 'five')}", OOF[lab], TEST[lab])
            print("\npaired by fold, 1e-5 AUC against stack_ext_llr, shared folds")
            table(S, "stack_ext_llr")
            for title, D in (("shared folds", S), ("second split", S2)):
                print(f"\nnew members inside the 5-fold set, {title}")
                table({k: D[k] for k in ("5-fold", "5-fold + new", "5-fold + text")}, "5-fold")
            # label-free copy (jinusun's idea): learn what a group adds from test rows only, where no labels exist, and add the copy to the
            # train rows. A signal in the inputs is copied; label information in out-of-fold files is not, and stays in the leftover.
            import lightgbm as lgb
            F, FT = train.drop(columns=["id", TARGET]), test.drop(columns=["id"])[train.drop(columns=["id", TARGET]).columns]
            for c in F.columns[[not pd.api.types.is_numeric_dtype(t) for t in F.dtypes]]:
                lv = sorted(FT[c].unique())
                F[c], FT[c] = pd.Index(lv).get_indexer(F[c]), pd.Index(lv).get_indexer(FT[c])
            for lab, a, b_ in (("new members", "5-fold", "5-fold + new"), ("text members", "5-fold", "5-fold + text")):
                po, pt = OOF[a], TEST[a]
                d, dt = OOF[b_] - po, TEST[b_] - pt
                m = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.1, num_leaves=63, min_child_samples=100, colsample_bytree=0.7,
                                      verbose=-1, random_state=42, n_jobs=4).fit(FT.assign(stack=pt), dt / dt.std())
                copy = m.predict(F.assign(stack=po)) * dt.std()
                p, e = sigmoid(po), d - copy
                B = np.column_stack([np.ones(len(y)), po])
                e = e - B @ np.linalg.lstsq(B, e, rcond=None)[0]
                a0 = roc_auc_score(y, po)
                log(f"copy check, {lab}: gain {(roc_auc_score(y, OOF[b_]) - a0) * 1e5:.1f}, gain of the label-free copy {(roc_auc_score(y, po + copy) - a0) * 1e5:.1f} "
                    f"(1e-5 AUC), leftover against the label z = {(e * (y - p)).sum() / np.sqrt((e ** 2 * p * (1 - p)).sum()):.1f}")
            print(f"{args.name} OOF AUC written", flush=True)
            raise SystemExit
        if args.mode == "trust":
            # members whose folds were checked against the shared split, plus our own and samet's (code read)
            sb = pd.read_csv(min((p for p in INPUT.rglob("members.csv") if "oof-super-bank" in str(p)), key=lambda p: len(p.parts)))
            check = info.name.map(sb.set_index("name").folds_check).fillna("")
            ok = check.isin(["exact", "declared 10-fold", "partition"]) | info.author.isin(["own", "sametsssx"])
            log("bank members by fold check:", check.where(ok, "untrusted: " + check.replace("", "not in super-bank")
                                                                   .str[:30]).value_counts().to_dict())
            trusted = np.r_[ok.to_numpy(), np.zeros(len(kind) - len(info), bool)] | llr_
            prev = sorted(INPUT.rglob("oof_stack_ext_llr.npy"))
            if prev:  # an earlier bank's best stack, for a paired comparison on the same folds
                OOF["stack_ext_llr"] = np.load(prev[0]).astype(np.float64)
                S["stack_ext_llr"] = [roc_auc_score(y[fold == k], OOF["stack_ext_llr"][fold == k]) for k in range(5)]
            run("all + llr", bank_ | llr_, 0.005)
            run("trusted + llr", trusted, 0.005)
            run("all + llr nonneg", bank_ | llr_, 0.01, nonneg=True)
            run("trusted + llr nonneg", trusted, 0.01, nonneg=True)
            base = "stack_ext_llr" if prev else "all + llr"
            print(f"\npaired by fold, 1e-5 AUC against {base}")
            table(S, base)
            for lab, cols, C, nn in (("trusted", trusted, 0.005, False), ("nonneg", bank_ | llr_, 0.01, True),
                                     ("trusted_nonneg", trusted, 0.01, True)):
                w, b = fit(X[:, cols], yf, C, nn)
                key = {"trusted": "trusted + llr", "nonneg": "all + llr nonneg", "trusted_nonneg": "trusted + llr nonneg"}[lab]
                save_preds(f"{args.name}_{lab}", OOF[key], XT[:, cols] @ w + b)
            print(f"{args.name} OOF AUC written", flush=True)
            raise SystemExit
        if args.mode == "bakeoff":
            import lightgbm as lgb
            cols = np.where(bank_ | llr_)[0]
            run("logistic C=0.005", bank_ | llr_, 0.005)

            def fast_auc(s, yb, npos):
                r = np.empty(len(s))
                r[np.argsort(s, kind="stable")] = np.arange(len(s))
                return (r[yb].sum() - npos * (npos - 1) / 2) / (npos * (len(s) - npos))

            hc, gb = np.zeros(len(y)), np.zeros(len(y))
            for k in range(5):
                tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
                smp = np.sort(np.random.default_rng(42).choice(tr, 150_000, replace=False))
                Xs, ys = X[np.ix_(smp, cols)].astype(np.float64), y[smp] == 1
                npos = ys.sum()
                start = int(np.argmax([fast_auc(Xs[:, j], ys, npos) for j in range(len(cols))]))
                count, cur = np.zeros(len(cols)), Xs[:, start].copy()
                count[start], best = 1, fast_auc(cur, ys, npos)
                for step in range(80):
                    gains = [fast_auc(cur + Xs[:, j], ys, npos) for j in range(len(cols))]
                    j = int(np.argmax(gains))
                    if gains[j] <= best:
                        break
                    best, cur, count[j] = gains[j], cur + Xs[:, j], count[j] + 1
                hc[te] = X[np.ix_(te, cols)] @ (count / count.sum())
                log(f"hill climbing fold {k}: {step} steps, {int((count > 0).sum())} members, "
                    f"sample AUC {best:.6f}, fold AUC {roc_auc_score(y[te], hc[te]):.6f}")

                inner = (k + 1) % 5
                fit_rows, stop_rows = tr[fold[tr] != inner], tr[fold[tr] == inner]
                model = lgb.train(
                    dict(objective="binary", learning_rate=0.03, num_leaves=7, min_data_in_leaf=2000,
                         feature_fraction=0.3, lambda_l2=10.0, metric="auc", verbose=-1, seed=42, num_threads=4),
                    lgb.Dataset(X[np.ix_(fit_rows, cols)], y[fit_rows]), num_boost_round=3000,
                    valid_sets=[lgb.Dataset(X[np.ix_(stop_rows, cols)], y[stop_rows])],
                    callbacks=[lgb.early_stopping(200, verbose=False)])
                gb[te] = model.predict(X[np.ix_(te, cols)], num_iteration=model.best_iteration, raw_score=True)
                log(f"LightGBM stacker fold {k}: {model.best_iteration} rounds, fold AUC {roc_auc_score(y[te], gb[te]):.6f}")
            for lab, s in (("hill climbing", hc), ("LightGBM stacker", gb)):
                OOF[lab], S[lab] = s, [roc_auc_score(y[fold == k], s[fold == k]) for k in range(5)]
            print("\npaired by fold, 1e-5 AUC against logistic C=0.005 (stack_ext_llr)")
            table(S, "logistic C=0.005")
            print(f"{args.name} bake-off done", flush=True)
            raise SystemExit
        run("bank C=0.005", bank_, 0.005)
        run("bank + llr", bank_ | llr_, 0.005)
        run("bank + tokens", bank_ | tok_, 0.005)
        run("bank + llr + tokens", bank_ | llr_ | tok_, 0.005)

        def towards(cols, C, C0=0.01):
            """Ridge centred on the fold's own nonneg solution."""
            s, idx = np.zeros(len(y)), np.where(cols)[0]
            for k in range(5):
                tr = fold != k
                A = X[np.ix_(tr, idx)]
                w0, b0 = fit(A, yf[tr], C0, True)
                d, b = fit(A, yf[tr], C, b=b0, offset=(A @ w0).astype(np.float64))
                s[~tr] = X[np.ix_(~tr, idx)] @ (w0 + d) + b
            return s, [roc_auc_score(y[fold == k], s[fold == k]) for k in range(5)]

        for C in (0.0005, 0.002, 0.005):
            lab = f"bank + llr towards nonneg C={C}"
            OOF[lab], S[lab] = towards(bank_ | llr_, C)
            log(f"{lab:42s} mean fold {np.mean(S[lab]):.6f}")
        print("\npaired by fold, 1e-5 AUC against the bank")
        table(S, "bank C=0.005")
        for lab, cols in (("bank", bank_), ("llr", bank_ | llr_), ("llr_tokens", np.ones(len(kind), bool))):
            A, AT = X[:, cols], XT[:, cols]
            w, b = fit(A, yf, 0.005)
            key = {"bank": "bank C=0.005", "llr": "bank + llr", "llr_tokens": "bank + llr + tokens"}[lab]
            save_preds(f"{args.name}_{lab}", OOF[key], AT @ w + b)
            wf = fixed(w, b, A, AT, 0.005, ridge=0.1)
            r = pd.Series(AT @ wf).rank().corr(pd.Series(AT @ w).rank())
            log(f"{lab}: ridge-0.1 correction moves the test ranking by {(1 - r) * 1e5:.2f} (1e-5)")
        print(f"{args.name} OOF AUC written", flush=True)
        raise SystemExit

    a, ten, own = info.author, info.split.eq(10).to_numpy(), info.author.eq("own").to_numpy()
    run("all", every)
    for C in (0.002, 0.005, 0.02, 0.05):
        run(f"all C={C}", every, C)
    run("all nonneg", every, nonneg=True)
    run("without 10-fold", ~ten)
    run("without own", ~own)
    for who in a.value_counts().index[:8]:
        if who != "own":
            run(f"without {who}", ~a.eq(who).to_numpy())
    print("\npaired by fold, 1e-5 AUC against all members, signed, C=0.01")
    table(S, "all")

    # test predictions of the stacks worth submitting
    out = {}
    w, b = fit(X, yf, 0.01)
    wn, bn = fit(X, yf, 0.01, nonneg=True)
    wf = fixed(w, b, X, XT, 0.01)
    out["signed"], out["nonneg"], out["fixed"] = XT @ w + b, XT @ wn + bn, XT @ wf + b
    info.assign(w=w, w_nonneg=wn, w_fixed=wf).to_csv(WORK / "weights.csv", index=False)
    R = pd.DataFrame(out).rank()
    print("\nSpearman distance between test files (1 - r, 1e-5)\n", ((1 - R.corr()) * 1e5).round(2).to_string())
    for k, v in out.items():
        save_preds(f"{args.name}_{k}", OOF["all nonneg" if k == "nonneg" else "all"], v)
    print(f"{args.name} OOF AUC {roc_auc_score(y, OOF['all']):.6f}", flush=True)
