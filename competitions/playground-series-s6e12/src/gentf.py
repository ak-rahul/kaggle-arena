"""Target-first generative transformer on value tokens, in JAX for Kaggle's TPU (its quota is separate from the GPU's).

  kaggle_run.py push gentf.py --tpu -- gentf_pilot --arms ref,wide,wide_bce --folds 0,1,2,3,4,5,6,7
  kaggle_run.py push gentf.py -- gentf_smoke --arms ref,wide_bce --folds 0,1 --limit 6000        (CPU check)

The network reads the label, then the row's 39 value tokens in one of a few fixed column orders, and predicts
each token from the ones before it. A row's score is log P(row | yes) - log P(row | no), summed over tokens and
averaged over orders. Tokeniser, fixed orders and the per-token ratios follow Samet Coskun's "Fixed-Order
GenTF, 10-Fold", itself adapted from jindata's and goodpjw2008's field-token transformer; this is a rewrite in JAX.
Ours: more orders per network, and an optional finish that also trains the score as a classifier (BCE).

Folds are StratifiedKFold(10, shuffle, rs=42), which nests in the shared 5-fold split. Epochs are fixed in advance and
the last weights are kept, so nothing is chosen on held-out rows. One network per device, up to 8 at a time.
Writes gtf_<arm>_s<seed>_f<fold>.npz: rows, row ratios per order and per-token ratios (mean over orders) for
the held-out fold (oof, oof_tok) and for the test rows (test, test_tok).
"""
import argparse
import math
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--arms", default="ref")
ap.add_argument("--folds", default="0,1,2,3,4,5,6,7,8,9")
ap.add_argument("--seeds", default="0")
ap.add_argument("--limit", type=int, default=0, help="use only the first rows (smoke test)")
ap.add_argument("--hours", type=float, default=8.0, help="start no new group after this long")
args = ap.parse_args()
if args.limit:
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import lax
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import FEATURES, FLOAT_COLS, TARGET, WORK, load

jax.config.update("jax_default_prng_impl", "rbg")
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


ARMS = {  # size, orders, generative epochs, epochs of the finish with BCE, weight of the BCE loss there
    "ref": dict(d=192, layers=4, heads=6, orders=4, epochs=20, finish=0, bce=0.0),
    "wide": dict(d=256, layers=4, heads=8, orders=8, epochs=20, finish=0, bce=0.0),
    "deep": dict(d=256, layers=6, heads=8, orders=8, epochs=30, finish=0, bce=0.0),
    "wide_bce": dict(d=256, layers=4, heads=8, orders=8, epochs=20, finish=2, bce=1.0),
    "wide_joint": dict(d=256, layers=4, heads=8, orders=8, epochs=20, finish=0, bce=0.2),
}
BS, LR = 1024, 2e-3
train, test = load()
y = train[TARGET].to_numpy()
if args.limit:
    train, y, test = train[:args.limit], y[:args.limit], test[:args.limit // 2]
    BS = 128
    for a in ARMS.values():
        a.update(d=48, heads=4, layers=2, epochs=3, finish=min(a["finish"], 1))
n, nt = len(train), len(test)
F = [c for c in train.columns if c in FEATURES]  # file order
both = pd.concat([train[F], test[F]], ignore_index=True)
sub, slots, tok_names = [], [], []
for c in F:
    v = both[c]
    if c in FLOAT_COLS:
        x = np.round(v.to_numpy() * 10).astype(np.int64)
        parts = {"i": x // 10, "d": x % 10}
    elif c == "monthly_income":
        x = v.to_numpy().astype(np.int64)
        big = x >= 10000
        parts = {"lead": np.where(big, x // 100, x // 10) + 100000 * big, "tail": np.where(big, x % 100, x % 10) + 1000 * big}
    else:
        parts = {"": v.astype(str).to_numpy()}
    slots.append(list(range(len(sub), len(sub) + len(parts))))
    sub += [pd.factorize(p)[0] for p in parts.values()]
    tok_names += [f"{c}_{k}".rstrip("_") for k in parts]
NS = len(sub)
sizes = np.array([s.max() + 1 for s in sub])
offs = np.r_[2, 2 + np.cumsum(sizes)[:-1]]
V = int(2 + sizes.sum())
TOK = np.stack([s + o for s, o in zip(sub, offs)], 1).astype(np.int32)
MASK = np.full((NS, V), -1e4, np.float32)
for s, (o, z) in enumerate(zip(offs, sizes)):
    MASK[s, o:o + z] = 0
drive = ["overtime_hours_per_week", "burnout_score", "engagement_score", "manager_support_score", "work_life_balance_score",
         "monthly_income", "job_level", "stock_option_level", "years_since_promotion", "salary_hike_pct"]


def make_orders(m, seed):
    """Drivers first, file order, file order reversed, then random column orders (a new set for each seed)."""
    r = np.random.RandomState(2026 + seed)
    cols = [drive + [c for c in F if c not in drive], F, F[::-1]]
    cols += [list(r.permutation(F)) for _ in range(m - 3)]
    return np.array([[s for c in o for s in slots[F.index(c)]] for o in cols], np.int32)


folds10 = list(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(n), y))
DEV = jax.local_device_count()
log(f"{jax.devices()[0].platform} x{DEV}, jax {jax.__version__}; {n} train, {nt} test rows, {NS} tokens, vocabulary {V}")


def init(key, d, layers, m):
    k = iter(jax.random.split(key, 8 + 4 * layers))

    def lin(a, b):  # the uniform start PyTorch gives a linear layer
        r = 1 / math.sqrt(a)
        return {"w": jax.random.uniform(next(k), (a, b), jnp.float32, -r, r), "b": jnp.zeros(b)}

    def norm():
        return {"g": jnp.ones(d), "b": jnp.zeros(d)}

    emb = {e: jax.random.normal(next(k), (s, d)) for e, s in (("tok", V), ("slot", NS), ("pos", NS), ("order", m))}
    blocks = [{"n1": norm(), "qkv": lin(d, 3 * d), "o": lin(d, d), "n2": norm(), "f1": lin(d, 4 * d), "f2": lin(4 * d, d)}
              for _ in range(layers)]
    return {**emb, "blocks": blocks, "norm": norm(), "head": lin(d, V)}


def build(cfg, orders):
    d, heads, m = cfg["d"], cfg["heads"], len(orders)
    O = jnp.asarray(orders)
    masks = jnp.asarray(MASK)[O]  # orders x tokens x vocabulary
    causal = jnp.tril(jnp.ones((NS, NS), bool))

    def lin(p, x):
        return x @ p["w"].astype(x.dtype) + p["b"].astype(x.dtype)

    def norm(p, x):
        x = x.astype(jnp.float32)
        x = (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)
        return (x * p["g"] + p["b"]).astype(jnp.bfloat16)

    def drop(key, x):
        return x if key is None else x * jax.random.bernoulli(key, 0.9, x.shape).astype(x.dtype) / 0.9

    def logp(p, rows, lab, key=None, which=None):
        """Log-likelihood of every token. rows: orders x batch x tokens in column order; lab: orders x batch."""
        o, mk = (O, masks) if which is None else (O[which][None], masks[which][None])
        t = jnp.take_along_axis(rows, jnp.broadcast_to(o[:, None], rows.shape), 2)
        x = p["tok"][jnp.concatenate([lab[..., None], t[..., :-1]], -1)] + p["slot"][o][:, None] + p["pos"]
        x = (x + (p["order"] if which is None else p["order"][which][None])[:, None, None]).astype(jnp.bfloat16)
        ks = [None] * (4 * len(p["blocks"])) if key is None else list(jax.random.split(key, 4 * len(p["blocks"])))
        for i, b in enumerate(p["blocks"]):
            q, k, v = jnp.split(lin(b["qkv"], norm(b["n1"], x)), 3, -1)
            q, k, v = (a.reshape(*a.shape[:-1], heads, d // heads) for a in (q, k, v))
            w = jnp.einsum("...qhd,...khd->...hqk", q, k).astype(jnp.float32) / math.sqrt(d // heads)
            w = jax.nn.softmax(jnp.where(causal, w, -1e9), -1).astype(jnp.bfloat16)
            a = jnp.einsum("...hqk,...khd->...qhd", drop(ks[4 * i], w), v).reshape(x.shape)
            x = x + drop(ks[4 * i + 1], lin(b["o"], a))
            h = drop(ks[4 * i + 2], jax.nn.gelu(lin(b["f1"], norm(b["n2"], x)), approximate=False))
            x = x + drop(ks[4 * i + 3], lin(b["f2"], h))
        lg = lin(p["head"], norm(p["norm"], x)).astype(jnp.float32) + mk[:, None]
        return jnp.take_along_axis(lg, t[..., None], -1)[..., 0] - jax.nn.logsumexp(lg, -1)

    prior = math.log(y.mean() / (1 - y.mean()))

    def loss_fn(p, rows, lab, key, lam):
        if lam == 0:
            return -logp(p, rows, lab, key).mean()
        # both labels share the dropout masks, so the ratio is not noise from dropout
        l1, l0 = (logp(p, rows, jnp.full_like(lab, c), key) for c in (1, 0))
        z = (l1 - l0).sum(-1) + prior
        bce = jnp.logaddexp(0.0, z) - lab * z
        return -jnp.where(lab[..., None] == 1, l1, l0).mean() + lam * bce.mean()

    def adamw(p, g, s, lr, step):
        gn = jnp.sqrt(sum((a ** 2).sum() for a in jax.tree.leaves(g)))
        g = jax.tree.map(lambda a: a * jnp.minimum(1.0, 1.0 / (gn + 1e-6)), g)
        mu = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, s[0], g)
        nu = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, s[1], g)
        c1, c2 = 1 - 0.9 ** (step + 1), 1 - 0.999 ** (step + 1)
        p = jax.tree.map(lambda a, u, v: a * (1 - lr * 0.01) - lr * (u / c1) / (jnp.sqrt(v / c2) + 1e-8), p, mu, nu)
        return p, (mu, nu)

    def epoch_fn(lam, top, total):
        """One epoch; top is the peak learning rate and total the number of steps of this phase's one-cycle schedule."""
        def rate(s):
            up = 0.05 * total
            rise = top / 25 + (top - top / 25) * 0.5 * (1 - jnp.cos(jnp.pi * jnp.minimum(s / up, 1.0)))
            fall = top * 0.5 * (1 + jnp.cos(jnp.pi * jnp.clip((s - up) / (total - up), 0.0, 1.0)))
            return jnp.where(s < up, rise, fall)

        def run(p, s, step, key, tok, lab, idx):
            kp, kd = jax.random.split(key)
            b = BS // m * m
            order = jax.random.permutation(kp, idx)[:len(idx) // b * b].reshape(-1, m, b // m)

            def one(c, r):
                p, s, step, k = c
                k, kk = jax.random.split(k)
                l, g = jax.value_and_grad(loss_fn)(p, tok[r], lab[r], kk, lam)
                p, s = adamw(p, g, s, rate(step.astype(jnp.float32)), step)
                return (p, s, step + 1, k), l
            (p, s, step, _), l = lax.scan(one, (p, s, step, kd), order)
            return p, s, step, l[-50:].mean()
        return jax.pmap(run, in_axes=(0, 0, 0, 0, None, None, 0))

    def score(p, tok, idx):
        """Row ratios per order (rows x orders) and per-token ratios in column order, averaged over orders."""
        def chunk(_, r):
            rows, tot, per = tok[r][None], [], jnp.zeros((len(r), NS))
            for w in range(m):
                lab = jnp.ones((1, len(r)), jnp.int32)
                q = (logp(p, rows, lab, None, w) - logp(p, rows, 0 * lab, None, w))[0]
                tot.append(q.sum(-1))
                per = per.at[:, O[w]].add(q / m)
            return None, (jnp.stack(tot, -1), per)
        _, (a, b) = lax.scan(chunk, None, idx)
        return a.reshape(-1, m), b.reshape(-1, NS)

    return epoch_fn, jax.pmap(score, in_axes=(0, None, 0))


def chunks(rows, size):
    pad = np.r_[rows, np.repeat(rows[-1:], -len(rows) % size)]
    return pad.reshape(-1, size)


TOKJ, LABJ = jnp.asarray(TOK), jnp.asarray(np.r_[y, np.zeros(nt, int)].astype(np.int32))
EV = 256 if args.limit else 2048
out = {}
for arm in args.arms.split(","):
    cfg = ARMS[arm]
    jobs = [(int(s), int(f)) for s in args.seeds.split(",") for f in args.folds.split(",")]
    for seed in dict.fromkeys(s for s, _ in jobs):  # networks in one group share their column orders
        todo = [f for s, f in jobs if s == seed]
        for g in range(0, len(todo), DEV):
            if time.time() - t0 > args.hours * 3600:
                log(f"time is up: {arm} seed {seed} folds {todo[g:]} not run")
                continue
            fs = todo[g:g + DEV]
            run = fs + [fs[-1]] * (DEV - len(fs))  # idle devices repeat the last fold
            orders = make_orders(cfg["orders"], seed)
            epoch_fn, score = build(cfg, orders)
            tr = [folds10[f][0] for f in run]
            size = min(map(len, tr))
            idx = jnp.asarray(np.stack([a[:size] for a in tr]).astype(np.int32))
            keys = jnp.stack([jax.random.key_data(jax.random.PRNGKey(1000 * seed + f)) for f in run])
            p = jax.pmap(lambda k: init(k, cfg["d"], cfg["layers"], len(orders)))(keys)
            b = BS // len(orders) * len(orders)
            for lam, ep, top in ((0.0 if cfg["finish"] else cfg["bce"], cfg["epochs"], LR), (cfg["bce"], cfg["finish"], LR / 10)):
                if not ep:
                    continue
                f1 = epoch_fn(lam, top, ep * (size // b))
                s = (jax.tree.map(jnp.zeros_like, p), jax.tree.map(jnp.zeros_like, p))
                step = jnp.zeros(DEV, jnp.int32)
                for e in range(ep):
                    k = jnp.stack([jax.random.key_data(jax.random.PRNGKey(10 ** 6 * (seed + 1) + 1000 * f + 10 * e + (lam > 0)))
                                   for f in run])
                    p, s, step, l = f1(p, s, step, k, TOKJ, LABJ, idx)
                    if e < 2 or e == ep - 1 or e % 5 == 4:
                        log(f"{arm} seed {seed} epoch {e + 1}/{ep} bce {lam} loss {np.asarray(l).mean():.4f}")
            va = [folds10[f][1] for f in run]
            width = max(len(chunks(v, EV)) for v in va)
            ix = np.stack([np.concatenate([c := chunks(v, EV), np.repeat(c[-1:], width - len(c), 0)]) for v in va])
            o1, o2 = (np.asarray(a, np.float32) for a in score(p, TOKJ, jnp.asarray(ix.astype(np.int32))))
            it = np.stack([chunks(np.arange(n, n + nt), EV)] * DEV)
            q1, q2 = (np.asarray(a, np.float32) for a in score(p, TOKJ, jnp.asarray(it.astype(np.int32))))
            for j, f in enumerate(fs):
                v = va[j]
                assert np.isfinite(o1[j]).all() and np.isfinite(q1[j]).all()
                np.savez(WORK / f"gtf_{arm}_s{seed}_f{f}.npz", rows=v, orders=orders, names=np.array(tok_names), oof=o1[j, :len(v)],
                         oof_tok=o2[j, :len(v)].astype(np.float16), test=q1[j, :nt], test_tok=q2[j, :nt].astype(np.float16))
                a = roc_auc_score(y[v], o1[j, :len(v)].mean(1))
                out.setdefault(arm, {}).setdefault(f, []).append(a)
                each = " ".join(f"{roc_auc_score(y[v], o1[j, :len(v), w]):.5f}" for w in range(len(orders)))
                log(f"{arm} seed {seed} fold {f} AUC {a:.6f} | orders {each}")
print(pd.DataFrame({a: {f: np.mean(v) for f, v in d.items()} for a, d in out.items()}).round(6).to_string())
print(f"{args.name} OOF " + " ".join(f"{a} {np.mean([np.mean(v) for v in d.values()]):.6f}" for a, d in out.items()))
