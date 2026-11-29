"""Load public OOF/test prediction libraries (Kaggle datasets).

Every library here was checked to use StratifiedKFold(5, shuffle=True, random_state=42),
the same folds as ours. Members that are stacks, distillations or pseudo-label models are
dropped: their OOF can carry information from other folds, which would leak into a stack.
"""
import re

import numpy as np
import pandas as pd

from common import DATA, ON_KAGGLE, TARGET

# dataset ref -> local folder / Kaggle mount folder name (the slug)
LIBS = {
    "golem": "dariushafshar/s6e11-golem-oof-library",
    "bank": "goodpjw2008/s6e11-oof-bank",
    "gx": "dariushafshar/s6e11-gpu-oof-members",
    "samet": "sametsssx/s6e11-own-oof-members",
    "mathson": "mathsonchain/s6e11-fraud-oof-test-17-single-models",
    "masaya": "masayakawamata/s6e11-gpt2-target-first-oof",
    "megayak": "megayak/s6e11-target-first-lm",
    "bizzi": "bizziberri/s6e11-digit-te-shallow-trees-oof",
    "busya": "busyaprime/s6e11-33-own-members",
    "sadam": "sadamtorres/ps-s6e11-tabpfn-gbdt-oof-test-pairs",
}
DATASETS = list(LIBS.values())
LEAKY = re.compile(r"distill|pseudo|_pl_|stack|caruana|blend|ens_")


def lib_dir(key):
    slug = LIBS[key].split("/")[1]
    if ON_KAGGLE:
        from pathlib import Path
        return next(p for p in Path("/kaggle/input").rglob(slug) if p.is_dir())
    return DATA / "public" / slug


def _pairs(d, prefix):
    out = {}
    for f in sorted(d.glob("oof_*.npy")):
        t = d / f"test_{f.stem[4:]}.npy"
        if t.exists():
            out[f"{prefix}{f.stem[4:]}"] = (np.load(f), np.load(t))
    return out


def load_public(ids):
    m = {}
    for key, prefix in [("golem", "golem_"), ("bank", "bank_"), ("gx", ""),
                        ("samet", "samet_"), ("mathson", "mathson_")]:
        m.update(_pairs(lib_dir(key), prefix))
    g = lib_dir("masaya")
    m["masaya_gpt2"] = (np.load(g / "oof.npy"), np.load(g / "test.npy"))
    g = lib_dir("megayak")
    m["megayak_lm"] = (np.load(g / "lm_oof.npy"), np.load(g / "lm_test.npy"))

    g = lib_dir("bizzi")
    o = pd.read_csv(g / "oof.csv").sort_values("id")
    t = pd.read_csv(g / "test.csv").set_index("id").loc[ids]
    for c in [c for c in o.columns if c not in ("id", "fold", TARGET)]:
        m[f"bizzi_{c}"] = (o[c].values, t[c].values)

    g = lib_dir("busya")
    man = pd.read_csv(g / "manifest.csv")
    oo, tt = np.load(g / "oof.npy"), np.load(g / "test.npy")
    for j, n in enumerate(man.name):
        m[f"busya_{n}"] = (oo[:, j], tt[:, j])
    if (g / "tabm_oof.npy").exists():
        m["busya_tabm"] = (np.load(g / "tabm_oof.npy").ravel(), np.load(g / "tabm_test.npy").ravel())

    g = lib_dir("sadam")
    for f in sorted(g.glob("pair_oof_*.csv")):
        n = f.stem[9:]
        o = pd.read_csv(f).sort_values("id")
        t = pd.read_csv(g / f"pair_test_{n}.csv").set_index("id").loc[ids]
        m[f"sadam_{n}"] = (o[TARGET].values, t[TARGET].values)

    m = {k: v for k, v in m.items() if not LEAKY.search(k)}
    for k in [k for k, (o, t) in m.items() if len(o) != 699960 or len(t) != 299984
              or np.isnan(o).any() or np.isnan(t).any()]:
        print("dropping malformed member:", k)
        m.pop(k)
    return {k: (o.astype(np.float32), t.astype(np.float32)) for k, (o, t) in m.items()}
