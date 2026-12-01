"""Shared paths and loading. Works on Kaggle (inputs under /kaggle/input) and locally."""
from pathlib import Path

import pandas as pd

ON_KAGGLE = Path("/kaggle/input").exists()
INPUT = Path("/kaggle/input") if ON_KAGGLE else Path(__file__).resolve().parents[1] / "data"
WORK = Path("/kaggle/working") if ON_KAGGLE else INPUT / "work"
WORK.mkdir(parents=True, exist_ok=True)

EMG = [f"ch{i}" for i in range(1, 9)]
IMU = ["ax", "ay", "az", "gx", "gy", "gz"]
LABELS = ["rest", "fist", "open", "point", "pinch", "thumb-up"]
SEED = 42


def find(name):
    """First file called `name` anywhere under the inputs."""
    return next(INPUT.rglob(name))


def load_cache():
    """Parquet tables written by prep.py (attached as a kernel source)."""
    return (pd.read_parquet(find("train.parquet")), pd.read_parquet(find("test.parquet")),
            pd.read_csv(find("sample_submission.csv")))
