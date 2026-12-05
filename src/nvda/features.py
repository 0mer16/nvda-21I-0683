"""Scale-free, strictly causal features. Row t uses only bars dated <= t."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import policy

FEATURES = ["r0", "r1", "r2", "r3", "r4", "vol10", "vol20", "mom20", "range", "co", "vz"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: ascending bars with date/open/high/low/close/volume. Returns features aligned to df rows."""
    close = df["close"].astype(float)
    lr = np.log(close).diff()
    out = pd.DataFrame(index=df.index)
    for k in range(5):
        out[f"r{k}"] = lr.shift(k)
    out["vol10"] = lr.rolling(10).std()
    out["vol20"] = lr.rolling(20).std()
    out["mom20"] = np.log(close).diff(20)
    out["range"] = np.log(df["high"].astype(float) / df["low"].astype(float))
    out["co"] = np.log(close / df["open"].astype(float))
    lv = np.log1p(df["volume"].astype(float))
    out["vz"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std().replace(0, np.nan)
    return out[FEATURES]


def build_labels(df: pd.DataFrame) -> pd.Series:
    """y_t = 1 if close_{t+1} > close_t else 0 (ties DOWN). Last row has no label (NaN)."""
    close = df["close"].astype(float)
    nxt = close.shift(-1)
    y = (nxt > close).astype(float)
    y[nxt.isna()] = np.nan
    return y


def base_rate_series(labels: pd.Series) -> pd.Series:
    """Causal base rate at row t: mean of the labels of rows t-60..t-1 (all observable at t's close).

    The label of row t-1 needs close_t, which is visible at t. Matches the instructor's baseline.
    """
    prior = labels.shift(1)
    br = prior.rolling(policy.BASE_RATE_WINDOW, min_periods=1).mean()
    return br.fillna(0.5).clip(*policy.PROB_CLIP)
