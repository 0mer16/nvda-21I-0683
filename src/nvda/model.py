"""Model recipe, walk-forward evaluation and serialisation."""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import policy
from .features import FEATURES, base_rate_series, build_features, build_labels


@dataclass
class ModelArtifact:
    """Serialisable model. kind='logit_shrunk' (primary) or 'base_rate' (fallback)."""
    kind: str
    pipeline: Any = None
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    meta: dict = field(default_factory=dict)

    def predict_frame(self, df: pd.DataFrame) -> np.ndarray:
        """Probability of UP for every row of df (each row uses only its own and earlier bars)."""
        labels = build_labels(df)
        base = base_rate_series(labels).to_numpy()
        if self.kind == "base_rate":
            return np.clip(base, *policy.PROB_CLIP)
        X = build_features(df)[self.features]
        p = np.full(len(df), np.nan)
        ok = X.notna().all(axis=1).to_numpy()
        if ok.any():
            p_model = self.pipeline.predict_proba(X.to_numpy()[ok])[:, 1]
            p[ok] = policy.SHRINK_WEIGHT * p_model + (1 - policy.SHRINK_WEIGHT) * base[ok]
        return np.clip(p, *policy.PROB_CLIP)

    def predict_last(self, df: pd.DataFrame) -> float:
        return float(self.predict_frame(df)[-1])


def fit_logit(df: pd.DataFrame, upto: int | None = None) -> tuple[Pipeline, dict]:
    """Fit on labelled rows [.. upto) (upto excluded), using at most TRAIN_WINDOW_ROWS most recent rows."""
    X = build_features(df)
    y = build_labels(df)
    mask = X.notna().all(axis=1) & y.notna()
    idx = np.flatnonzero(mask.to_numpy())
    if upto is not None:
        idx = idx[idx < upto]
    idx = idx[-policy.TRAIN_WINDOW_ROWS:]
    if len(idx) < 50 or len(np.unique(y.iloc[idx])) < 2:
        raise ValueError(f"not enough labelled rows to fit ({len(idx)})")
    pipe = Pipeline([("scale", StandardScaler()),
                     ("logit", LogisticRegression(C=policy.LOGIT_C, max_iter=1000))])
    pipe.fit(X.iloc[idx].to_numpy(), y.iloc[idx].to_numpy().astype(int))
    # The last label used needs the close of the following row -> training cutoff is that row's date.
    last = int(idx[-1])
    info = {"n_train": int(len(idx)), "first_row_date": str(df["date"].iloc[idx[0]]),
            "trained_through": str(df["date"].iloc[last + 1])}
    return pipe, info


def metrics(p: np.ndarray, y: np.ndarray, base: np.ndarray | None = None) -> dict:
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    eps = 1e-9
    out = {
        "n": int(len(y)),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))),
        "accuracy": float(np.mean((p > 0.5) == (y == 1))),
        "up_rate": float(np.mean(y)),
        "mean_p": float(np.mean(p)),
        "calibration_gap": float(abs(np.mean(p) - np.mean(y))),
    }
    pos, neg = y == 1, y == 0
    if pos.any() and neg.any():
        out["balanced_accuracy"] = float(0.5 * (np.mean(p[pos] > 0.5) + np.mean(p[neg] <= 0.5)))
    if base is not None:
        b = float(np.mean((np.asarray(base, float) - y) ** 2))
        out["baseline_brier"] = b
        out["brier_skill_vs_baseline"] = float(1 - out["brier"] / b) if b > 0 else 0.0
    return out


def walk_forward(df: pd.DataFrame, start: int = 500, step: int = 20) -> dict:
    """Expanding-window walk-forward: refit every `step` rows on data strictly before the block."""
    y = build_labels(df)
    X = build_features(df)
    base = base_rate_series(y).to_numpy()
    ok = (X.notna().all(axis=1) & y.notna()).to_numpy()
    preds, ys, bs = [], [], []
    for t in range(start, len(df), step):
        try:
            pipe, _ = fit_logit(df, upto=t)  # labels of rows < t are observable at the close of row t
        except ValueError:
            continue
        art = ModelArtifact("logit_shrunk", pipe)
        block = range(t, min(t + step, len(df)))
        p_all = art.predict_frame(df.iloc[: block.stop])
        for i in block:
            if ok[i]:
                preds.append(p_all[i]); ys.append(y.iloc[i]); bs.append(base[i])
    return metrics(np.array(preds), np.array(ys), np.array(bs))


def serialise(art: ModelArtifact) -> bytes:
    buf = io.BytesIO()
    joblib.dump(art, buf)
    return buf.getvalue()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()
