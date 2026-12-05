"""Input-distribution drift and prediction-performance (bias) drift."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import policy


def reference_stats(df: pd.DataFrame) -> dict:
    """Reference distribution saved with a model: the REF window of returns/volumes ending at its cutoff."""
    lr = np.log(df["close"].astype(float)).diff().dropna().to_numpy()
    lv = np.log1p(df["volume"].astype(float)).to_numpy()
    ref_r = lr[-policy.DRIFT_REFERENCE_WINDOW:]
    ref_v = lv[-policy.DRIFT_REFERENCE_WINDOW:]
    return {"returns": [float(x) for x in ref_r], "logvol_mean": float(ref_v.mean()),
            "logvol_std": float(ref_v.std()), "through": str(df["date"].iloc[-1])}


def input_drift(df: pd.DataFrame, ref: dict) -> dict:
    """Compare the most recent visible window against the serving model's training reference."""
    R = policy.DRIFT_RECENT_WINDOW
    F = policy.DRIFT_FAST_WINDOW
    lr = np.log(df["close"].astype(float)).diff().dropna().to_numpy()
    lv = np.log1p(df["volume"].astype(float)).to_numpy()
    ref_r = np.asarray(ref.get("returns") or [], float)
    out = {"window": R, "reference_n": int(len(ref_r)), "reference_through": ref.get("through")}
    if len(lr) < R or len(ref_r) < 50:
        out.update(detected=False, sufficient=False, reason="insufficient_samples")
        return out
    rec_r, rec_v = lr[-R:], lv[-R:]
    ref_sd = float(ref_r.std()) or 1e-12
    stats = {
        "ks_stat": float(ks_2samp(rec_r, ref_r).statistic),
        "vol_ratio": float(rec_r.std() / ref_sd),
        "volume_z": float(abs(rec_v.mean() - ref["logvol_mean"]) / (ref["logvol_std"] or 1e-12)),
        "return_mean_z": float(abs(rec_r.mean()) / (ref_sd / np.sqrt(R))),
        "fast_vol_ratio": float(lr[-F:].std() / ref_sd),
        "fast_volume_z": float(abs(lv[-F:].mean() - ref["logvol_mean"]) / (ref["logvol_std"] or 1e-12)),
    }
    triggers = []
    if stats["ks_stat"] >= policy.KS_STAT_THRESHOLD:
        triggers.append("ks")
    if stats["vol_ratio"] >= policy.VOL_RATIO_HIGH or stats["vol_ratio"] <= policy.VOL_RATIO_LOW:
        triggers.append("volatility")
    if stats["volume_z"] >= policy.VOLUME_Z_THRESHOLD:
        triggers.append("volume")
    if stats["return_mean_z"] >= policy.RETURN_MEAN_Z_THRESHOLD:
        triggers.append("return_mean")
    if stats["fast_vol_ratio"] >= policy.FAST_VOL_RATIO_HIGH:
        triggers.append("fast_volatility")
    if stats["fast_volume_z"] >= policy.FAST_VOLUME_Z_THRESHOLD:
        triggers.append("fast_volume")
    out.update(stats)
    out["thresholds"] = {"ks_stat": policy.KS_STAT_THRESHOLD, "vol_ratio": [policy.VOL_RATIO_LOW, policy.VOL_RATIO_HIGH],
                         "volume_z": policy.VOLUME_Z_THRESHOLD, "return_mean_z": policy.RETURN_MEAN_Z_THRESHOLD,
                         "fast_vol_ratio": policy.FAST_VOL_RATIO_HIGH, "fast_volume_z": policy.FAST_VOLUME_Z_THRESHOLD,
                         "fast_window": F}
    out.update(detected=bool(triggers), sufficient=True, triggers=triggers)
    return out


def performance_drift(matured: list[dict]) -> dict:
    """matured: [{"p":..., "y":..., "baseline_p":...}] oldest->newest, only PREDICTED with valid labels."""
    recent = matured[-policy.PERF_WINDOW:]
    out = {"n_matured": len(matured), "window": policy.PERF_WINDOW, "min_required": policy.PERF_MIN_MATURED,
           "margin": policy.PERF_BRIER_MARGIN}
    if len(recent) < policy.PERF_MIN_MATURED:
        out.update(detected=False, sufficient=False)
        return out
    p = np.array([m["p"] for m in recent]); y = np.array([m["y"] for m in recent])
    b = np.array([m["baseline_p"] for m in recent])
    mb, bb = float(np.mean((p - y) ** 2)), float(np.mean((b - y) ** 2))
    out.update(model_brier=mb, baseline_brier=bb, accuracy=float(np.mean((p > 0.5) == (y == 1))),
               detected=bool(mb - bb > policy.PERF_BRIER_MARGIN), sufficient=True)
    return out
