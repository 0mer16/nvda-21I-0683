"""Model promotion, rejection, blocked retraining, fallback and drift."""
import json

import numpy as np
import pandas as pd

from nvda import policy
from nvda.drift import input_drift, performance_drift, reference_stats
from nvda.lifecycle import default_fit, train_and_gate
from nvda.model import ModelArtifact
from nvda.registry import FALLBACK_VERSION, Registry


class ConstantModel:
    """Deliberately bad candidate (test-only): always 95% UP."""

    def predict_proba(self, X):
        return np.tile([0.05, 0.95], (len(X), 1))


def bad_fit(df, upto):
    return ModelArtifact("logit_shrunk", ConstantModel(), meta={"trained_through": str(df["date"].iloc[-1])})


def _events():
    ev = []
    return ev, (lambda a, o, d: ev.append((a, o, d)))


def test_passing_candidate_is_promoted_and_serves(tmp_path, dev_df):
    reg = Registry(tmp_path)
    ev, emit = _events()
    r = train_and_gate(dev_df, registry=reg, incumbent=None, trigger={"type": "test"}, emit=emit)
    assert r["outcome"] == "PROMOTED"
    sv = reg.serving()
    assert sv.version == r["version"] and sv.sha256 == r["sha256"]
    assert [a for a, *_ in ev] == ["TRAIN", "QUALITY_CHECK", "PROMOTE"]
    promote = ev[-1][2]
    assert promote["serving_version_after_swap"] == r["version"]
    assert sv.trained_through <= dev_df["date"].iloc[-1]


def test_failing_candidate_rejected_incumbent_kept(tmp_path, dev_df):
    reg = Registry(tmp_path)
    first = train_and_gate(dev_df, registry=reg, incumbent=None, trigger={"type": "initial"})
    incumbent = reg.serving()
    ev, emit = _events()
    r = train_and_gate(dev_df, registry=reg, incumbent=incumbent, trigger={"type": "drift"}, emit=emit,
                       fit_fn=bad_fit)
    assert r["outcome"] == "REJECTED"
    assert reg.serving().version == first["version"]  # failing candidate must not replace serving model
    qc = [d for a, o, d in ev if a == "QUALITY_CHECK"][0]
    assert qc["passed"] is False and not qc["checks"]["calibration_gap"]["pass"]
    assert ("REJECT", "REJECTED") in [(a, o) for a, o, _ in ev]
    assert (tmp_path / "models" / r["version"] / "model.joblib").exists()  # rejected candidate archived


def test_insufficient_data_blocks_retraining(tmp_path, dev_df):
    reg = Registry(tmp_path)
    ev, emit = _events()
    r = train_and_gate(dev_df.iloc[:200], registry=reg, incumbent=None, trigger={"type": "drift"}, emit=emit)
    assert r["outcome"] == "BLOCKED" and ev[0][1] == "BLOCKED"
    assert reg.current_pointer() is None


def test_corrupted_artifact_falls_back(tmp_path, dev_df):
    reg = Registry(tmp_path)
    r = train_and_gate(dev_df, registry=reg, incumbent=None, trigger={"type": "initial"})
    (tmp_path / "models" / r["version"] / "model.joblib").write_bytes(b"corrupted")
    sv = Registry(tmp_path).serving()  # fresh process: hash check fails => fallback, never "no model"
    assert sv.version == FALLBACK_VERSION and sv.kind == "base_rate"
    p = sv.artifact.predict_last(dev_df)
    assert 0.05 <= p <= 0.95


def test_rollback_pointer_records_previous(tmp_path, dev_df):
    reg = Registry(tmp_path)
    a = train_and_gate(dev_df.iloc[:1100], registry=reg, incumbent=None, trigger={"type": "initial"})
    b = train_and_gate(dev_df, registry=reg, incumbent=None, trigger={"type": "second"})
    if b["outcome"] == "PROMOTED":
        ptr = reg.current_pointer()
        assert ptr["previous"]["version"] == a["version"]
        lines = (tmp_path / "models" / "promotions.jsonl").read_text().splitlines()
        assert len(lines) == 2 and json.loads(lines[0])["version"] == a["version"]


def _shifted(dev_df, vol_mult=1.0, volume_mult=1.0, n=20):
    df = dev_df.copy()
    lr = np.log(df["close"]).diff()
    lr.iloc[-n:] = lr.iloc[-n:] * vol_mult
    close = df["close"].iloc[0] * np.exp(lr.fillna(0).cumsum())
    df["close"] = close
    df["open"] = close; df["high"] = close * 1.01; df["low"] = close * 0.99
    df.loc[df.index[-n:], "volume"] = (df["volume"].iloc[-n:] * volume_mult).astype(int)
    return df


def test_no_drift_on_stable_history(dev_df):
    ref = reference_stats(dev_df.iloc[:-20])
    assert input_drift(dev_df, ref)["detected"] is False


def test_volatility_and_volume_shift_detected(dev_df):
    ref = reference_stats(dev_df.iloc[:-20])
    d = input_drift(_shifted(dev_df, vol_mult=4.0), ref)
    assert d["detected"] and "volatility" in d["triggers"]
    d = input_drift(_shifted(dev_df, volume_mult=6.0), ref)
    assert d["detected"] and any(t in d["triggers"] for t in ("volume", "fast_volume"))


def test_performance_drift_needs_minimum_sample():
    few = [{"p": 0.9, "y": 0, "baseline_p": 0.5}] * (policy.PERF_MIN_MATURED - 1)
    assert performance_drift(few)["sufficient"] is False
    bad = [{"p": 0.9, "y": 0, "baseline_p": 0.5}] * policy.PERF_MIN_MATURED
    out = performance_drift(bad)
    assert out["detected"] and out["model_brier"] > out["baseline_brier"]
