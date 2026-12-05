"""Date/label leakage: no feature, label-derived input or training cutoff may use the future."""
import numpy as np

from nvda.features import base_rate_series, build_features, build_labels
from nvda.model import ModelArtifact, fit_logit


def test_features_unchanged_when_future_changes(dev_df):
    t = 800
    f1 = build_features(dev_df).iloc[: t + 1]
    future = dev_df.copy()
    future.loc[t + 1:, ["open", "high", "low", "close"]] *= 3.0
    future.loc[t + 1:, "volume"] *= 7
    f2 = build_features(future).iloc[: t + 1]
    assert np.allclose(f1.to_numpy(), f2.to_numpy(), equal_nan=True)


def test_label_is_next_close_and_ties_down(dev_df):
    y = build_labels(dev_df)
    c = dev_df["close"].to_numpy()
    assert np.isnan(y.iloc[-1])  # final visible row has no known target
    for i in (0, 100, 500):
        assert y.iloc[i] == float(c[i + 1] > c[i])
    df = dev_df.iloc[:3].copy(); df.loc[1, "close"] = df.loc[0, "close"]
    assert build_labels(df).iloc[0] == 0.0  # tie => DOWN


def test_base_rate_uses_only_observable_labels(dev_df):
    y = build_labels(dev_df)
    br = base_rate_series(y)
    t = 700
    assert np.isclose(br.iloc[t], np.clip(y.iloc[t - 60:t].mean(), 0.05, 0.95))
    y2 = y.copy(); y2.iloc[t:] = 1 - y2.iloc[t:]  # flip the current and future labels
    assert np.isclose(base_rate_series(y2).iloc[t], br.iloc[t])


def test_training_cutoff_never_after_as_of(dev_df):
    t = 900
    _, info = fit_logit(dev_df, upto=t)
    assert info["trained_through"] <= dev_df["date"].iloc[t]
    sub = dev_df.iloc[: t + 1]
    _, info2 = fit_logit(sub)
    assert info2["trained_through"] == sub["date"].iloc[-1]  # last label uses the as_of close, nothing later


def test_prediction_at_t_ignores_future_rows(dev_df):
    pipe, _ = fit_logit(dev_df, upto=900)
    art = ModelArtifact("logit_shrunk", pipe)
    p_short = art.predict_last(dev_df.iloc[:1000])
    p_long = art.predict_frame(dev_df)[999]
    assert np.isclose(p_short, p_long)


def test_model_fit_ignores_rows_after_cutoff(dev_df):
    a, _ = fit_logit(dev_df, upto=900)
    mod = dev_df.copy(); mod.loc[905:, "close"] *= 0.5
    b, _ = fit_logit(mod, upto=900)
    assert np.allclose(a.named_steps["logit"].coef_, b.named_steps["logit"].coef_)
