"""Prometheus metrics (required names + operational extras)."""
from prometheus_client import Counter, Gauge, Histogram, Info

PREDICTIONS = Counter("nvda_predictions_total", "Accepted central prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Snapshots/rows failing data validation")
DRIFT = Gauge("nvda_drift_detected", "1 if the latest drift check detected drift")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining attempts by outcome", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration excluding polling",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 45, 90))
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction submission attempts")

# extras
INVALID_ROWS = Gauge("nvda_snapshot_invalid_rows", "Invalid rows in the latest snapshot")
DRIFT_STAT = Gauge("nvda_drift_statistic", "Latest drift statistics", ["name"])
DRIFT_THRESHOLD = Gauge("nvda_drift_threshold", "Frozen drift thresholds", ["name"])
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Rolling Brier on matured labels", ["series"])
MATURED = Gauge("nvda_matured_labels", "Matured labelled predictions this session")
MODEL_INFO = Info("nvda_model", "Serving model")
MODEL_PROMOTED_TS = Gauge("nvda_model_promoted_timestamp_seconds", "When the serving model was promoted")
LAST_PROB = Gauge("nvda_last_probability_up", "Last submitted probability_up")
ABSTAINS = Counter("nvda_abstentions_total", "Abstention decisions", ["reason_code"])
EVIDENCE = Counter("nvda_evidence_posts_total", "Central evidence delivery attempts", ["outcome"])
EVIDENCE_PENDING = Gauge("nvda_evidence_pending", "Evidence envelopes awaiting central receipt")
DEADLINE_MARGIN = Gauge("nvda_deadline_margin_seconds", "Seconds left before deadline when the receipt arrived")
LAST_POLL = Gauge("nvda_last_poll_timestamp_seconds", "Unix time of the last successful session poll")
PHASE = Gauge("nvda_session_phase", "Current session phase (1 for the active phase)", ["phase"])
RETRAIN_BLOCKED = Counter("nvda_retrain_blocked_total", "Retrain requests blocked for insufficient safe data")
READY = Gauge("nvda_ready", "1 if a model is loaded and the agent is ready")
DQ_ISSUES = Counter("nvda_data_quality_issues_total", "Data-quality issues by reason (missing values, OHLC, ...)",
                    ["reason"])


def init_series() -> None:
    """Pre-create labelled series so dashboards/alerts have data before the first event."""
    from . import policy
    for s in ("PREDICTED", "ABSTAINED"):
        PREDICTIONS.labels(status=s)
    for o in ("promoted", "rejected", "failed"):
        RETRAINS.labels(outcome=o)
    for o in ("accepted", "retry", "rejected"):
        EVIDENCE.labels(outcome=o)
    DRIFT.set(0)
    READY.set(0)
    for name, v in (("ks_stat", policy.KS_STAT_THRESHOLD), ("vol_ratio_high", policy.VOL_RATIO_HIGH),
                    ("volume_z", policy.VOLUME_Z_THRESHOLD), ("return_mean_z", policy.RETURN_MEAN_Z_THRESHOLD),
                    ("fast_vol_ratio", policy.FAST_VOL_RATIO_HIGH), ("fast_volume_z", policy.FAST_VOLUME_Z_THRESHOLD)):
        DRIFT_THRESHOLD.labels(name=name).set(v)


init_series()
