"""Generate monitoring/grafana/dashboards/nvda.json (data quality, drift, submissions, latency, lifecycle)."""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prom"}
panels, y = [], 0


def panel(title, kind, exprs, w=12, h=7, unit=None, legend=None, desc=""):
    global y
    pid = len(panels) + 1
    x = 0 if (pid % 2 == 1 or w == 24) else 12
    p = {"id": pid, "title": title, "type": kind, "datasource": DS, "description": desc,
         "gridPos": {"x": x, "y": y, "w": w, "h": h},
         "targets": [{"refId": chr(65 + i), "datasource": DS, "expr": e, "legendFormat": (legend or [""] * 9)[i]}
                     for i, e in enumerate(exprs)],
         "fieldConfig": {"defaults": {"unit": unit} if unit else {}, "overrides": []}, "options": {}}
    panels.append(p)
    if x == 12 or w == 24:
        y += h


def row(title):
    global y
    panels.append({"id": len(panels) + 1, "type": "row", "title": title, "collapsed": False,
                   "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}})
    y += 1


row("Submissions & agent")
panel("Accepted predictions by status", "timeseries", ['sum by (status) (nvda_predictions_total)'], legend=["{{status}}"])
panel("Submission failures / evidence delivery", "timeseries",
      ['nvda_submission_failures_total', 'sum by (outcome) (nvda_evidence_posts_total)', 'nvda_evidence_pending'],
      legend=["submission failures", "evidence {{outcome}}", "evidence pending"])
panel("Event processing latency (p50 / p95)", "timeseries",
      ['histogram_quantile(0.5, sum by (le) (rate(nvda_prediction_latency_seconds_bucket[5m])))',
       'histogram_quantile(0.95, sum by (le) (rate(nvda_prediction_latency_seconds_bucket[5m])))'],
      unit="s", legend=["p50", "p95"])
panel("Deadline margin at receipt / session phase", "timeseries",
      ['nvda_deadline_margin_seconds', 'nvda_session_phase'], legend=["margin (s)", "{{phase}}"])
row("Data quality")
panel("Validation failures (total) / invalid rows in latest snapshot", "timeseries",
      ['nvda_data_validation_failures_total', 'nvda_snapshot_invalid_rows'], legend=["validation failures", "invalid rows"])
panel("Data-quality issues by reason", "timeseries", ['sum by (reason) (nvda_data_quality_issues_total)'],
      legend=["{{reason}}"], desc="missing values, non-finite, OHLC violations, negative volume, duplicates, gaps")
row("Drift")
panel("Drift detected (0/1)", "stat", ['nvda_drift_detected'])
panel("Drift statistics vs thresholds", "timeseries",
      ['nvda_drift_statistic', 'nvda_drift_threshold'], legend=["stat {{name}}", "threshold {{name}}"])
panel("Rolling Brier on matured labels (model vs baseline)", "timeseries", ['nvda_rolling_brier'],
      legend=["{{series}}"])
panel("Matured labels / abstentions", "timeseries", ['nvda_matured_labels', 'sum by (reason_code) (nvda_abstentions_total)'],
      legend=["matured", "abstain {{reason_code}}"])
row("Model lifecycle")
panel("Retrains by outcome", "timeseries", ['sum by (outcome) (nvda_model_retrains_total)', 'nvda_retrain_blocked_total'],
      legend=["{{outcome}}", "blocked"])
panel("Serving model", "table", ['nvda_model_info'], desc="version, sha256, kind, trained_through")
panel("Last probability_up", "timeseries", ['nvda_last_probability_up'], unit="percentunit")
panel("Ready / service up", "timeseries", ['nvda_ready', 'up{job="nvda-app"}'], legend=["ready", "up"])

dash = {"uid": "nvda-ops", "title": "NVDA Market Intelligence — Operations", "schemaVersion": 39, "version": 1,
        "refresh": "10s", "time": {"from": "now-1h", "to": "now"}, "timezone": "utc", "tags": ["nvda", "mlops"],
        "panels": panels, "templating": {"list": []}, "annotations": {"list": []}}
out = Path(__file__).resolve().parents[1] / "monitoring" / "grafana" / "dashboards" / "nvda.json"
out.write_text(json.dumps(dash, indent=2), encoding="utf-8")
print(out, len(panels), "panels")
