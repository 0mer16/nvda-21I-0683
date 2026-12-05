from fastapi.testclient import TestClient

from conftest import make_client, make_settings
from nvda.agent import Agent
from nvda.api import create_app

REQUIRED_METRICS = ["nvda_predictions_total", "nvda_data_validation_failures_total", "nvda_drift_detected",
                    "nvda_model_retrains_total", "nvda_prediction_latency_seconds", "nvda_submission_failures_total"]


def test_endpoints(tmp_path, mock_factory):
    mock = mock_factory()
    a = Agent(make_settings(tmp_path), client=make_client(mock))
    app = create_app(agent=a, start_agent=False)
    with TestClient(app) as c:
        assert c.get("/health").json() == {"status": "ok", "roll_no": "21I-0683", "config_error": None}
        assert c.get("/ready").status_code == 503  # not bootstrapped yet
        assert c.get("/prediction/latest").status_code == 404
        a.bootstrap()
        r = c.get("/ready").json()
        assert r["ready"] is True and r["model_version"].startswith("nvda-")
        mock.advance(); a.tick()
        latest = c.get("/prediction/latest").json()
        assert latest["event_id"] == "evt-0001" and latest["submission_status"] == "ACCEPTED"
        st = c.get("/agent/status").json()
        for k in ("roll_no", "last_event_id", "state", "last_action", "model_version", "drift_detected",
                  "last_receipt_id"):
            assert k in st
        assert st["last_receipt_id"]
        text = c.get("/metrics").text
        for m in REQUIRED_METRICS:
            assert m in text
        assert "test-token" not in text
