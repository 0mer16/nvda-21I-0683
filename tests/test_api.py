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


def test_web_connect_flow(tmp_path, mock_factory):
    """Instructor pastes URL/token/session on GET / ; service validates, persists, starts listening."""
    mock = mock_factory()
    a = Agent(make_settings(tmp_path, mode="offline", MARKET_API_URL="", MARKET_API_TOKEN="", SESSION_ID=""))
    a.client_factory = lambda url, token: make_client(mock, token=token)
    app = create_app(agent=a, start_agent=False)
    with TestClient(app) as c:
        a.bootstrap()
        assert "Connect and start listening" in c.get("/").text
        assert c.get("/agent/status").json()["connection"]["connected"] is False
        bad = c.post("/connect", json={"url": "http://mock", "token": "wrong", "session_id": "mock-01"})
        assert bad.status_code == 400 and "401" in bad.json()["message"]
        assert c.post("/connect", json={"url": "ftp://x", "token": "t"}).status_code == 400
        mism = c.post("/connect", json={"url": "http://mock/v1", "token": "test-token", "session_id": "other"})
        assert mism.status_code == 400 and "mismatch" in mism.json()["message"]
        ok = c.post("/connect", json={"url": "http://mock/v1", "token": "test-token", "session_id": "mock-01"})
        assert ok.status_code == 200 and ok.json()["session_id"] == "mock-01"
        st = c.get("/agent/status").json()
        assert st["connection"]["connected"] and st["connection"]["url"] == "http://mock"
        assert "test-token" not in c.get("/agent/status").text + c.get("/lifecycle").text + c.get("/metrics").text
        mock.advance(); a.tick()
        assert len(mock.preds) == 1  # listening + predicting after the web connect
    # restart: saved connection is reloaded, no re-entry needed
    b = Agent(make_settings(tmp_path, mode="offline", MARKET_API_URL="", MARKET_API_TOKEN="", SESSION_ID=""))
    assert b.s.replay and b.connection_info()["source"] == "web"
    b.disconnect()
    assert not b.s.replay and not (tmp_path / "state" / "connection.json").exists()


def test_lifecycle_endpoint(tmp_path, mock_factory):
    mock = mock_factory()
    a = Agent(make_settings(tmp_path), client=make_client(mock))
    app = create_app(agent=a, start_agent=False)
    with TestClient(app) as c:
        a.bootstrap()
        mock.advance(); a.tick()
        life = c.get("/lifecycle").json()
        assert life["serving"]["version"].startswith("nvda-") and life["drift_checks_total"] >= 1
        assert life["policy"]["KS_STAT_THRESHOLD"] == 0.45 and life["promotions"]
        r = c.post("/retrain").json()
        assert r["retrain"] in ("STARTED", "DEFERRED")
        a._train_future.result(timeout=120)
        acts = [e["action"] for e in c.get("/lifecycle").json()["lifecycle_events"]]
        assert "QUALITY_CHECK" in acts
