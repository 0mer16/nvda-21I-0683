"""Agent end-to-end against the student mock: prediction contract, idempotence, restart, abstention, evidence."""
import json
import re

import pytest

from conftest import make_client, make_settings
from nvda import agent as agent_mod
from nvda.agent import Agent
from nvda.config import ConfigError, load_settings

HEX64 = re.compile(r"^[0-9a-f]{64}$")


def boot(tmp_path, mock):
    a = Agent(make_settings(tmp_path), client=make_client(mock))
    a.bootstrap()
    return a


def run_event(a, mock):
    mock.advance()          # -> OPEN next event
    a.tick()
    return mock


def jsonl(path):
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def test_predicted_payload_contract(tmp_path, mock_factory):
    mock = mock_factory()
    a = boot(tmp_path, mock)
    a.tick()  # WAITING warm-up
    run_event(a, mock)
    preds = list(mock.preds.values())
    assert len(preds) == 1
    p = preds[0]["payload"]
    s = mock.session()
    assert p["status"] == "PREDICTED" and p["reason_code"] == "OK"
    assert 0 <= p["probability_up"] <= 1 and p["direction"] == ("UP" if p["probability_up"] > 0.5 else "DOWN")
    assert (p["event_id"], p["as_of"], p["target_date"]) == (s["event_id"], s["as_of"], s["next_session"])
    assert p["roll_no"] == "21I-0683" and p["symbol"] == "NVDA" and p["schema_version"] == "1.0"
    assert HEX64.match(p["model_sha256"]) and HEX64.match(p["data_sha256"])
    assert p["trained_through"] <= p["as_of"] and isinstance(p["drift_detected"], bool)
    log = jsonl(tmp_path / "predictions.jsonl")
    assert log[-1]["http_status"] == 201 and log[-1]["receipt"]["receipt_id"]
    for k in ("timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload", "http_status",
              "receipt", "error"):
        assert k in log[-1]
    assert "token" not in (tmp_path / "predictions.jsonl").read_text().lower()


def test_repeated_poll_and_restart_do_not_resubmit(tmp_path, mock_factory):
    mock = mock_factory()
    a = boot(tmp_path, mock)
    run_event(a, mock)
    first = list(mock.preds.values())[0]["payload"]
    a.tick(); a.tick()  # repeated polls of the same OPEN event
    b = Agent(make_settings(tmp_path), client=make_client(mock))  # simulated restart, same volumes
    b.bootstrap()
    b.tick()
    assert len(mock.preds) == 1 and list(mock.preds.values())[0]["payload"] == first
    assert len(jsonl(tmp_path / "predictions.jsonl")) == 1


def test_pending_payload_resent_identically_after_crash(tmp_path, mock_factory):
    mock = mock_factory()
    a = boot(tmp_path, mock)
    mock.advance()
    sess = mock.session()
    real_submit = a._submit
    a._submit = lambda payload, deadline: "CRASHED"  # decision persisted, process dies before POST
    a.process_event(sess)
    saved = a.store.prediction("mock-01", sess["event_id"])
    assert saved["status"] == "PENDING"
    b = Agent(make_settings(tmp_path), client=make_client(mock))
    b.bootstrap()
    b.tick()
    assert list(mock.preds.values())[0]["payload"] == saved["payload"]
    assert b.store.prediction("mock-01", sess["event_id"])["status"] == "ACCEPTED"
    a._submit = real_submit


def test_identical_retry_gets_original_receipt_and_conflict_is_409(tmp_path, mock_factory):
    mock = mock_factory()
    a = boot(tmp_path, mock)
    run_event(a, mock)
    p = list(mock.preds.values())[0]["payload"]
    r1 = a.client.post("/v1/predictions", p)
    assert r1.http_status == 200 and r1.receipt == list(mock.preds.values())[0]["receipt"]
    r2 = a.client.post("/v1/predictions", {**p, "probability_up": 0.123456, "direction": "DOWN"})
    assert r2.http_status == 409


def test_malformed_latest_bar_abstains_invalid_data(tmp_path, mock_factory):
    mock = mock_factory("malformed_latest@1")
    a = boot(tmp_path, mock)
    run_event(a, mock)
    p = list(mock.preds.values())[0]["payload"]
    assert p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA"
    assert p["direction"] is None and p["probability_up"] is None and isinstance(p["drift_detected"], bool)
    ev = jsonl(tmp_path / "agent_events.jsonl")
    assert any(e["action"] == "VALIDATE" and e["outcome"] == "FAILED" for e in ev)
    snap = list((tmp_path / "snapshots" / "mock-01").glob("evt-0001*.json"))[0]
    raw = json.loads(snap.read_text())
    assert raw["bars"][-1]["close"] is None  # original malformed snapshot preserved


def test_bad_old_row_excluded_but_still_predicts(tmp_path, mock_factory):
    mock = mock_factory("bad_old_row@1,duplicate@1")
    a = boot(tmp_path, mock)
    run_event(a, mock)
    p = list(mock.preds.values())[0]["payload"]
    assert p["status"] == "PREDICTED"


def test_transient_failures_retried_within_deadline(tmp_path, mock_factory):
    mock = mock_factory("flaky", n_events=3)
    a = boot(tmp_path, mock)
    for _ in range(3):
        mock.advance()
        for _ in range(30):  # session polls can also fail with 503: agent backs off and polls again
            a.tick()
            if len(mock.preds) == mock.manual_state["event"]:
                break
        mock.advance("CLOSED")
    assert len(mock.preds) == 3
    log = jsonl(tmp_path / "predictions.jsonl")
    assert all(r["payload"] == next(x for x in log if x["event_id"] == r["event_id"])["payload"] for r in log)


def test_closed_event_gets_409_and_no_blind_retry(tmp_path, mock_factory):
    mock = mock_factory(open_s=0.0)  # deadline already passed when the agent submits
    a = boot(tmp_path, mock)
    mock.advance()
    a.process_event(mock.session())
    rows = jsonl(tmp_path / "predictions.jsonl")
    assert rows[-1]["http_status"] == 409 and len(rows) == 1


def test_labels_mature_and_finished_settles(tmp_path, mock_factory):
    mock = mock_factory(n_events=3)
    a = boot(tmp_path, mock)
    for _ in range(3):
        run_event(a, mock)
        mock.advance("CLOSED")
    mock.advance("FINISHED")
    a.tick()
    m = a.store.matured("mock-01")
    assert len(m) == 3 and all(r["y"] in (0, 1) for r in m)
    assert a.status["state"] == "FINISHED"


def test_evidence_delivered_with_drift_check_per_event(tmp_path, mock_factory):
    mock = mock_factory(n_events=2)
    a = boot(tmp_path, mock)
    for _ in range(2):
        run_event(a, mock)
        mock.advance("CLOSED")
    while a.flush_evidence():
        pass
    acts = [v["payload"] for v in mock.evidence.values()]
    drift = [e for e in acts if e["action"] == "DRIFT_CHECK"]
    assert {e["event_id"] for e in drift} == {"evt-0001", "evt-0002"}
    assert all("statistic" in e["details"] and "threshold" in e["details"] for e in drift)
    rec = jsonl(tmp_path / "agent_receipts.jsonl")
    assert all(k in rec[0] for k in ("payload", "http_status", "receipt", "timestamp_utc", "error"))
    # re-sending the same envelope is idempotent
    r = a.client.post("/v1/agent-events", acts[0])
    assert r.http_status == 200


def test_drift_alert_triggers_retraining_automatically(tmp_path, mock_factory, monkeypatch):
    mock = mock_factory(n_events=2)
    a = boot(tmp_path, mock)
    real = agent_mod.input_drift

    def forced(frame, ref):
        out = real(frame, ref)
        out.update(detected=True, triggers=["volatility"])
        return out
    monkeypatch.setattr(agent_mod, "input_drift", forced)
    run_event(a, mock)
    a._train_future.result(timeout=120)
    ev = jsonl(tmp_path / "agent_events.jsonl")
    acts = [e["action"] for e in ev]
    assert "RETRAIN_REQUESTED" in acts and "QUALITY_CHECK" in acts
    assert ("PROMOTE" in acts) or ("REJECT" in acts)
    p = list(mock.preds.values())[0]["payload"]
    assert p["drift_detected"] is True and p["status"] == "PREDICTED"  # drift alone never causes abstention
    # persisting drift within the cooldown does not re-trigger
    mock.advance("CLOSED"); run_event(a, mock)
    later = [e for e in jsonl(tmp_path / "agent_events.jsonl") if e["action"] == "RETRAIN_REQUESTED"]
    assert len(later) == 1


def test_replay_requires_credentials():
    with pytest.raises(ConfigError):
        load_settings({"ROLL_NO": "21I-0683", "DATA_MODE": "replay"})
    s = load_settings({"ROLL_NO": "0123", "DATA_MODE": "offline"})
    assert s.roll_no == "0123" and not s.replay  # leading zeros preserved; offline needs no credentials
