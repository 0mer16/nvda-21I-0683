"""Student-built mock of the instructor market API (contract v1 + v2 agent-events), for development only.

Replays synthetic sessions that continue after the development CSV (bootstrap-resampled returns), with
optional scenario injections, so the real agent can be exercised end-to-end without the central API.

Env: MOCK_TOKEN, MOCK_SESSION_ID, MOCK_DATASET, MOCK_EVENTS, MOCK_WAITING_SECONDS, MOCK_OPEN_SECONDS,
MOCK_CLOSED_SECONDS, MOCK_SCENARIO (e.g. "malformed_latest@3,repair@4,bad_old_row@5,duplicate@6,volshift@8,volume@8,flaky"),
MOCK_SEED, MOCK_MANUAL=1 (phases advanced only via POST /mock/advance; used by tests).
"""
from __future__ import annotations

import copy
import json
import os
import random
import threading
import time
import uuid
from datetime import date, datetime, timedelta, timezone

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .data import load_csv_bars

REQUIRED_PRED = ["schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
                 "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
                 "drift_detected", "reason_code"]
REQUIRED_EV = ["schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
               "outcome", "model_version", "details"]


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def next_business_day(d: str) -> str:
    x = date.fromisoformat(d) + timedelta(days=1)
    while x.weekday() >= 5:
        x += timedelta(days=1)
    return x.isoformat()


def parse_scenario(s: str) -> dict[str, int | bool]:
    out: dict = {}
    for part in filter(None, (p.strip() for p in (s or "").split(","))):
        if "@" in part:
            k, v = part.split("@", 1)
            out[k] = int(v)
        else:
            out[part] = True
    return out


class MockMarket:
    def __init__(self, history: list[dict], n_events: int = 12, scenario: str = "", seed: int = 7,
                 session_id: str = "mock-01", waiting: float = 10, open_s: float = 20, closed_s: float = 3,
                 manual: bool = False):
        self.session_id = session_id
        self.scn = parse_scenario(scenario)
        self.rng = random.Random(seed)
        self.n_events = n_events
        self.history = history[-1500:]
        self.future = self._synth(n_events + 1, seed)  # +1: the final target-day bar released at FINISHED
        self.waiting, self.open_s, self.closed_s, self.manual = waiting, open_s, closed_s, manual
        self.t0 = time.time()
        self.manual_state = {"phase": "WAITING", "event": 0, "opened_at": None}
        self.preds: dict[tuple, dict] = {}
        self.evidence: dict[tuple, dict] = {}
        self.lock = threading.Lock()
        self.calls: list[tuple[str, int]] = []

    # ---------------- data
    def _synth(self, n: int, seed: int) -> list[dict]:
        r = np.random.default_rng(seed)
        closes = np.array([b["close"] for b in self.history], float)
        rets = np.diff(np.log(closes))[-250:]
        vols = np.array([b["volume"] for b in self.history[-250:]], float)
        out, prev, d = [], self.history[-1], self.history[-1]["date"]
        for i in range(n):
            ev = i + 1  # this bar is released at event index ev
            ret = float(r.choice(rets))
            if "volshift" in self.scn and ev >= self.scn["volshift"]:
                ret *= 3.0
            vol = float(r.choice(vols))
            if "volume" in self.scn and ev >= self.scn["volume"]:
                vol *= 5.0
            d = next_business_day(d)
            close = prev["close"] * float(np.exp(ret))
            op = prev["close"] * float(np.exp(r.normal(0, 0.004)))
            hi = max(op, close) * (1 + abs(float(r.normal(0, 0.006))))
            lo = min(op, close) * (1 - abs(float(r.normal(0, 0.006))))
            bar = {"date": d, "open": round(op, 4), "high": round(hi, 4), "low": round(lo, 4),
                   "close": round(close, 4), "volume": int(vol)}
            out.append(bar)
            prev = bar
        return out

    # ---------------- clock
    def state(self) -> tuple[str, int, float | None]:
        """(phase, event_index 1..n or 0, deadline_ts)."""
        if self.manual:
            m = self.manual_state
            dl = (m["opened_at"] + self.open_s) if m["phase"] == "OPEN" and m["opened_at"] else None
            return m["phase"], m["event"], dl
        el = time.time() - self.t0
        if el < self.waiting:
            return "WAITING", 0, None
        el -= self.waiting
        slot = self.open_s + self.closed_s
        i = int(el // slot)
        if i >= self.n_events:
            return "FINISHED", self.n_events, None
        start = self.t0 + self.waiting + i * slot
        if el - i * slot < self.open_s:
            return "OPEN", i + 1, start + self.open_s
        return "CLOSED", i + 1, start + self.open_s

    def advance(self, to: str | None = None) -> dict:
        m = self.manual_state
        if to == "CLOSED" or (to is None and m["phase"] == "OPEN"):
            m["phase"] = "CLOSED"
        elif to == "FINISHED" or (to is None and m["event"] >= self.n_events):
            m["phase"] = "FINISHED"
        else:
            m["phase"], m["event"], m["opened_at"] = "OPEN", m["event"] + 1, time.time()
        return dict(m)

    def event_id(self, i: int) -> str:
        return f"evt-{i:04d}"

    def visible(self, i: int, finished: bool = False) -> list[dict]:
        n = i + (1 if finished else 0)
        bars = copy.deepcopy(self.history + self.future[:n])
        s = self.scn
        if not finished and i:
            if s.get("malformed_latest") == i:
                bars[-1]["close"] = None
            if s.get("bad_old_row") == i:
                bars[-5]["volume"] = -100
            if s.get("duplicate") == i:
                bars.append(copy.deepcopy(bars[-1]))
            if s.get("bad_ohlc") == i:
                bars[-1]["low"] = bars[-1]["high"] * 1.1
        return bars

    def session(self) -> dict:
        ph, i, dl = self.state()
        base = {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": ph, "poll_seconds": 1,
                "evidence_deadline_utc": None}
        if ph == "WAITING":
            return {**base, "as_of": None, "next_session": None, "event_id": None, "deadline_utc": None}
        if ph == "FINISHED":
            fin = self.future[self.n_events - 1]["date"] if self.n_events else self.history[-1]["date"]
            return {**base, "as_of": self.future[self.n_events]["date"], "next_session": None, "event_id": None,
                    "deadline_utc": None, "evidence_deadline_utc": iso(time.time() + 600), "final_forecast_as_of": fin}
        as_of = self.future[i - 1]["date"]
        return {**base, "as_of": as_of, "next_session": self.future[i]["date"], "event_id": self.event_id(i),
                "deadline_utc": iso(dl) if dl else None}


def create_mock_app(m: MockMarket, token: str = "mock-token") -> FastAPI:
    app = FastAPI(title="mock instructor market API")

    def err(code: int, ec: str, msg: str, headers: dict | None = None):
        return JSONResponse({"error_code": ec, "message": msg}, status_code=code, headers=headers)

    def auth(req: Request):
        if req.headers.get("authorization") != f"Bearer {token}":
            return err(401, "UNAUTHORIZED", "invalid credentials")
        return None

    def flaky(path: str):
        if m.scn.get("flaky") and m.rng.random() < 0.3:
            return err(503, "UNAVAILABLE", "injected transient failure", {"Retry-After": "1"})
        return None

    @app.get("/v1/session")
    def session(req: Request):
        return auth(req) or flaky("session") or m.session()

    @app.get("/v1/bars")
    def bars(req: Request, limit: int = 750):
        if (a := auth(req)):
            return a
        if not 1 <= limit <= 1500:
            return err(422, "INVALID_LIMIT", "limit must be 1..1500")
        s = m.session()
        ph, i, _ = m.state()
        if ph == "WAITING":
            return {"session_id": m.session_id, "event_id": None, "as_of": None, "bars": m.visible(0)[-limit:]}
        b = m.visible(i, finished=(ph == "FINISHED"))[-limit:]
        return {"session_id": m.session_id, "event_id": s["event_id"], "as_of": s["as_of"], "bars": b}

    @app.post("/v1/predictions")
    async def predictions(req: Request):
        if (a := auth(req)):
            return a
        if (f := flaky("pred")):
            return f
        try:
            p = await req.json()
        except Exception:  # noqa: BLE001
            return err(422, "INVALID_JSON", "body is not JSON")
        missing = [k for k in REQUIRED_PRED if k not in p]
        if missing or p.get("schema_version") != "1.0":
            return err(422, "INVALID_PAYLOAD", f"missing {missing}")
        if p["status"] == "PREDICTED":
            pu = p["probability_up"]
            if not isinstance(pu, (int, float)) or not 0 <= pu <= 1 or p["direction"] != ("UP" if pu > 0.5 else "DOWN"):
                return err(422, "INVALID_PAYLOAD", "probability/direction inconsistent")
        elif p["status"] == "ABSTAINED":
            if p["direction"] is not None or p["probability_up"] is not None or p["reason_code"] not in (
                    "INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"):
                return err(422, "INVALID_PAYLOAD", "bad abstention")
        else:
            return err(422, "INVALID_PAYLOAD", "bad status")
        if p["session_id"] != m.session_id:
            return err(403, "IDENTITY_MISMATCH", "session mismatch")
        key = (p["session_id"], p["roll_no"], p["event_id"])
        with m.lock:
            if key in m.preds:
                prev = m.preds[key]
                if prev["payload"] == p:
                    return JSONResponse(prev["receipt"], status_code=200)
                return err(409, "CONFLICT", "conflicting duplicate submission")
            ph, i, dl = m.state()
            if ph != "OPEN" or p["event_id"] != m.event_id(i) or (dl and time.time() > dl):
                return err(409, "EVENT_CLOSED", "event is closed or stale")
            s = m.session()
            if p["as_of"] != s["as_of"] or p["target_date"] != s["next_session"]:
                return err(422, "INVALID_PAYLOAD", "as_of/target_date mismatch")
            rec = {"receipt_id": uuid.uuid4().hex, "accepted_at": iso(time.time()), "status": "ACCEPTED"}
            m.preds[key] = {"payload": p, "receipt": rec}
        return JSONResponse(rec, status_code=201)

    @app.post("/v1/agent-events")
    async def agent_events(req: Request):
        if (a := auth(req)):
            return a
        raw = await req.body()
        if len(raw) > 64 * 1024:
            return err(413, "TOO_LARGE", "max 64 KiB")
        if (f := flaky("ev")):
            return f
        try:
            p = json.loads(raw)
        except ValueError:
            return err(422, "INVALID_JSON", "body is not JSON")
        missing = [k for k in REQUIRED_EV if k not in p]
        if missing or not isinstance(p.get("details"), dict) or not p.get("evidence_id") or len(p["evidence_id"]) > 128:
            return err(422, "INVALID_PAYLOAD", f"missing/invalid {missing}")
        if p["session_id"] != m.session_id:
            return err(403, "IDENTITY_MISMATCH", "session mismatch")
        key = (p["session_id"], p["roll_no"], p["evidence_id"])
        with m.lock:
            if key in m.evidence:
                prev = m.evidence[key]
                if prev["payload"] == p:
                    return JSONResponse(prev["receipt"], status_code=200)
                return err(409, "CONFLICT", "evidence_id reused with different content")
            rec = {"receipt_id": uuid.uuid4().hex, "accepted_at": iso(time.time()), "status": "ACCEPTED"}
            m.evidence[key] = {"payload": p, "receipt": rec}
        return JSONResponse(rec, status_code=201)

    @app.post("/mock/advance")
    def advance(to: str | None = None):
        return m.advance(to)

    @app.get("/mock/state")
    def mock_state():
        acts: dict[str, int] = {}
        for v in m.evidence.values():
            acts[v["payload"]["action"]] = acts.get(v["payload"]["action"], 0) + 1
        return {"session": m.session(), "predictions": [v["payload"] for v in m.preds.values()],
                "evidence_by_action": acts, "scenario": m.scn}

    return app


def app_from_env() -> FastAPI:
    hist, _ = load_csv_bars(os.environ.get("MOCK_DATASET", "/data/nvda.csv"))
    m = MockMarket(hist, n_events=int(os.environ.get("MOCK_EVENTS", "12")), scenario=os.environ.get("MOCK_SCENARIO", ""),
                   seed=int(os.environ.get("MOCK_SEED", "7")), session_id=os.environ.get("MOCK_SESSION_ID", "mock-01"),
                   waiting=float(os.environ.get("MOCK_WAITING_SECONDS", "20")),
                   open_s=float(os.environ.get("MOCK_OPEN_SECONDS", "20")),
                   closed_s=float(os.environ.get("MOCK_CLOSED_SECONDS", "4")),
                   manual=os.environ.get("MOCK_MANUAL") == "1")
    return create_mock_app(m, os.environ.get("MOCK_TOKEN", "mock-token"))
