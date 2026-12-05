"""Student-hosted REST API (port 8000). The agent runs in a background thread started with the app."""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import Body, FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics as M  # noqa: F401  (registers metrics before first scrape)
from .agent import Agent
from .config import ConfigError, load_settings
from .console import CONSOLE_HTML


def create_app(agent: Agent | None = None, start_agent: bool = True) -> FastAPI:
    state: dict = {"agent": agent, "error": None}
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["agent"] is None:
            try:
                state["agent"] = Agent(load_settings())
            except ConfigError as exc:
                # Replay without credentials is rejected clearly; the API still answers /health.
                state["error"] = str(exc)
                print(f"[config] {exc}", flush=True)
        if state["agent"] is not None and start_agent:
            threading.Thread(target=state["agent"].run_forever, args=(stop,), daemon=True, name="agent").start()
        yield
        stop.set()

    app = FastAPI(title="NVDA market intelligence", version="1.0.0", lifespan=lifespan)

    def roll() -> str | None:
        a = state["agent"]
        return a.s.roll_no if a else None

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": roll(), "config_error": state["error"]}

    @app.get("/ready")
    def ready():
        a = state["agent"]
        if a is None or not a.ready:
            return JSONResponse({"ready": False, "model_version": None, "error": state["error"]}, status_code=503)
        return {"ready": True, "model_version": a.registry.serving().version}

    @app.get("/prediction/latest")
    def latest():
        a = state["agent"]
        preds = a.store.predictions(a.session_id) if a else []
        if not preds:
            preds = a.store.predictions() if a else []
        if not preds:
            return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"}, status_code=404)
        last = preds[-1]
        return {**last["payload"], "submission_status": last["status"], "receipt": last["receipt"]}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def agent_status():
        a = state["agent"]
        if a is None:
            return {"roll_no": None, "last_event_id": None, "state": "CONFIG_ERROR", "last_action": None,
                    "model_version": None, "drift_detected": None, "last_receipt_id": None, "error": state["error"]}
        st = {k: a.status.get(k) for k in ("roll_no", "last_event_id", "state", "last_action", "model_version",
                                           "drift_detected", "last_receipt_id")}
        st.update(connection=a.connection_info())
        st.update(mode=a.s.data_mode, session_id=a.session_id, phase=a.phase, training_in_progress=not a.training_idle(),
                  retrain_pending=a.store.get("retrain_pending"), evidence=a.store.evidence_counts())
        return st

    # ------------------------------------------------------------------ live connection console
    @app.get("/", response_class=HTMLResponse)
    def console():
        return CONSOLE_HTML

    @app.post("/connect")
    def connect(body: dict = Body(...)):
        a = state["agent"]
        if a is None:
            return JSONResponse({"error_code": "NOT_READY", "message": state["error"]}, status_code=503)
        try:
            info = a.configure_replay(body.get("url", ""), body.get("token", ""), body.get("session_id", ""))
        except ValueError as exc:
            return JSONResponse({"error_code": "CONNECT_FAILED", "message": str(exc)}, status_code=400)
        return {"connected": True, **info}

    @app.post("/disconnect")
    def disconnect():
        a = state["agent"]
        if a is not None:
            a.disconnect()
        return {"connected": False}

    @app.get("/lifecycle")
    def lifecycle():
        a = state["agent"]
        if a is None:
            return JSONResponse({"error_code": "NOT_READY", "message": state["error"]}, status_code=503)
        return a.lifecycle()

    @app.post("/retrain")
    def retrain():
        """Manual trigger; runs the same frozen gate as drift-triggered retraining (never bypasses it)."""
        a = state["agent"]
        if a is None or not a.ready:
            return JSONResponse({"error_code": "NOT_READY", "message": "agent not ready"}, status_code=503)
        last = a.bars.series()[-1]["date"] if len(a.bars) else None
        outcome = a.request_retrain({"type": "manual_api"}, event_id=None, through=last)
        return {"retrain": outcome, "label_cutoff": last}

    return app


app = create_app()
