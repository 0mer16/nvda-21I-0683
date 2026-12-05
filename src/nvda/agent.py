"""Operational agent: listener loop + rule-based decision policy that calls tools.

Tools: FETCH, VALIDATE, DRIFT_CHECK, PREDICT/ABSTAIN, SUBMIT, RETRAIN (background) and evidence delivery.
Every decision is persisted to agent_events.jsonl and (replay only) queued for central delivery.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import metrics as M
from . import policy
from .config import Settings
from .data import BarStore, bars_to_frame, data_sha256, load_csv_bars, validate_snapshot
from .drift import input_drift, performance_drift, reference_stats
from .features import base_rate_series, build_labels
from .lifecycle import train_and_gate
from .market import FatalError, MarketClient, TransientError, is_transient, parse_utc, retry_after_seconds, sleep_until
from .registry import Registry, Serving
from .store import JsonlLog, StateStore, clamp_details, utcnow

SYMBOL = "NVDA"
SCHEMA = "1.0"
CENTRAL_ACTIONS_SKIP = {"FETCH"}  # everything else is also delivered to /v1/agent-events


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


class Agent:
    def __init__(self, settings: Settings, client: MarketClient | None = None):
        self.s = settings
        root = settings.evidence_path
        root.mkdir(parents=True, exist_ok=True)
        self.store = StateStore(root / "state" / "agent.db")
        self.log = JsonlLog(root)
        self.registry = Registry(root)
        self.bars = BarStore(root / "state" / "valid_bars.json")
        self.snap_dir = root / "snapshots"
        self.client = client
        self.client_factory = lambda url, token: MarketClient(url, token, self.s.http_timeout)
        self.connection_source = "env" if settings.replay else None
        if not settings.replay:
            self._load_saved_connection()
        if self.client is None and self.s.replay:
            self.client = self.client_factory(self.s.market_api_url, self.s.market_api_token)
        self.trainer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trainer")
        self._train_future: Future | None = None
        self._lock = threading.RLock()
        self.session_id: str | None = self.store.get("session_id")
        self.phase: str | None = None
        self.evidence_deadline: float | None = None
        self.status = {"roll_no": settings.roll_no, "last_event_id": self.store.get("last_event_id"),
                       "state": "STARTING", "last_action": None, "model_version": None,
                       "drift_detected": bool(self.store.get("drift_detected", False)),
                       "last_receipt_id": self.store.get("last_receipt_id")}
        self.ready = False
        self.processing = threading.Event()  # set while a live event is being decided/submitted

    # ------------------------------------------------------------------ evidence
    def emit(self, action: str, outcome: str, details: dict, event_id: str | None = None,
             model_version: str | None = None, central: bool = True) -> None:
        mv = model_version if model_version is not None else self.status.get("model_version")
        det = clamp_details(details)
        rec = {"timestamp_utc": utcnow(), "roll_no": self.s.roll_no, "session_id": self.session_id,
               "event_id": event_id, "action": action, "outcome": outcome, "model_version": mv, "details": det}
        self.log.append("agent_events.jsonl", rec)
        self.status["last_action"] = action
        if central and self.s.replay and self.session_id and action not in CENTRAL_ACTIONS_SKIP:
            sid = self.session_id

            def make(rid: int) -> dict:
                return {"schema_version": SCHEMA, "roll_no": self.s.roll_no, "session_id": sid, "event_id": event_id,
                        "evidence_id": f"{(event_id or 'session')[:60]}-{action.lower()}-{rid}",
                        "timestamp_utc": rec["timestamp_utc"], "action": action, "outcome": outcome,
                        "model_version": mv, "details": det}
            self.store.enqueue_evidence(make)

    # ------------------------------------------------------------------ bootstrap
    def bootstrap(self) -> None:
        self.status["state"] = "BOOTSTRAPPING"
        self.registry.ensure_fallback()
        if len(self.bars) == 0 and self.s.dataset_path.exists():
            bars, rep = load_csv_bars(self.s.dataset_path)
            self.bars.merge(bars)
            if rep.invalid:
                M.VALIDATION_FAILURES.inc(len(rep.invalid))
            self.emit("VALIDATE", "DATASET_LOADED", {"path": str(self.s.dataset_path), **rep.summary()}, central=False)
        if self.registry.current_pointer() is None and len(self.bars) > 0:
            self._wait_for_mlflow(90)
            self._train_sync({"type": "initial", "reason": "no promoted model at startup"}, event_id=None)
        self._refresh_model_status()
        self.ready = True
        M.READY.set(1)
        self.status["state"] = "OFFLINE_IDLE" if not self.s.replay else "LISTENING"

    def _wait_for_mlflow(self, seconds: float) -> bool:
        """Best effort so the initial run is recorded; training never depends on MLflow being up."""
        uri = self.s.mlflow_tracking_uri
        if not uri.startswith("http"):
            return False
        import httpx
        end = time.time() + seconds
        while time.time() < end:
            try:
                if httpx.get(uri.rstrip("/") + "/health", timeout=3).status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(3)
        self.emit("ERROR", "MLFLOW_UNAVAILABLE_AT_BOOT", {"uri": uri, "waited_s": seconds}, central=False)
        return False

    def _refresh_model_status(self) -> Serving:
        sv = self.registry.serving()
        if self.status.get("model_version") != sv.version:
            ptr = self.registry.current_pointer() or {}
            M.MODEL_INFO.info({"version": sv.version, "sha256": sv.sha256, "kind": sv.kind,
                               "trained_through": str(sv.trained_through)})
            if ptr.get("promoted_at"):
                M.MODEL_PROMOTED_TS.set(parse_utc(ptr["promoted_at"]) or 0)
        self.status["model_version"] = sv.version
        return sv

    # ------------------------------------------------------------------ training
    def _train_sync(self, trigger: dict, event_id: str | None, through: str | None = None) -> dict:
        df = bars_to_frame(self.bars.series(through=through))
        incumbent = self.registry.serving() if self.registry.current_pointer() else None

        def emit(action, outcome, details):
            self.emit(action, outcome, details, event_id=event_id)
        try:
            res = train_and_gate(df, registry=self.registry, incumbent=incumbent, trigger=trigger,
                                 mlflow_uri=self.s.mlflow_tracking_uri, emit=emit)
        except Exception as exc:  # noqa: BLE001
            self.emit("ERROR", "TRAINING_EXCEPTION", {"error": repr(exc), "trace": traceback.format_exc()[-2000:]},
                      event_id=event_id)
            res = {"outcome": "FAILED", "error": str(exc)}
        outcome = res["outcome"]
        if outcome == "BLOCKED":
            M.RETRAIN_BLOCKED.inc()
            self.store.set("retrain_pending", trigger)
        else:
            M.RETRAINS.labels(outcome={"PROMOTED": "promoted", "REJECTED": "rejected"}.get(outcome, "failed")).inc()
            self.store.set("retrain_pending", None)
        self._refresh_model_status()
        return res

    def request_retrain(self, trigger: dict, event_id: str | None, through: str | None) -> str:
        with self._lock:
            if self._train_future is not None and not self._train_future.done():
                self.emit("RETRAIN_REQUESTED", "DEFERRED_TRAINING_IN_PROGRESS", {"trigger": trigger}, event_id=event_id)
                self.store.set("retrain_pending", trigger)
                return "DEFERRED"
            self.emit("RETRAIN_REQUESTED", "STARTED", {"trigger": trigger, "label_cutoff": through,
                                                       "data_rows_visible": len(self.bars)}, event_id=event_id)
            self._train_future = self.trainer.submit(self._train_sync, trigger, event_id, through)
            return "STARTED"

    def training_idle(self) -> bool:
        return self._train_future is None or self._train_future.done()

    # ------------------------------------------------------------------ main loop
    def run_forever(self, stop: threading.Event) -> None:
        try:
            self.bootstrap()
        except Exception as exc:  # noqa: BLE001
            self.status["state"] = "BOOTSTRAP_ERROR"
            self.emit("ERROR", "BOOTSTRAP_FAILED", {"error": repr(exc), "trace": traceback.format_exc()[-2000:]},
                      central=False)
        evidence_started = False
        while not stop.is_set():
            if not self.s.replay or self.client is None:
                # Offline: serve the API only and never contact the central API. A connection configured on
                # the web page (POST /connect) switches this loop to replay without a restart.
                if self.ready:
                    self.status["state"] = "OFFLINE_IDLE"
                stop.wait(1.0)
                continue
            if not evidence_started:
                threading.Thread(target=self._evidence_loop, args=(stop,), daemon=True, name="evidence").start()
                evidence_started = True
            interval = self.tick()
            stop.wait(interval)

    # ------------------------------------------------------------------ live connection (web page or env)
    @property
    def connection_file(self) -> Path:
        return self.s.evidence_path / "state" / "connection.json"

    def _load_saved_connection(self) -> None:
        """A connection saved from the web page survives restarts (env DATA_MODE=replay takes precedence)."""
        if self.connection_file.exists():
            c = json.loads(self.connection_file.read_text("utf-8"))
            self.s = dataclasses.replace(self.s, data_mode="replay", market_api_url=c["url"],
                                         market_api_token=c["token"], session_id=c.get("session_id") or "")
            self.connection_source = "web"

    def configure_replay(self, url: str, token: str, session_id: str = "") -> dict:
        """Validate instructor credentials against GET /v1/session, persist them, and start listening."""
        url = (url or "").strip().rstrip("/")
        if url.endswith("/v1"):
            url = url[:-3]
        token, session_id = (token or "").strip(), (session_id or "").strip()
        if not url.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")
        if not token:
            raise ValueError("token is required")
        client = self.client_factory(url, token)
        try:
            sess = client.get_session()
        except FatalError as exc:
            raise ValueError(f"instructor API rejected the request (HTTP {exc.status}); check token/URL") from exc
        except TransientError as exc:
            raise ValueError(f"instructor API not reachable: {exc}") from exc
        if not isinstance(sess, dict) or "phase" not in sess:
            raise ValueError("URL did not return a session object; is it the base URL without /v1?")
        if session_id and sess.get("session_id") and sess["session_id"] != session_id:
            raise ValueError(f"session id mismatch: server reports {sess['session_id']!r}")
        self.connection_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.connection_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"url": url, "token": token, "session_id": session_id or sess.get("session_id"),
                                   "saved_at": utcnow()}), "utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:  # pragma: no cover
            pass
        tmp.replace(self.connection_file)
        with self._lock:
            self.s = dataclasses.replace(self.s, data_mode="replay", market_api_url=url, market_api_token=token,
                                         session_id=session_id or sess.get("session_id") or "")
            self.client = client
            self.connection_source = "web"
        info = {"url": url, "session_id": sess.get("session_id"), "phase": sess.get("phase"),
                "as_of": sess.get("as_of"), "event_id": sess.get("event_id"), "source": "web"}
        self.emit("FETCH", "CONNECTED", info, central=False)
        return info

    def disconnect(self) -> None:
        if self.connection_file.exists():
            self.connection_file.unlink()
        with self._lock:
            self.s = dataclasses.replace(self.s, data_mode="offline", market_api_url="", market_api_token="",
                                         session_id="")
            self.client = None
            self.connection_source = None
        self.emit("FETCH", "DISCONNECTED", {"source": "web"}, central=False)

    def connection_info(self) -> dict:
        """Safe to expose: never includes the token."""
        return {"mode": self.s.data_mode, "connected": bool(self.s.replay and self.client is not None),
                "url": self.s.market_api_url or None, "session_id": self.s.session_id or None,
                "source": self.connection_source, "token_set": bool(self.s.market_api_token)}

    def lifecycle(self, n: int = 30) -> dict:
        from . import policy as P
        ev = self.log.tail("agent_events.jsonl", 2000)
        life = [e for e in ev if e["action"] in ("RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT")]
        drift = [e for e in ev if e["action"] == "DRIFT_CHECK"]
        promos = self.log.tail("models/promotions.jsonl", n) if (self.s.evidence_path / "models").exists() else []
        sv = self.registry.serving()
        return {
            "serving": {"version": sv.version, "sha256": sv.sha256, "kind": sv.kind,
                        "trained_through": sv.trained_through},
            "training_in_progress": not self.training_idle(),
            "retrain_pending": self.store.get("retrain_pending"),
            "drift_detected": bool(self.store.get("drift_detected", False)),
            "last_drift_check": drift[-1] if drift else None,
            "drift_checks_total": len(drift),
            "lifecycle_events": life[-n:],
            "promotions": [{k: p.get(k) for k in ("version", "sha256", "trained_through", "promoted_at", "previous",
                                                  "reason")} for p in promos],
            "policy": {k: getattr(P, k) for k in dir(P) if k.isupper()},
        }

    def tick(self) -> float:
        """One poll. Returns seconds to wait before the next poll."""
        try:
            sess = self.client.get_session()
        except TransientError as exc:
            self.status["state"] = "BACKOFF"
            return max(exc.retry_after or 0, self.s.poll_seconds)
        except FatalError as exc:
            self.status["state"] = "CONFIG_ERROR"
            self.emit("ERROR", f"SESSION_HTTP_{exc.status}", {"error": str(exc)}, central=False)
            return max(30.0, self.s.poll_seconds)
        M.LAST_POLL.set(time.time())
        poll = float(sess.get("poll_seconds") or self.s.poll_seconds)
        phase = sess.get("phase")
        sid = sess.get("session_id")
        if sid and sid != self.session_id:
            if self.s.session_id and sid != self.s.session_id:
                self.emit("ERROR", "SESSION_ID_MISMATCH", {"configured": self.s.session_id, "server": sid},
                          central=False)
            self.session_id = sid
            self.store.set("session_id", sid)
        if sess.get("evidence_deadline_utc"):
            self.evidence_deadline = parse_utc(sess["evidence_deadline_utc"])
        for p in ("WAITING", "OPEN", "CLOSED", "FINISHED"):
            M.PHASE.labels(phase=p).set(1 if p == phase else 0)
        self.phase = phase
        try:
            if phase == "WAITING":
                self._on_waiting(sess)
            elif phase == "OPEN":
                self._on_open(sess)
            elif phase == "CLOSED":
                self.status["state"] = "CLOSED"
                self._recover_unconfirmed(sess)
            elif phase == "FINISHED":
                self._on_finished(sess)
                return max(poll, 30.0)
        except Exception as exc:  # noqa: BLE001 - the loop must survive anything
            self.emit("ERROR", "TICK_EXCEPTION", {"error": repr(exc), "trace": traceback.format_exc()[-3000:]},
                      event_id=sess.get("event_id"))
        return poll

    # ------------------------------------------------------------------ phases
    def _on_waiting(self, sess: dict) -> None:
        self.status["state"] = "WAITING"
        key = f"warmup_done:{self.session_id}"
        if self.store.get(key):
            return
        body = self.client.get_bars(self.s.bars_limit)
        self._archive(body, "warmup")
        rep = validate_snapshot(body.get("bars"), None)
        if rep.invalid:
            M.VALIDATION_FAILURES.inc(len(rep.invalid))
        merged = self.bars.merge(rep.valid)
        self.emit("VALIDATE", "WARMUP_LOADED" if not rep.invalid else "WARMUP_INVALID_ROWS",
                  {**rep.summary(), "store": merged}, event_id=None)
        sv = self.registry.serving()
        last = self.bars.series()[-1]["date"] if len(self.bars) else None
        new_rows = [d for d in self.bars.bars if sv.trained_through and d > sv.trained_through]
        if sv.kind == "base_rate" or len(new_rows) >= 5:
            self.request_retrain({"type": "warmup_new_data", "new_rows_since_cutoff": len(new_rows),
                                  "serving_trained_through": sv.trained_through, "visible_through": last},
                                 event_id=None, through=last)
        self.store.set(key, True)

    def _on_open(self, sess: dict) -> None:
        eid = sess.get("event_id")
        existing = self.store.prediction(self.session_id, eid)
        if existing and existing["status"] in ("ACCEPTED", "REJECTED_409", "FATAL"):
            self.status["state"] = "AWAITING_NEXT_EVENT"
            return
        if existing:  # pending from a crash/restart or a transient failure: resend the SAME payload
            self._submit(existing["payload"], parse_utc(sess.get("deadline_utc")))
            return
        self.process_event(sess)

    def _on_finished(self, sess: dict) -> None:
        if self.status["state"] == "FINISHED":
            return
        self.status["state"] = "FINISHING"
        try:
            body = self.client.get_bars(self.s.bars_limit)
            self._archive(body, "final")
            rep = validate_snapshot(body.get("bars"), body.get("as_of"))
            self.bars.merge(rep.valid)
            n = self._settle_labels()
            perf = performance_drift(self.store.matured(self.session_id))
            self.emit("DRIFT_CHECK", "FINAL_SETTLEMENT", {"newly_matured": n, "performance": perf,
                                                         "final_as_of": sess.get("as_of")}, event_id=None)
        except (TransientError, FatalError) as exc:
            self.emit("ERROR", "FINAL_FETCH_FAILED", {"error": str(exc)}, central=False)
            return
        self.log.append("session_summary.jsonl", self.session_summary())
        self.status["state"] = "FINISHED"

    # ------------------------------------------------------------------ event processing
    def process_event(self, sess: dict) -> dict | None:
        self.processing.set()  # evidence uploads pause: predictions have the hard deadline
        try:
            return self._process_event(sess)
        finally:
            self.processing.clear()

    def _process_event(self, sess: dict) -> dict | None:
        t0 = time.perf_counter()
        eid, as_of, target = sess.get("event_id"), sess.get("as_of"), sess.get("next_session")
        deadline = parse_utc(sess.get("deadline_utc"))
        if sess.get("session_id"):
            self.session_id = sess["session_id"]
        self.status.update(state="PROCESSING", last_event_id=eid)
        self.store.set("last_event_id", eid)

        # FETCH + identity verification
        body = self.client.get_bars(self.s.bars_limit)
        ident = {k: (body.get(k), sess.get(k)) for k in ("session_id", "event_id", "as_of")}
        if any(a != b for a, b in ident.values()):
            self.emit("FETCH", "EVENT_MISMATCH_REPOLL", {"pairs": ident}, event_id=eid)
            return None  # discard and re-poll
        snap_path = self._archive(body, eid)
        bars = body.get("bars")
        dsha = data_sha256(bars if isinstance(bars, list) else [])
        self.emit("FETCH", "OK", {"n_bars": len(bars) if isinstance(bars, list) else None, "as_of": as_of,
                                  "snapshot": str(snap_path), "data_sha256": dsha}, event_id=eid)

        # VALIDATE
        rep = validate_snapshot(bars, as_of)
        merged = self.bars.merge(rep.valid)
        M.INVALID_ROWS.set(len(rep.invalid))
        for reason, n in rep.reason_counts().items():
            M.DQ_ISSUES.labels(reason=reason).inc(n)
        as_of_ok = any(b["date"] == as_of for b in rep.valid)
        if rep.invalid or not as_of_ok:
            M.VALIDATION_FAILURES.inc(max(1, len(rep.invalid)))
            self.emit("VALIDATE", "FAILED", {**rep.summary(), "as_of_bar_valid": as_of_ok, "store": merged,
                                             "policy": "invalid rows excluded; never fabricated; "
                                                       "abstain if the as_of bar is not valid"}, event_id=eid)
        else:
            self.emit("VALIDATE", "PASSED", {**rep.summary(), "store": merged}, event_id=eid)

        newly = self._settle_labels()
        frame = bars_to_frame(self.bars.series(through=as_of))
        sv = self._refresh_model_status()

        # DRIFT_CHECK (inputs vs the serving model's training reference + matured performance)
        ref = sv.reference or (reference_stats(frame.iloc[:-policy.DRIFT_RECENT_WINDOW])
                               if len(frame) > 300 else {})
        idrift = input_drift(frame, ref) if as_of_ok else {"detected": False, "sufficient": False,
                                                            "reason": "as_of bar invalid"}
        pdrift = performance_drift(self.store.matured(self.session_id))
        drift = bool(idrift.get("detected") or pdrift.get("detected"))
        self._update_drift_metrics(idrift, pdrift, drift)
        prev = bool(self.store.get("drift_detected", False))
        since = int(self.store.get("events_since_retrain_request", 10**6)) + 1
        actionable = drift and (not prev or since >= policy.RETRAIN_COOLDOWN_EVENTS)
        primary = {k: idrift.get(k) for k in ("ks_stat", "vol_ratio", "volume_z", "return_mean_z", "fast_vol_ratio",
                                              "fast_volume_z")}
        self.emit("DRIFT_CHECK", "DETECTED" if drift else "NOT_DETECTED",
                  {"input": idrift, "performance": pdrift, "statistic": primary, "threshold": idrift.get("thresholds"),
                   "window": policy.DRIFT_RECENT_WINDOW, "actionable": actionable, "previous_state": prev,
                   "events_since_last_retrain_request": since, "cooldown_events": policy.RETRAIN_COOLDOWN_EVENTS,
                   "newly_matured_labels": newly}, event_id=eid)
        self.store.set("drift_detected", drift)
        self.status["drift_detected"] = drift
        unsafe_for_training = rep.invalid_fraction > policy.MAX_INVALID_FRACTION_FOR_TRAINING
        pending = self.store.get("retrain_pending")
        if actionable or (pending and self.training_idle()):
            trigger = {"type": "drift" if actionable else "resume_blocked", "event_id": eid,
                       "input_triggers": idrift.get("triggers"), "performance_detected": pdrift.get("detected"),
                       "previous_trigger": pending}
            if unsafe_for_training:
                self.emit("RETRAIN_REQUESTED", "BLOCKED_UNSAFE_DATA",
                          {"trigger": trigger, "invalid_fraction": rep.invalid_fraction,
                           "max": policy.MAX_INVALID_FRACTION_FOR_TRAINING}, event_id=eid)
                M.RETRAIN_BLOCKED.inc()
                self.store.set("retrain_pending", trigger)
            else:
                self.request_retrain(trigger, event_id=eid, through=as_of)
            self.store.set("events_since_retrain_request", 0)
        else:
            self.store.set("events_since_retrain_request", since)

        # PREDICT or ABSTAIN
        payload, baseline_p = self._decide(sess, frame, sv, as_of_ok, dsha, drift, rep)
        self.log.append("decisions.jsonl", {"timestamp_utc": utcnow(), "event_id": eid, "payload": payload,
                                            "baseline_p": baseline_p, "snapshot": str(snap_path)})
        # SUBMIT (persist exact envelope first)
        rec = self.store.save_pending(payload, baseline_p)
        self.status["latest_payload"] = rec["payload"]
        self._submit(rec["payload"], deadline)
        M.LATENCY.observe(time.perf_counter() - t0)
        return rec["payload"]

    def _decide(self, sess, frame, sv: Serving, as_of_ok, dsha, drift, rep) -> tuple[dict, float | None]:
        eid, as_of = sess.get("event_id"), sess.get("as_of")
        base = {"schema_version": SCHEMA, "roll_no": self.s.roll_no, "session_id": self.session_id, "event_id": eid,
                "symbol": SYMBOL, "as_of": as_of, "target_date": sess.get("next_session"),
                "model_version": sv.version, "model_sha256": sv.sha256,
                "trained_through": sv.trained_through if sv.kind != "base_rate" else as_of,
                "data_sha256": dsha, "drift_detected": bool(drift)}

        def abstain(code: str, why: dict) -> tuple[dict, None]:
            M.ABSTAINS.labels(reason_code=code).inc()
            self.emit("ABSTAIN", code, why, event_id=eid, model_version=sv.version)
            return {**base, "status": "ABSTAINED", "direction": None, "probability_up": None, "reason_code": code}, None

        if not as_of_ok:
            return abstain("INVALID_DATA", {"reason": "latest (as_of) bar missing or invalid",
                                            "invalid_rows": rep.invalid[:10]})
        if len(frame) < policy.MIN_HISTORY_FOR_PREDICTION:
            return abstain("INSUFFICIENT_DATA", {"valid_rows": len(frame), "min": policy.MIN_HISTORY_FOR_PREDICTION})
        labels = build_labels(frame)
        baseline_p = float(base_rate_series(labels).iloc[-1])
        p, used = None, sv
        try:
            if sv.trained_through and sv.kind != "base_rate" and sv.trained_through > as_of:
                raise ValueError(f"model trained_through {sv.trained_through} > as_of {as_of}")
            p = sv.artifact.predict_last(frame)
        except Exception as exc:  # noqa: BLE001
            self.emit("ERROR", "PRIMARY_MODEL_FAILED", {"error": repr(exc)}, event_id=eid)
        if not _finite(p):
            from .registry import FALLBACK_VERSION
            path, sha = self.registry.ensure_fallback()
            import joblib
            fb = joblib.load(path)
            p = fb.predict_last(frame)
            used = Serving(FALLBACK_VERSION, sha, "base_rate", None, fb, str(path))
            base.update(model_version=FALLBACK_VERSION, model_sha256=sha, trained_through=as_of)
        if not _finite(p) or not 0 <= p <= 1:
            return abstain("MODEL_UNAVAILABLE", {"probability": str(p)})
        p = round(float(p), 6)
        self.emit("PREDICT", "OK", {"probability_up": p, "baseline_probability": baseline_p, "model_kind": used.kind,
                                    "rows_used": len(frame), "trained_through": base["trained_through"]},
                  event_id=eid, model_version=base["model_version"])
        M.LAST_PROB.set(p)
        return {**base, "status": "PREDICTED", "direction": "UP" if p > 0.5 else "DOWN", "probability_up": p,
                "reason_code": "OK"}, baseline_p

    # ------------------------------------------------------------------ submission
    def _submit(self, payload: dict, deadline: float | None) -> str:
        eid, sid = payload["event_id"], payload["session_id"]
        rec = self.store.prediction(sid, eid)
        attempt = rec["attempts"] if rec else 0
        backoff = 0.5
        while True:
            attempt += 1
            res = self.client.post("/v1/predictions", payload)
            self.log.append("predictions.jsonl", {"timestamp_utc": utcnow(), "roll_no": self.s.roll_no,
                                                  "session_id": sid, "event_id": eid, "attempt_no": attempt,
                                                  "payload": payload, "http_status": res.http_status,
                                                  "receipt": res.receipt, "error": res.error})
            if res.http_status in (200, 201) and res.receipt and res.receipt.get("receipt_id"):
                first = (rec or {}).get("status") != "ACCEPTED"
                self.store.mark_prediction(sid, eid, "ACCEPTED", res.receipt, attempt)
                if first:
                    M.PREDICTIONS.labels(status=payload["status"]).inc()
                if deadline:
                    M.DEADLINE_MARGIN.set(deadline - time.time())
                self.status.update(last_receipt_id=res.receipt["receipt_id"], state="SUBMITTED")
                self.store.set("last_receipt_id", res.receipt["receipt_id"])
                self.emit("SUBMIT", "ACCEPTED", {"http_status": res.http_status, "receipt": res.receipt,
                                                 "attempts": attempt}, event_id=eid,
                          model_version=payload.get("model_version"))
                return "ACCEPTED"
            M.SUBMISSION_FAILURES.inc()
            if not is_transient(res):
                status = "REJECTED_409" if res.http_status == 409 else "FATAL"
                self.store.mark_prediction(sid, eid, status, None, attempt)
                self.emit("SUBMIT", f"HTTP_{res.http_status}", {"error": res.error, "attempts": attempt,
                                                                "policy": "no blind retry for 401/403/409/422"},
                          event_id=eid)
                self.status["state"] = "SUBMIT_FAILED"
                return status
            wait = retry_after_seconds(res) or backoff
            if (deadline is not None and time.time() + wait >= deadline - 0.5) or (deadline is None and attempt >= 10):
                self.store.mark_prediction(sid, eid, "UNCONFIRMED", None, attempt)
                self.emit("SUBMIT", "DEADLINE_REACHED_UNCONFIRMED", {"error": res.error, "attempts": attempt},
                          event_id=eid)
                return "UNCONFIRMED"
            self.store.mark_prediction(sid, eid, "PENDING", None, attempt)
            sleep_until(deadline, wait)
            backoff = min(backoff * 2, 8.0)

    def _recover_unconfirmed(self, sess: dict) -> None:
        """CLOSED: an identical retry of an already accepted payload can recover its receipt (one try each)."""
        for rec in self.store.predictions(self.session_id):
            if rec["status"] in ("UNCONFIRMED", "PENDING") and not rec.get("recovery_tried"):
                p = rec["payload"]
                res = self.client.post("/v1/predictions", p)
                self.log.append("predictions.jsonl", {"timestamp_utc": utcnow(), "roll_no": self.s.roll_no,
                                                      "session_id": p["session_id"], "event_id": p["event_id"],
                                                      "attempt_no": -1, "payload": p, "http_status": res.http_status,
                                                      "receipt": res.receipt, "error": res.error})
                if res.http_status == 200 and res.receipt:
                    self.store.mark_prediction(p["session_id"], p["event_id"], "ACCEPTED", res.receipt)
                    M.PREDICTIONS.labels(status=p["status"]).inc()
                else:
                    self.store.mark_prediction(p["session_id"], p["event_id"], "NOT_ACCEPTED")

    # ------------------------------------------------------------------ labels / metrics
    def _settle_labels(self) -> int:
        n = 0
        for rec in self.store.predictions(self.session_id):
            p = rec["payload"]
            if p["status"] != "PREDICTED" or rec["status"] != "ACCEPTED":
                continue
            a, t = self.bars.get(p["as_of"]), self.bars.get(p.get("target_date") or "")
            if a and t:
                y = int(t["close"] > a["close"])
                if self.store.add_matured(p["session_id"], p["event_id"], p["as_of"], p["target_date"],
                                          p["probability_up"], rec.get("baseline_p") or 0.5, y):
                    n += 1
        m = self.store.matured(self.session_id)
        M.MATURED.set(len(m))
        if m:
            y = np.array([r["y"] for r in m]); pm = np.array([r["p"] for r in m]); pb = np.array([r["baseline_p"] for r in m])
            M.ROLLING_BRIER.labels(series="model").set(float(np.mean((pm - y) ** 2)))
            M.ROLLING_BRIER.labels(series="baseline").set(float(np.mean((pb - y) ** 2)))
        return n

    def _update_drift_metrics(self, idrift: dict, pdrift: dict, drift: bool) -> None:
        M.DRIFT.set(1 if drift else 0)
        for k in ("ks_stat", "vol_ratio", "volume_z", "return_mean_z", "fast_vol_ratio", "fast_volume_z"):
            if _finite(idrift.get(k)):
                M.DRIFT_STAT.labels(name=k).set(idrift[k])
        M.DRIFT_THRESHOLD.labels(name="ks_stat").set(policy.KS_STAT_THRESHOLD)
        M.DRIFT_THRESHOLD.labels(name="vol_ratio_high").set(policy.VOL_RATIO_HIGH)
        M.DRIFT_THRESHOLD.labels(name="volume_z").set(policy.VOLUME_Z_THRESHOLD)
        M.DRIFT_THRESHOLD.labels(name="return_mean_z").set(policy.RETURN_MEAN_Z_THRESHOLD)
        if _finite(pdrift.get("model_brier")):
            M.DRIFT_STAT.labels(name="perf_brier_gap").set(pdrift["model_brier"] - pdrift["baseline_brier"])

    # ------------------------------------------------------------------ evidence delivery
    def flush_evidence(self, max_items: int = 50) -> int:
        sent = 0
        for rid, payload, _attempts in self.store.pending_evidence(max_items):
            if self.processing.is_set():
                break  # a live event started: yield to the prediction deadline
            res = self.client.post("/v1/agent-events", payload)
            entry = {"timestamp_utc": utcnow(), "payload": payload, "http_status": res.http_status,
                     "receipt": res.receipt, "error": res.error}
            self.log.append("agent_receipts.jsonl", entry)
            if res.http_status in (200, 201):
                self.store.mark_evidence(rid, "ACCEPTED", res.receipt, None)
                M.EVIDENCE.labels(outcome="accepted").inc()
                sent += 1
            elif is_transient(res):
                self.store.mark_evidence(rid, "PENDING", None, res.error)
                M.EVIDENCE.labels(outcome="retry").inc()
                break  # back off; keep order
            else:
                self.store.mark_evidence(rid, "FAILED_FINAL", None, res.error)
                M.EVIDENCE.labels(outcome="rejected").inc()
        M.EVIDENCE_PENDING.set(self.store.evidence_counts().get("PENDING", 0))
        return sent

    def _evidence_loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                if self.evidence_deadline and time.time() > self.evidence_deadline:
                    stop.wait(10)
                    continue
                if self.s.replay and self.client is not None and not self.processing.is_set():
                    self.flush_evidence()
            except Exception as exc:  # noqa: BLE001
                print(f"[evidence] {exc!r}", flush=True)
            stop.wait(2.0)

    # ------------------------------------------------------------------ helpers
    def _archive(self, body: dict, tag: str) -> Path:
        d = self.snap_dir / (self.session_id or "nosession")
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{tag}.json"
        if path.exists():  # keep the ORIGINAL received snapshot; later fetches get a suffix
            path = d / f"{tag}.{int(time.time() * 1000)}.json"
        path.write_text(json.dumps(body, ensure_ascii=False), "utf-8")
        return path

    def session_summary(self) -> dict:
        preds = self.store.predictions(self.session_id)
        m = self.store.matured(self.session_id)
        out = {"timestamp_utc": utcnow(), "session_id": self.session_id, "events": len(preds),
               "accepted": sum(r["status"] == "ACCEPTED" for r in preds),
               "predicted": sum(r["payload"]["status"] == "PREDICTED" for r in preds),
               "abstained": sum(r["payload"]["status"] == "ABSTAINED" for r in preds),
               "matured": len(m)}
        if m:
            y = np.array([r["y"] for r in m]); p = np.array([r["p"] for r in m]); b = np.array([r["baseline_p"] for r in m])
            out.update(accuracy=float(np.mean((p > 0.5) == (y == 1))), brier=float(np.mean((p - y) ** 2)),
                       baseline_brier=float(np.mean((b - y) ** 2)),
                       coverage=out["predicted"] / max(1, out["events"]))
            if 0 < y.sum() < len(y):
                out["balanced_accuracy"] = float(0.5 * (np.mean(p[y == 1] > 0.5) + np.mean(p[y == 0] <= 0.5)))
        return out
