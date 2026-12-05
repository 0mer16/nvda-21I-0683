"""Durable state (SQLite) and JSON Lines evidence logs."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MAX_EVIDENCE_BYTES = 60_000  # central limit is 64 KiB per request; keep headroom


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")[:-4] + "Z"


class StateStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        # WAL + NORMAL: durable across process crashes/restarts; avoids an fsync per commit, which stretched
        # one rehearsal event to 10 s under disk contention (see DECISIONS.md, debugging log).
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS predictions(
              session_id TEXT, event_id TEXT, payload TEXT NOT NULL, status TEXT NOT NULL,
              receipt TEXT, attempts INTEGER DEFAULT 0, created_at TEXT, baseline_p REAL,
              PRIMARY KEY(session_id, event_id));
            CREATE TABLE IF NOT EXISTS outbox(
              id INTEGER PRIMARY KEY AUTOINCREMENT, evidence_id TEXT UNIQUE, payload TEXT,
              status TEXT NOT NULL, receipt TEXT, attempts INTEGER DEFAULT 0, last_error TEXT);
            CREATE TABLE IF NOT EXISTS matured(
              session_id TEXT, event_id TEXT, as_of TEXT, target_date TEXT, p REAL, baseline_p REAL, y INTEGER,
              PRIMARY KEY(session_id, event_id));
            CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
            """
        )

    # ---- key/value
    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            r = self.conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else default

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self.conn.execute("INSERT INTO kv(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                              (key, json.dumps(value)))

    # ---- predictions (idempotency)
    def prediction(self, session_id: str, event_id: str) -> dict | None:
        with self._lock:
            r = self.conn.execute("SELECT payload,status,receipt,attempts,baseline_p FROM predictions "
                                  "WHERE session_id=? AND event_id=?", (session_id, event_id)).fetchone()
        if not r:
            return None
        return {"payload": json.loads(r[0]), "status": r[1], "receipt": json.loads(r[2]) if r[2] else None,
                "attempts": r[3], "baseline_p": r[4]}

    def save_pending(self, payload: dict, baseline_p: float | None) -> dict:
        """Persist the exact envelope BEFORE sending. Never overwrites an existing decision."""
        with self._lock:
            self.conn.execute("INSERT OR IGNORE INTO predictions(session_id,event_id,payload,status,created_at,baseline_p) "
                              "VALUES(?,?,?,?,?,?)", (payload["session_id"], payload["event_id"],
                                                      json.dumps(payload, sort_keys=True), "PENDING", utcnow(), baseline_p))
        return self.prediction(payload["session_id"], payload["event_id"])

    def mark_prediction(self, session_id: str, event_id: str, status: str, receipt: dict | None = None,
                        attempts: int | None = None) -> None:
        with self._lock:
            self.conn.execute("UPDATE predictions SET status=?, receipt=COALESCE(?,receipt), attempts=COALESCE(?,attempts) "
                              "WHERE session_id=? AND event_id=?",
                              (status, json.dumps(receipt) if receipt else None, attempts, session_id, event_id))

    def predictions(self, session_id: str | None = None) -> list[dict]:
        q = "SELECT payload,status,receipt,baseline_p FROM predictions"
        args: tuple = ()
        if session_id:
            q += " WHERE session_id=?"; args = (session_id,)
        with self._lock:
            rows = self.conn.execute(q + " ORDER BY created_at", args).fetchall()
        return [{"payload": json.loads(a), "status": b, "receipt": json.loads(c) if c else None, "baseline_p": d}
                for a, b, c, d in rows]

    # ---- matured labels
    def add_matured(self, session_id, event_id, as_of, target_date, p, baseline_p, y) -> bool:
        with self._lock:
            cur = self.conn.execute("INSERT OR IGNORE INTO matured VALUES(?,?,?,?,?,?,?)",
                                    (session_id, event_id, as_of, target_date, p, baseline_p, y))
        return cur.rowcount > 0

    def matured(self, session_id: str | None = None) -> list[dict]:
        q = "SELECT event_id,as_of,target_date,p,baseline_p,y FROM matured"
        args: tuple = ()
        if session_id:
            q += " WHERE session_id=?"; args = (session_id,)
        with self._lock:
            rows = self.conn.execute(q + " ORDER BY as_of", args).fetchall()
        return [dict(zip(("event_id", "as_of", "target_date", "p", "baseline_p", "y"), r)) for r in rows]

    # ---- evidence outbox
    def enqueue_evidence(self, make_payload) -> dict:
        """make_payload(rowid) -> payload; the row id gives a unique, stable evidence_id."""
        with self._lock:
            cur = self.conn.execute("INSERT INTO outbox(status) VALUES('PENDING')")
            rid = cur.lastrowid
            payload = make_payload(rid)
            self.conn.execute("UPDATE outbox SET evidence_id=?, payload=? WHERE id=?",
                              (payload["evidence_id"], json.dumps(payload, sort_keys=True), rid))
        return payload

    def pending_evidence(self, limit: int = 50) -> list[tuple[int, dict, int]]:
        with self._lock:
            rows = self.conn.execute("SELECT id,payload,attempts FROM outbox WHERE status='PENDING' ORDER BY id LIMIT ?",
                                     (limit,)).fetchall()
        return [(r[0], json.loads(r[1]), r[2]) for r in rows if r[1]]

    def mark_evidence(self, rid: int, status: str, receipt: dict | None, error: str | None) -> None:
        with self._lock:
            self.conn.execute("UPDATE outbox SET status=?, receipt=?, last_error=?, attempts=attempts+1 WHERE id=?",
                              (status, json.dumps(receipt) if receipt else None, error, rid))

    def evidence_counts(self) -> dict:
        with self._lock:
            rows = self.conn.execute("SELECT status, COUNT(*) FROM outbox GROUP BY status").fetchall()
        return {s: n for s, n in rows}


class JsonlLog:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def append(self, name: str, obj: dict) -> None:
        line = json.dumps(obj, ensure_ascii=False, sort_keys=False, default=str)
        with self._lock, open(self.root / name, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def tail(self, name: str, n: int = 20) -> list[dict]:
        p = self.root / name
        if not p.exists():
            return []
        lines = p.read_text("utf-8").splitlines()[-n:]
        return [json.loads(x) for x in lines if x.strip()]


def clamp_details(details: dict) -> dict:
    """Keep evidence details JSON-serialisable and under the central size limit."""
    s = json.dumps(_sanitize(details), default=str, allow_nan=False)
    if len(s.encode()) <= MAX_EVIDENCE_BYTES:
        return json.loads(s)
    return {"truncated": True, "keys": sorted(details)[:50], "preview": s[:2000]}


def _sanitize(x):
    """Replace NaN/inf (not valid JSON) with None, recursively."""
    if isinstance(x, float):
        return x if x == x and x not in (float("inf"), float("-inf")) else None
    if isinstance(x, dict):
        return {str(k): _sanitize(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_sanitize(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            return _sanitize(x.item())
        except (ValueError, TypeError):
            return str(x)
    return x
