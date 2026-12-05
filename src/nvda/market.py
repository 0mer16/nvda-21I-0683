"""Authenticated client for the instructor market API (contract v1/v2)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone

import httpx


class TransientError(Exception):
    """Network / 429 / 5xx: retry within the deadline."""

    def __init__(self, msg: str, retry_after: float | None = None, status: int | None = None):
        super().__init__(msg)
        self.retry_after = retry_after
        self.status = status


class FatalError(Exception):
    """401/403/409/422/413: do not blindly retry."""

    def __init__(self, msg: str, status: int, body: dict | None = None):
        super().__init__(msg)
        self.status = status
        self.body = body or {}


@dataclass
class PostResult:
    http_status: int | None
    receipt: dict | None
    error: str | None


def parse_utc(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()
    except ValueError:
        return None


class MarketClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10.0, transport: httpx.BaseTransport | None = None):
        self.base = base_url.rstrip("/")
        self.http = httpx.Client(base_url=self.base, timeout=timeout, transport=transport,
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})

    def _check(self, r: httpx.Response) -> dict:
        if r.status_code in (429,) or r.status_code >= 500:
            ra = r.headers.get("Retry-After")
            raise TransientError(f"HTTP {r.status_code}", float(ra) if ra and ra.replace(".", "").isdigit() else None,
                                 r.status_code)
        try:
            body = r.json()
        except ValueError:
            body = {"raw": r.text[:500]}
        if r.status_code >= 400:
            raise FatalError(f"HTTP {r.status_code}: {body.get('error_code')} {body.get('message')}", r.status_code, body)
        return body

    def get_session(self) -> dict:
        try:
            return self._check(self.http.get("/v1/session"))
        except httpx.HTTPError as exc:
            raise TransientError(f"transport: {type(exc).__name__}: {exc}") from exc

    def get_bars(self, limit: int) -> dict:
        try:
            return self._check(self.http.get("/v1/bars", params={"limit": limit}))
        except httpx.HTTPError as exc:
            raise TransientError(f"transport: {type(exc).__name__}: {exc}") from exc

    def post(self, path: str, payload: dict) -> PostResult:
        """Single attempt. Caller handles retry policy and logging of every attempt."""
        try:
            r = self.http.post(path, json=payload, headers={"Content-Type": "application/json"})
        except httpx.HTTPError as exc:
            return PostResult(None, None, f"transport: {type(exc).__name__}: {exc}")
        try:
            body = r.json()
        except ValueError:
            body = {"raw": r.text[:500]}
        if r.status_code in (200, 201):
            return PostResult(r.status_code, body, None)
        ra = r.headers.get("Retry-After")
        err = f"{body.get('error_code', '')} {body.get('message', '')}".strip() or f"HTTP {r.status_code}"
        if ra:
            err += f" (Retry-After={ra})"
        return PostResult(r.status_code, None, err)


def retry_after_seconds(res: PostResult) -> float | None:
    if res.error and "Retry-After=" in res.error:
        try:
            return float(res.error.split("Retry-After=")[1].rstrip(")"))
        except ValueError:
            return None
    return None


def is_transient(res: PostResult) -> bool:
    return res.http_status is None or res.http_status == 429 or res.http_status >= 500


def sleep_until(deadline_ts: float | None, seconds: float) -> None:
    if deadline_ts is not None:
        seconds = min(seconds, max(0.0, deadline_ts - time.time()))
    if seconds > 0:
        time.sleep(seconds)
