"""Runtime (operational) configuration from environment variables. No decision criteria here."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    mlflow_tracking_uri: str
    http_timeout: float

    @property
    def replay(self) -> bool:
        return self.data_mode == "replay"


def load_settings(env: dict | None = None) -> Settings:
    e = dict(os.environ if env is None else env)
    mode = (e.get("DATA_MODE") or "offline").strip().lower()
    if mode not in ("offline", "replay"):
        raise ConfigError(f"DATA_MODE must be offline or replay, got {mode!r}")
    roll = (e.get("ROLL_NO") or "").strip()  # string: preserves leading zeros
    if not roll:
        raise ConfigError("ROLL_NO is required")
    try:
        poll = float(e.get("POLL_SECONDS") or 5)
        limit = int(e.get("BARS_LIMIT") or 750)
    except ValueError as exc:
        raise ConfigError(f"invalid numeric setting: {exc}") from exc
    if poll <= 0:
        raise ConfigError("POLL_SECONDS must be positive")
    if not 1 <= limit <= 1500:
        raise ConfigError("BARS_LIMIT must be in 1..1500")
    s = Settings(
        roll_no=roll,
        data_mode=mode,
        dataset_path=Path(e.get("DATASET_PATH") or "/data/nvda.csv"),
        market_api_url=(e.get("MARKET_API_URL") or "").strip().rstrip("/"),
        market_api_token=(e.get("MARKET_API_TOKEN") or "").strip(),
        session_id=(e.get("SESSION_ID") or "").strip(),
        poll_seconds=poll,
        bars_limit=limit,
        evidence_path=Path(e.get("EVIDENCE_PATH") or "/evidence"),
        mlflow_tracking_uri=(e.get("MLFLOW_TRACKING_URI") or "").strip(),
        http_timeout=float(e.get("HTTP_TIMEOUT_SECONDS") or 10),
    )
    if s.replay:
        missing = [k for k, v in (("MARKET_API_URL", s.market_api_url),
                                  ("MARKET_API_TOKEN", s.market_api_token),
                                  ("SESSION_ID", s.session_id)) if not v]
        if missing:
            raise ConfigError(f"DATA_MODE=replay requires {', '.join(missing)}")
        if s.market_api_url.endswith("/v1"):
            raise ConfigError("MARKET_API_URL must be the base URL without /v1")
    return s
