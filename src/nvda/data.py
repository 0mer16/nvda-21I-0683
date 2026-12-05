"""Data ingestion, validation, canonical hashing and the valid-bar store."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FIELDS = ("date", "open", "high", "low", "close", "volume")
PRICE_FIELDS = ("open", "high", "low", "close")
MAX_CALENDAR_GAP_DAYS = 5  # longer gap between consecutive valid sessions => possible missing data (warning)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------- hashing
def canonical_json(bars: list[dict]) -> str:
    """Reference canonical form from the contract (stable sort by date, sorted keys, compact)."""
    ordered = sorted(bars, key=lambda b: str(b.get("date")) if isinstance(b, dict) else "")
    return json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def data_sha256(bars: list[dict]) -> str | None:
    """SHA-256 of the canonical received snapshot; None if it cannot be serialised (NaN/inf)."""
    try:
        return hashlib.sha256(canonical_json(bars).encode("utf-8")).hexdigest()
    except (ValueError, TypeError):
        return None


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------- validation
def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_bar(bar: Any, as_of: str | None = None) -> list[str]:
    """Return a list of reasons the bar is invalid (empty list = valid)."""
    if not isinstance(bar, dict):
        return ["not_an_object"]
    reasons: list[str] = []
    for f in FIELDS:
        if f not in bar or bar[f] is None:
            reasons.append(f"missing_{f}")
    d = bar.get("date")
    if d is not None:
        if not isinstance(d, str) or not _DATE_RE.match(d):
            reasons.append("bad_date_format")
        else:
            try:
                _date.fromisoformat(d)
            except ValueError:
                reasons.append("invalid_date")
            if as_of and d > as_of:
                reasons.append("date_after_as_of")
    for f in PRICE_FIELDS:
        v = bar.get(f)
        if v is None:
            continue
        if not _is_number(v):
            reasons.append(f"non_finite_{f}")
        elif v <= 0:
            reasons.append(f"non_positive_{f}")
    vol = bar.get("volume")
    if vol is not None:
        if not _is_number(vol):
            reasons.append("non_finite_volume")
        else:
            if float(vol) < 0:
                reasons.append("negative_volume")
            if not float(vol).is_integer():
                reasons.append("fractional_volume")
    if not any(r.startswith(("missing_", "non_finite_", "non_positive_")) for r in reasons):
        o, h, l, c = (float(bar[f]) for f in PRICE_FIELDS)
        if h < l:
            reasons.append("high_below_low")
        if l > min(o, c):
            reasons.append("low_above_open_or_close")
        if h < max(o, c):
            reasons.append("high_below_open_or_close")
    return reasons


def normalise_bar(bar: dict) -> dict:
    return {
        "date": bar["date"],
        "open": float(bar["open"]),
        "high": float(bar["high"]),
        "low": float(bar["low"]),
        "close": float(bar["close"]),
        "volume": int(float(bar["volume"])),
    }


@dataclass
class ValidationReport:
    valid: list[dict] = field(default_factory=list)          # normalised, unique, ascending
    invalid: list[dict] = field(default_factory=list)        # {"index","date","reasons"}
    duplicate_dates: list[str] = field(default_factory=list)  # identical duplicates collapsed
    conflicting_dates: list[str] = field(default_factory=list)
    out_of_order: bool = False
    n_received: int = 0
    calendar_gaps: list[dict] = field(default_factory=list)  # warning only: possible missing sessions

    def reason_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for i in self.invalid:
            for r in i["reasons"]:
                out[r] = out.get(r, 0) + 1
        if self.duplicate_dates:
            out["identical_duplicate_date"] = len(self.duplicate_dates)
        if self.out_of_order:
            out["out_of_order"] = 1
        if self.calendar_gaps:
            out["calendar_gap"] = len(self.calendar_gaps)
        return out

    @property
    def invalid_dates(self) -> set[str]:
        return {i["date"] for i in self.invalid if isinstance(i.get("date"), str)}

    @property
    def invalid_fraction(self) -> float:
        return len(self.invalid) / self.n_received if self.n_received else 1.0

    def summary(self) -> dict:
        return {
            "n_received": self.n_received,
            "n_valid": len(self.valid),
            "n_invalid": len(self.invalid),
            "invalid_rows": self.invalid[:20],
            "duplicate_dates": self.duplicate_dates[:20],
            "conflicting_dates": self.conflicting_dates[:20],
            "out_of_order": self.out_of_order,
            "calendar_gaps": self.calendar_gaps[:20],
            "reason_counts": self.reason_counts(),
        }


def validate_snapshot(bars: Any, as_of: str | None = None) -> ValidationReport:
    rep = ValidationReport()
    if not isinstance(bars, list):
        rep.invalid.append({"index": None, "date": None, "reasons": ["bars_not_a_list"]})
        return rep
    rep.n_received = len(bars)
    by_date: dict[str, list[tuple[int, dict]]] = {}
    last_date = None
    for i, b in enumerate(bars):
        d = b.get("date") if isinstance(b, dict) else None
        if isinstance(d, str):
            if last_date is not None and d < last_date:
                rep.out_of_order = True
            last_date = d
        reasons = validate_bar(b, as_of)
        if reasons:
            rep.invalid.append({"index": i, "date": d if isinstance(d, str) else None, "reasons": reasons})
            continue
        by_date.setdefault(d, []).append((i, normalise_bar(b)))
    for d, items in by_date.items():
        first = items[0][1]
        if len(items) > 1:
            if all(x[1] == first for x in items):
                rep.duplicate_dates.append(d)
            else:
                rep.conflicting_dates.append(d)
                for i, _ in items:
                    rep.invalid.append({"index": i, "date": d, "reasons": ["conflicting_duplicate_date"]})
                continue
        rep.valid.append(first)
    # A date that is invalid anywhere in the snapshot is not trusted from this snapshot.
    bad = rep.invalid_dates
    rep.valid = sorted((b for b in rep.valid if b["date"] not in bad), key=lambda b: b["date"])
    # Missing sessions: weekends/holidays give gaps of at most 4 calendar days (2013-2018 max = 4).
    for a, b in zip(rep.valid, rep.valid[1:]):
        gap = (_date.fromisoformat(b["date"]) - _date.fromisoformat(a["date"])).days
        if gap > MAX_CALENDAR_GAP_DAYS:
            rep.calendar_gaps.append({"from": a["date"], "to": b["date"], "days": gap})
    return rep


# ---------------------------------------------------------------- CSV loading
def load_csv_bars(path: Path | str, symbol: str = "NVDA") -> tuple[list[dict], ValidationReport]:
    """Load the development CSV. Accepts the NVDA-only 6-column file or the multi-ticker dump (Name col)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "name" in df.columns:
        df = df[df["name"] == symbol].drop(columns=["name"])
    missing = [c for c in FIELDS if c not in df.columns]
    if missing:
        raise ValueError(f"dataset missing columns {missing}")
    df = df[list(FIELDS)]
    records = []
    for row in df.to_dict(orient="records"):
        rec = {}
        for k, v in row.items():
            if isinstance(v, float) and math.isnan(v):
                rec[k] = None
            elif isinstance(v, (np.integer,)):
                rec[k] = int(v)
            elif isinstance(v, (np.floating,)):
                rec[k] = float(v)
            else:
                rec[k] = v
        records.append(rec)
    rep = validate_snapshot(records)
    return rep.valid, rep


def bars_to_frame(bars: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(bars, columns=list(FIELDS))
    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    return df


# ---------------------------------------------------------------- valid bar store
class BarStore:
    """Last known VALID observation per trading date.

    Rules: a valid row in a newer snapshot overwrites the stored value (latest snapshot is authoritative,
    including repairs). An invalid row never overwrites a stored valid value and is never fabricated.
    """

    def __init__(self, path: Path | None = None):
        self.path = path
        self.bars: dict[str, dict] = {}
        if path and path.exists():
            self.bars = {b["date"]: b for b in json.loads(path.read_text("utf-8"))}

    def merge(self, valid_bars: list[dict]) -> dict:
        added = corrected = 0
        for b in valid_bars:
            old = self.bars.get(b["date"])
            if old is None:
                added += 1
            elif old != b:
                corrected += 1
            self.bars[b["date"]] = b
        self.save()
        return {"added": added, "corrected": corrected, "total": len(self.bars)}

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(sorted(self.bars.values(), key=lambda b: b["date"])), "utf-8")
            tmp.replace(self.path)

    def series(self, through: str | None = None) -> list[dict]:
        return [self.bars[d] for d in sorted(self.bars) if through is None or d <= through]

    def get(self, d: str) -> dict | None:
        return self.bars.get(d)

    def __len__(self) -> int:
        return len(self.bars)
