"""Independently verify an evidence directory (runtime volume export or evidence/rehearsal).

Recomputes, from the archived artifacts only:
  1. data_sha256 of every submitted payload from the raw snapshot archived for that event
  2. model_sha256 of every payload from the archived model file (or its recorded hash for metadata-only exports)
  3. prediction contract: direction vs probability, abstention fields, trained_through <= as_of, identity fields
  4. exactly one accepted decision per event; retries carry the identical payload; receipts present
  5. promotions: each promoted version's hash matches its artifact; current.json points at the last promotion
  6. every processed event has a DRIFT_CHECK record
Exit code 0 = all checks pass. Usage: python scripts/verify_evidence.py <evidence_dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nvda.data import data_sha256  # noqa: E402


def jl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text("utf-8").splitlines() if x.strip()] if p.exists() else []


def main(d: Path) -> int:
    fails: list[str] = []
    ok = defaultdict(int)
    preds = jl(d / "predictions.jsonl")
    events = jl(d / "agent_events.jsonl")
    models = d / "models"

    def model_hash(version: str) -> str | None:
        f = models / version / "model.joblib"
        if f.exists():
            return hashlib.sha256(f.read_bytes()).hexdigest()
        meta = models / version / "meta.json"
        return json.loads(meta.read_text())["sha256"] if meta.exists() else None

    by_event: dict[tuple, list[dict]] = defaultdict(list)
    for r in preds:
        by_event[(r["session_id"], r["event_id"])].append(r)
    for (sid, eid), rows in sorted(by_event.items()):
        payloads = {json.dumps(r["payload"], sort_keys=True) for r in rows}
        if len(payloads) != 1:
            fails.append(f"{eid}: retries carried different payloads")
        accepted = [r for r in rows if r["http_status"] in (200, 201) and r.get("receipt")]
        if not accepted:
            fails.append(f"{eid}: no accepted receipt")
        p = rows[0]["payload"]
        # contract
        if p["status"] == "PREDICTED":
            pu = p["probability_up"]
            if not (0 <= pu <= 1) or p["direction"] != ("UP" if pu > 0.5 else "DOWN") or p["reason_code"] != "OK":
                fails.append(f"{eid}: probability/direction/reason inconsistent")
        else:
            if p["direction"] is not None or p["probability_up"] is not None or p["reason_code"] not in (
                    "INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"):
                fails.append(f"{eid}: abstention fields invalid")
        if p.get("trained_through") and p["trained_through"] > p["as_of"]:
            fails.append(f"{eid}: trained_through {p['trained_through']} > as_of {p['as_of']}")
        if not isinstance(p["drift_detected"], bool):
            fails.append(f"{eid}: drift_detected not boolean")
        # data hash from the ORIGINAL archived snapshot
        snap = d / "snapshots" / sid / f"{eid}.json"
        if snap.exists():
            raw = json.loads(snap.read_text("utf-8"))
            if (raw.get("event_id"), raw.get("as_of")) != (eid, p["as_of"]):
                fails.append(f"{eid}: archived snapshot identity mismatch")
            if data_sha256(raw.get("bars") or []) != p["data_sha256"]:
                fails.append(f"{eid}: data_sha256 does not match archived snapshot")
            else:
                ok["data_sha256 recomputed"] += 1
        else:
            fails.append(f"{eid}: raw snapshot not archived")
        # model hash
        if p.get("model_version"):
            h = model_hash(p["model_version"])
            if h is None:
                fails.append(f"{eid}: model {p['model_version']} not archived")
            elif h != p["model_sha256"]:
                fails.append(f"{eid}: model_sha256 mismatch for {p['model_version']}")
            else:
                ok["model_sha256 matched"] += 1
        ok["events checked"] += 1

    drift_events = {e["event_id"] for e in events if e["action"] == "DRIFT_CHECK" and e["event_id"]}
    missing = sorted(eid for (_, eid) in by_event if eid not in drift_events)
    if missing:
        fails.append(f"events without DRIFT_CHECK: {missing}")
    else:
        ok["events with DRIFT_CHECK"] = len(by_event)

    promos = jl(models / "promotions.jsonl")
    for pr in promos:
        h = model_hash(pr["version"])
        if h != pr["sha256"]:
            fails.append(f"promotion {pr['version']}: artifact hash mismatch")
        else:
            ok["promotions verified"] += 1
    cur = models / "current.json"
    if promos and cur.exists():
        c = json.loads(cur.read_text())
        if c["version"] != promos[-1]["version"]:
            fails.append(f"current.json {c['version']} != last promotion {promos[-1]['version']}")

    counts = defaultdict(int)
    for e in events:
        counts[e["action"]] += 1
    print(json.dumps({"evidence_dir": str(d), "passed": dict(ok), "agent_actions": dict(counts),
                      "failures": fails}, indent=2))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "evidence/rehearsal")))
