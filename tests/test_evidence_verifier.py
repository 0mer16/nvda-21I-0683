"""The evidence verifier must pass on genuine evidence and fail on tampered evidence."""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REHEARSAL = ROOT / "evidence" / "rehearsal"
# The image excludes evidence/ (.dockerignore); these run from a repo checkout (local, CI test job).
pytestmark = pytest.mark.skipif(not REHEARSAL.exists(), reason="evidence/rehearsal not present in this build")
spec = importlib.util.spec_from_file_location("verify_evidence", ROOT / "scripts" / "verify_evidence.py")
verify = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verify)


def test_genuine_rehearsal_evidence_verifies():
    assert verify.main(REHEARSAL) == 0


def test_tampered_snapshot_is_detected(tmp_path):
    d = tmp_path / "ev"
    shutil.copytree(REHEARSAL, d)
    snap = d / "snapshots" / "mock-01" / "evt-0001.json"
    raw = json.loads(snap.read_text())
    raw["bars"][-1]["close"] += 1.0  # a "repaired" value pretending to be what was received
    snap.write_text(json.dumps(raw))
    assert verify.main(d) == 1


def test_changed_retry_payload_is_detected(tmp_path):
    d = tmp_path / "ev"
    shutil.copytree(REHEARSAL, d)
    lines = (d / "predictions.jsonl").read_text().splitlines()
    rec = json.loads(lines[0])
    rec["payload"]["probability_up"] = 0.99
    rec["payload"]["direction"] = "UP"
    lines.append(json.dumps(rec))  # second attempt with a different payload for the same event
    (d / "predictions.jsonl").write_text("\n".join(lines) + "\n")
    assert verify.main(d) == 1
