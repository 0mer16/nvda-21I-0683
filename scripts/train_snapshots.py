"""Reproduce the MLflow lineage for the two DVC data snapshots.

Trains on data-v1 (initial run) and then data-v2 (subsequent run) through the same train → gate → promote/reject
path the service uses, logging both runs to MLflow with the DVC md5 and git tag. Data is read from the DVC cache
of the in-repo remote, so the exact versioned bytes are used.

Usage: MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python scripts/train_snapshots.py <evidence_dir>
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nvda.data import bars_to_frame, file_sha256, load_csv_bars  # noqa: E402
from nvda.lifecycle import train_and_gate  # noqa: E402
from nvda.registry import Registry  # noqa: E402


def snapshot_path(tag: str) -> tuple[Path, str]:
    dvc = subprocess.run(["git", "show", f"{tag}:data/nvda.csv.dvc"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    md5 = next(line.split(":")[1].strip() for line in dvc.splitlines() if "md5:" in line)
    return ROOT / "dvc-storage" / "files" / "md5" / md5[:2] / md5[2:], md5


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "runtime-lineage")
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    reg = Registry(out)
    reg.ensure_fallback()
    results = []
    for tag in ("data-v1", "data-v2"):
        path, md5 = snapshot_path(tag)
        bars, rep = load_csv_bars(path)
        df = bars_to_frame(bars)
        incumbent = reg.serving() if reg.current_pointer() else None
        events = []
        res = train_and_gate(df, registry=reg, incumbent=incumbent,
                             trigger={"type": "dvc_snapshot", "dvc_tag": tag, "dvc_md5": md5},
                             mlflow_uri=uri, emit=lambda a, o, d: events.append({"action": a, "outcome": o}),
                             extra_tags={"dvc_tag": tag, "dvc_md5": md5, "dataset_sha256": file_sha256(path)})
        row = {"dvc_tag": tag, "dvc_md5": md5, "rows": len(df), "last_date": df["date"].iloc[-1],
               "outcome": res["outcome"], "version": res.get("version"), "mlflow_run_id": res.get("mlflow_run_id"),
               "holdout_brier": ((res.get("gate") or {}).get("holdout_metrics") or {}).get("brier"),
               "holdout_baseline_brier": ((res.get("gate") or {}).get("holdout_metrics") or {}).get("baseline_brier"),
               "serving_after": reg.serving().version, "events": events}
        results.append(row)
        print(json.dumps(row))
    (out / "lineage.json").write_text(json.dumps(results, indent=2), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
