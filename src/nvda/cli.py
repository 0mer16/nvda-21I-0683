"""Command line: `python -m nvda.cli train|manifest|export`.

train    : train a candidate on currently visible valid data (dev CSV offline; dev CSV + validated replay bars in
           replay), run the frozen quality gate, promote or reject. Same code path as drift-triggered retraining.
manifest : write the model manifest (serving model, hash, cutoff, data hash, MLflow run, metrics).
export   : copy logs, manifests and model metadata into EVIDENCE_PATH/export for collection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys

from .config import load_settings
from .data import BarStore, bars_to_frame, file_sha256, load_csv_bars
from .lifecycle import train_and_gate
from .registry import Registry
from .store import JsonlLog, utcnow


def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(settings, registry: Registry) -> dict:
    sv = registry.serving()
    ptr = registry.current_pointer() or {}
    meta_path = registry.models / sv.version / "meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
    ds = settings.dataset_path
    manifest = {
        "generated_at": utcnow(), "roll_no": settings.roll_no,
        "model_version": sv.version, "model_kind": sv.kind, "model_path": sv.path, "model_sha256": sv.sha256,
        "trained_through": sv.trained_through, "promoted_at": ptr.get("promoted_at"), "previous": ptr.get("previous"),
        "mlflow_run_id": meta.get("mlflow_run_id"), "mlflow_tracking_uri": settings.mlflow_tracking_uri or None,
        "validation_metrics": (meta.get("gate") or {}).get("holdout_metrics"), "walk_forward": meta.get("walk_forward"),
        "gate": (meta.get("gate") or {}).get("checks"), "training_data": meta.get("data_version"),
        "dataset": {"path": str(ds), "sha256": file_sha256(ds) if ds.exists() else None,
                    "dvc_md5": md5_file(ds) if ds.exists() else None, "dvc_file": "data/nvda.csv.dvc"},
    }
    out = settings.evidence_path / "model_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, default=str), "utf-8")
    return manifest


def cmd_train(settings) -> int:
    reg = Registry(settings.evidence_path)
    reg.ensure_fallback()
    store = BarStore(settings.evidence_path / "state" / "valid_bars.json")
    if settings.dataset_path.exists():
        bars, _ = load_csv_bars(settings.dataset_path)
        if len(store) == 0:
            store.merge(bars)
    df = bars_to_frame(store.series())
    log = JsonlLog(settings.evidence_path)
    incumbent = reg.serving() if reg.current_pointer() else None

    def emit(action, outcome, details):
        log.append("agent_events.jsonl", {"timestamp_utc": utcnow(), "roll_no": settings.roll_no, "session_id": None,
                                          "event_id": None, "action": action, "outcome": outcome,
                                          "model_version": incumbent.version if incumbent else None,
                                          "details": json.loads(json.dumps(details, default=str))})
    emit("RETRAIN_REQUESTED", "MANUAL", {"trigger": {"type": "make_train"}, "rows": len(df)})
    res = train_and_gate(df, registry=reg, incumbent=incumbent, trigger={"type": "make_train"},
                         mlflow_uri=settings.mlflow_tracking_uri, emit=emit)
    write_manifest(settings, reg)
    print(json.dumps({k: res.get(k) for k in ("outcome", "version", "sha256", "mlflow_run_id", "trained_through")},
                     default=str))
    return 0 if res["outcome"] in ("PROMOTED", "REJECTED") else 1


def cmd_export(settings) -> int:
    reg = Registry(settings.evidence_path)
    write_manifest(settings, reg)
    root = settings.evidence_path
    out = root / "export"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("predictions.jsonl", "agent_events.jsonl", "agent_receipts.jsonl", "decisions.jsonl",
                 "session_summary.jsonl", "model_manifest.json"):
        if (root / name).exists():
            shutil.copy2(root / name, out / name)
    if (root / "models").exists():
        shutil.copytree(root / "models", out / "models", ignore=shutil.ignore_patterns("*.tmp"))
    if (root / "snapshots").exists():
        shutil.copytree(root / "snapshots", out / "snapshots")
    print(str(out))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nvda")
    ap.add_argument("command", choices=["train", "manifest", "export"])
    a = ap.parse_args(argv)
    s = load_settings()
    if a.command == "train":
        return cmd_train(s)
    if a.command == "manifest":
        print(json.dumps(write_manifest(s, Registry(s.evidence_path)), indent=2, default=str))
        return 0
    return cmd_export(s)


if __name__ == "__main__":
    sys.exit(main())
