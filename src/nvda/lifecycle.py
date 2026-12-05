"""Training, quality gate, promotion/rejection and MLflow lineage."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import policy
from .data import canonical_json
from .drift import reference_stats
from .features import FEATURES, base_rate_series, build_features, build_labels
from .model import ModelArtifact, fit_logit, metrics, walk_forward
from .registry import Registry, Serving

os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")

Emit = Callable[[str, str, dict], None]


def _noop(action: str, outcome: str, details: dict) -> None:  # pragma: no cover
    pass


def data_version(df: pd.DataFrame) -> dict:
    bars = df.to_dict(orient="records")
    return {"training_data_sha256": hashlib.sha256(canonical_json(bars).encode()).hexdigest(),
            "rows": int(len(df)), "first_date": str(df["date"].iloc[0]), "last_date": str(df["date"].iloc[-1])}


def log_mlflow(uri: str, run_name: str, params: dict, metrics_: dict, tags: dict, files: dict[str, Path]) -> str | None:
    """Log a run; returns run_id or None. MLflow outages never block training or serving."""
    if not uri:
        return None
    run_id = None
    try:
        import mlflow
        from mlflow.tracking import MlflowClient
        mlflow.set_tracking_uri(uri)
        exp = mlflow.set_experiment("nvda-direction")
        # Explicit client calls (no fluent end_run): the fluent API prints an emoji on exit, which crashes on
        # non-UTF-8 consoles and would lose the run id.
        client = MlflowClient(uri)
        run = client.create_run(exp.experiment_id, run_name=run_name)
        run_id = run.info.run_id
        for k, v in params.items():
            client.log_param(run_id, k, str(v)[:500])
        for k, v in metrics_.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                client.log_metric(run_id, k, float(v))
        for k, v in tags.items():
            client.set_tag(run_id, k, str(v))
        for name, path in files.items():
            if path and Path(path).exists():
                client.log_artifact(run_id, str(path), artifact_path=name)
        client.set_terminated(run_id, "FINISHED")
        return run_id
    except Exception as exc:  # noqa: BLE001
        print(f"[mlflow] logging failed: {exc!r}", flush=True)
        return run_id


def set_mlflow_tags(uri: str, run_id: str | None, tags: dict) -> None:
    if not uri or not run_id:
        return
    try:
        from mlflow.tracking import MlflowClient
        c = MlflowClient(uri)
        for k, v in tags.items():
            c.set_tag(run_id, k, str(v))
    except Exception as exc:  # noqa: BLE001
        print(f"[mlflow] tag failed: {exc}", flush=True)


def default_fit(df: pd.DataFrame, upto: int | None) -> ModelArtifact:
    pipe, info = fit_logit(df, upto=upto)
    return ModelArtifact("logit_shrunk", pipe, list(FEATURES), meta=info)


def train_and_gate(df: pd.DataFrame, *, registry: Registry, incumbent: Serving | None, trigger: dict,
                   mlflow_uri: str = "", emit: Emit = _noop, fit_fn=default_fit,
                   extra_tags: dict | None = None) -> dict:
    """Train a candidate on valid visible data, gate it, then promote it or keep the incumbent.

    Returns {"outcome": PROMOTED|REJECTED|BLOCKED|FAILED, ...}. Never raises for model problems.
    """
    df = df.sort_values("date").reset_index(drop=True)
    X, y = build_features(df), build_labels(df)
    usable = np.flatnonzero((X.notna().all(axis=1) & y.notna()).to_numpy())
    dv = data_version(df)
    label_cutoff = str(df["date"].iloc[-1])
    base_details = {"trigger": trigger, "data_version": dv, "label_cutoff": label_cutoff,
                    "n_labelled": int(len(usable)), "min_required": policy.MIN_TRAIN_ROWS}
    if len(usable) < policy.MIN_TRAIN_ROWS:
        emit("TRAIN", "BLOCKED", {**base_details, "reason": "insufficient_safe_labelled_data"})
        return {"outcome": "BLOCKED", **base_details}

    version = registry.next_version()
    try:
        hold = usable[-policy.GATE_HOLDOUT_ROWS:]
        cand_gate = fit_fn(df, int(hold[0]))
        p_all = cand_gate.predict_frame(df)
        base = base_rate_series(y).to_numpy()
        yh, ph, bh = y.to_numpy()[hold], p_all[hold], base[hold]
        cand_m = metrics(ph, yh, bh) if np.all(np.isfinite(ph)) else {"brier": float("nan")}
        emit("TRAIN", "COMPLETED", {**base_details, "candidate_version": version, "gate_fit": cand_gate.meta,
                                     "holdout": [str(df["date"].iloc[hold[0]]), str(df["date"].iloc[hold[-1]])]})
    except Exception as exc:  # noqa: BLE001
        emit("TRAIN", "FAILED", {**base_details, "error": f"{type(exc).__name__}: {exc}"})
        return {"outcome": "FAILED", "error": str(exc), **base_details}

    # ---------------- quality gate (frozen criteria from policy.py)
    checks: dict[str, dict] = {}
    finite = bool(np.all(np.isfinite(ph)) and np.all((ph >= 0) & (ph <= 1)))
    checks["probabilities_finite_in_range"] = {"value": finite, "pass": finite}
    if finite:
        tol = policy.GATE_BRIER_TOLERANCE
        checks["brier_vs_baseline"] = {"candidate": cand_m["brier"], "baseline": cand_m["baseline_brier"],
                                       "tolerance": tol, "pass": cand_m["brier"] <= cand_m["baseline_brier"] + tol}
        checks["calibration_gap"] = {"value": cand_m["calibration_gap"], "max": policy.GATE_MAX_CALIBRATION_GAP,
                                     "pass": cand_m["calibration_gap"] <= policy.GATE_MAX_CALIBRATION_GAP}
        inc_detail = {"pass": True, "comparable": False}
        if incumbent is not None:
            tt = incumbent.trained_through or ""
            unseen = [i for i in hold if str(df["date"].iloc[i]) > tt] if incumbent.kind != "base_rate" else list(hold)
            if len(unseen) >= 20:
                pi = incumbent.artifact.predict_frame(df)
                sel = np.isin(hold, unseen)
                ib = float(np.mean((pi[unseen] - y.to_numpy()[unseen]) ** 2))
                cb = float(np.mean((ph[sel] - yh[sel]) ** 2))
                inc_detail = {"comparable": True, "n": len(unseen), "incumbent_version": incumbent.version,
                              "incumbent_brier": ib, "candidate_brier": cb, "tolerance": tol, "pass": cb <= ib + tol}
            else:
                inc_detail.update(n_unseen=len(unseen), note="incumbent saw the holdout; baseline comparison governs")
        checks["brier_vs_incumbent"] = inc_detail
    passed = all(c["pass"] for c in checks.values())
    gate = {"candidate_version": version, "holdout_metrics": cand_m, "checks": checks, "passed": passed,
            "criteria": {"tolerance": policy.GATE_BRIER_TOLERANCE, "max_calibration_gap": policy.GATE_MAX_CALIBRATION_GAP,
                         "holdout_rows": policy.GATE_HOLDOUT_ROWS}}
    emit("QUALITY_CHECK", "PASS" if passed else "FAIL", {**gate, "trigger": trigger})

    # ---------------- final artifact (refit on all safe data if passing; keep gate-fit artifact if rejected)
    try:
        final = fit_fn(df, None) if passed else cand_gate
        final.meta.update({"reference": reference_stats(df), "data_version": dv, "gate": gate, "trigger": trigger,
                           "trained_through": final.meta.get("trained_through")})
        if passed:
            p_last = final.predict_last(df)
            if not np.isfinite(p_last):
                raise ValueError("final model produced non-finite probability")
        path, sha = registry.save(final, version)
    except Exception as exc:  # noqa: BLE001
        emit("REJECT", "FINAL_FIT_FAILED", {"candidate_version": version, "error": str(exc)})
        return {"outcome": "FAILED", "error": str(exc), **base_details}

    with tempfile.TemporaryDirectory() as td:
        gate_file = Path(td) / "gate.json"
        gate_file.write_text(json.dumps(gate, indent=2, default=str))
        wf = {}
        try:
            wf = walk_forward(df, start=max(300, len(df) - 400), step=20) if len(df) > 400 else {}
        except Exception:  # noqa: BLE001
            wf = {}
        run_id = log_mlflow(
            mlflow_uri, version,
            params={"model_kind": final.kind, "logit_C": policy.LOGIT_C, "shrink_weight": policy.SHRINK_WEIGHT,
                    "base_rate_window": policy.BASE_RATE_WINDOW, "train_window_rows": policy.TRAIN_WINDOW_ROWS,
                    "features": ",".join(final.features), "trained_through": final.meta.get("trained_through"),
                    "label_cutoff": label_cutoff, **{f"data_{k}": v for k, v in dv.items()}},
            metrics_={**{f"holdout_{k}": v for k, v in cand_m.items() if isinstance(v, (int, float))},
                      **{f"walkforward_{k}": v for k, v in wf.items() if isinstance(v, (int, float))}},
            tags={"candidate_version": version, "model_sha256": sha, "gate_passed": passed,
                  "trigger": trigger.get("type"), **(extra_tags or {})},
            files={"model": path, "gate": gate_file},
        )
    meta_path = registry.models / version / "meta.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    meta.update({"mlflow_run_id": run_id, "walk_forward": wf})
    meta_path.write_text(json.dumps(meta, indent=2, default=str), "utf-8")

    if not passed:
        emit("REJECT", "REJECTED", {"candidate_version": version, "candidate_sha256": sha, "mlflow_run_id": run_id,
                                    "kept_version": incumbent.version if incumbent else None,
                                    "failed_checks": [k for k, c in checks.items() if not c["pass"]]})
        set_mlflow_tags(mlflow_uri, run_id, {"decision": "rejected"})
        return {"outcome": "REJECTED", "version": version, "sha256": sha, "gate": gate, "mlflow_run_id": run_id}

    old = incumbent.version if incumbent else None
    old_sha = incumbent.sha256 if incumbent else None
    rec = registry.promote(version, sha, final.kind, final.meta.get("trained_through"),
                           reason={"trigger": trigger, "mlflow_run_id": run_id, "holdout_brier": cand_m["brier"]})
    serving = registry.serving()
    emit("PROMOTE", "PROMOTED", {"old_version": old, "old_sha256": old_sha, "new_version": version, "new_sha256": sha,
                                 "serving_version_after_swap": serving.version,
                                 "serving_sha256_after_swap": serving.sha256, "mlflow_run_id": run_id,
                                 "trained_through": final.meta.get("trained_through"), "data_version": dv})
    set_mlflow_tags(mlflow_uri, run_id, {"decision": "promoted", "serving": "true"})
    return {"outcome": "PROMOTED", "version": version, "sha256": sha, "gate": gate, "mlflow_run_id": run_id,
            "pointer": rec, "trained_through": final.meta.get("trained_through")}
