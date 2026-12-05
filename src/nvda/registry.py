"""Local model registry: versioned immutable artifacts + an atomic serving pointer (current.json)."""
from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import joblib

from .model import ModelArtifact, serialise, sha256_bytes
from .store import utcnow

FALLBACK_VERSION = "nvda-baserate-v1"


@dataclass
class Serving:
    version: str
    sha256: str
    kind: str
    trained_through: str | None
    artifact: ModelArtifact
    path: str

    @property
    def reference(self) -> dict:
        return self.artifact.meta.get("reference") or {}


class Registry:
    def __init__(self, root: Path):
        self.root = root
        self.models = root / "models"
        self.models.mkdir(parents=True, exist_ok=True)
        self.pointer = self.models / "current.json"
        self._lock = threading.RLock()
        self._cache: Serving | None = None

    # ---- artifacts
    def save(self, art: ModelArtifact, version: str) -> tuple[Path, str]:
        d = self.models / version
        d.mkdir(parents=True, exist_ok=True)
        blob = serialise(art)
        path = d / "model.joblib"
        if not path.exists():  # immutable once written
            path.write_bytes(blob)
        sha = sha256_bytes(path.read_bytes())
        (d / "meta.json").write_text(json.dumps({**art.meta, "version": version, "sha256": sha, "kind": art.kind},
                                                indent=2, default=str), "utf-8")
        return path, sha

    def next_version(self) -> str:
        nums = [int(m.group(1)) for p in self.models.iterdir() if (m := re.fullmatch(r"nvda-v(\d+)", p.name))]
        return f"nvda-v{max(nums, default=0) + 1}"

    def ensure_fallback(self) -> tuple[Path, str]:
        art = ModelArtifact("base_rate", None, meta={"description": "60-label causal UP rate, clipped [0.05,0.95]",
                                                     "trained_through": None})
        return self.save(art, FALLBACK_VERSION)

    # ---- pointer
    def current_pointer(self) -> dict | None:
        if not self.pointer.exists():
            return None
        return json.loads(self.pointer.read_text("utf-8"))

    def promote(self, version: str, sha: str, kind: str, trained_through: str | None, reason: dict) -> dict:
        with self._lock:
            prev = self.current_pointer()
            rec = {"version": version, "sha256": sha, "kind": kind, "trained_through": trained_through,
                   "path": str(self.models / version / "model.joblib"), "promoted_at": utcnow(),
                   "previous": {k: prev.get(k) for k in ("version", "sha256")} if prev else None, "reason": reason}
            tmp = self.pointer.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, indent=2, default=str), "utf-8")
            tmp.replace(self.pointer)  # atomic swap
            with open(self.models / "promotions.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
            self._cache = None
            return rec

    def serving(self) -> Serving:
        """Currently serving model; falls back to the base-rate artifact if the pointer/artifact is unusable."""
        with self._lock:
            ptr = self.current_pointer()
            if self._cache and ptr and self._cache.version == ptr["version"]:
                return self._cache
            try:
                if not ptr:
                    raise FileNotFoundError("no promoted model")
                path = Path(ptr["path"])
                if sha256_bytes(path.read_bytes()) != ptr["sha256"]:
                    raise ValueError("artifact hash mismatch")
                art = joblib.load(path)
                self._cache = Serving(ptr["version"], ptr["sha256"], art.kind, ptr.get("trained_through"), art, str(path))
            except Exception as exc:  # noqa: BLE001 - any failure => fallback, never no model
                path, sha = self.ensure_fallback()
                art = joblib.load(path)
                art.meta["fallback_reason"] = str(exc)
                self._cache = Serving(FALLBACK_VERSION, sha, "base_rate", None, art, str(path))
            return self._cache
