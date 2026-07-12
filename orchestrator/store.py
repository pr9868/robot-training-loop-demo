"""Content-addressable artifact store and report/manifest I/O.

Artifacts (checkpoints, datasets, videos) are written under
``runs/<run_id>/artifacts/<sha256>`` and referenced from stage reports by
hash, so a run is reproducible and de-duplicated. Stage reports and the
``loop.json`` manifest are plain JSON in the run directory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def put_bytes(run_dir: Path, name: str, data: bytes, kind: str) -> dict[str, Any]:
    """Store bytes content-addressably and return an artifact reference."""
    digest = _sha256_bytes(data)
    art_dir = run_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    blob = art_dir / digest
    if not blob.exists():
        blob.write_bytes(data)
    return {"name": name, "kind": kind, "hash": digest, "path": f"artifacts/{digest}"}


def put_text(run_dir: Path, name: str, text: str, kind: str) -> dict[str, Any]:
    return put_bytes(run_dir, name, text.encode("utf-8"), kind)


def write_report(run_dir: Path, index: int, stage: str, report: dict[str, Any]) -> Path:
    path = run_dir / f"{index:02d}_{stage}.json"
    path.write_text(json.dumps(report, indent=2))
    return path


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def write_manifest(run_dir: Path, manifest: dict[str, Any]) -> Path:
    path = run_dir / "loop.json"
    path.write_text(json.dumps(manifest, indent=2))
    return path
