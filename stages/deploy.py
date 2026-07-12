"""Stage 5 — Deploy & Improve.

Export the policy, measure control-rate inference latency, and — crucially —
write the ``next`` hint that closes the loop back to Capture. On-robot execution
needs hardware and is out of scope; this is deploy-as-inference.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

from stages import common, isaac


def run(ctx):
    return common.dispatch(ctx, run_mock, run_real)


def run_mock(ctx):
    policy = ctx.store_text(
        "policy",
        f"exported policy (ONNX) for {ctx.task_label}, iteration {ctx.iteration}",
        kind="policy",
    )
    latency_p50 = round(3.1 - 0.1 * (ctx.iteration - 1), 2)
    return {
        "status": "done",
        "summary": f"exported ONNX, {latency_p50} ms/step p50",
        "metrics": {
            "export_format": "onnx",
            "latency_p50_ms": latency_p50,
            "latency_p99_ms": round(latency_p50 + 1.4, 2),
            "action_chunk": 8,
            "on_robot": False,
        },
        "artifacts": [policy],
        "next": {
            "suggest": "widen domain randomization and re-run to compound robustness",
            "params": {"dr_scale": 0.1},
        },
    }


def run_real(ctx):
    ckpt = (ctx.prior.get("train", {}).get("metrics", {}) or {}).get("checkpoint")
    if not ckpt:
        return {"status": "skipped", "summary": "no real checkpoint to deploy",
                "metrics": {}, "artifacts": []}

    # exported policies (if any) may land under play.py's own run dir, so search
    # the whole logs tree — but ONLY consider files created during THIS run
    # (newer than train started), so we never pick up a stale export from an
    # earlier run of a different task/framework.
    since = 0.0
    tstart = (ctx.prior.get("train", {}) or {}).get("started")
    if tstart:
        try:
            since = dt.datetime.fromisoformat(tstart).timestamp()
        except Exception:
            since = 0.0
    logs_root = isaac.isaaclab_root() / "logs"

    def fresh(pattern):
        if not logs_root.exists():
            return []
        return sorted((p for p in logs_root.glob(pattern) if p.stat().st_mtime >= since),
                      key=lambda p: p.stat().st_mtime)

    onnx = fresh("**/exported/**/*.onnx")
    pt = fresh("**/exported/**/*.pt")
    export = onnx[-1] if onnx else (pt[-1] if pt else None)

    p50 = p99 = None
    note = None
    if onnx:
        try:
            import time
            import numpy as np
            import onnxruntime as ort

            sess = ort.InferenceSession(str(onnx[-1]), providers=["CPUExecutionProvider"])
            inp = sess.get_inputs()[0]
            shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
            x = np.random.randn(*shape).astype(np.float32)
            for _ in range(20):
                sess.run(None, {inp.name: x})
            ts = []
            for _ in range(200):
                t0 = time.perf_counter()
                sess.run(None, {inp.name: x})
                ts.append((time.perf_counter() - t0) * 1000.0)
            ts.sort()
            p50 = round(ts[len(ts) // 2], 3)
            p99 = round(ts[int(len(ts) * 0.99)], 3)
        except Exception as e:  # onnxruntime missing or shape issue — report honestly
            note = f"latency benchmark skipped: {e}"
    elif export is None:
        note = ("robomimic BC policy — ONNX export not wired yet (deploy-as-inference; latency TBD)"
                if ctx.task_cfg.get("kind") == "imitation"
                else "no exported policy found for this run (wire the export step)")

    metrics = {
        "export_format": "onnx" if onnx else ("torchscript" if pt else None),
        "export_path": str(export) if export else None,
        "latency_p50_ms": p50,
        "latency_p99_ms": p99,
        "on_robot": False,
    }
    if note:
        metrics["note"] = note
    summary = f"{p50} ms/step p50" if p50 is not None else (note or "deployed (no latency)")
    return {
        "status": "done",
        "summary": summary,
        "metrics": metrics,
        "artifacts": ([{"name": "policy", "kind": "policy", "path": str(export)}] if export else []),
        "next": {"suggest": "widen domain randomization and re-run to compound robustness",
                 "params": {"dr_scale": 0.1}},
    }
