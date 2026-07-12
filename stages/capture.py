"""Stage 1 — Capture.

RL tasks learn from a reward, so Capture is skipped. Imitation tasks need
demonstrations: either recorded by a human via teleoperation (a manual pre-step)
or the downloadable pre-recorded set. The loop consumes whatever seed dataset
exists — it never blocks on live teleop.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from stages import common, isaac

# NVIDIA-provided 10-demo seed set for the Franka cube-stack task.
SEED_DATASET_URL = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/6.0/Isaac/IsaacLab/Mimic/franka_stack_datasets/dataset.hdf5"
)


def run(ctx):
    return common.dispatch(ctx, run_mock, run_real)


def _count_demos(path: Path) -> int | None:
    try:
        import h5py
        with h5py.File(path, "r") as f:
            return len(f["data"].keys()) if "data" in f else None
    except Exception:
        return None


def run_mock(ctx):
    if ctx.task_cfg.get("kind") == "rl":
        return {
            "status": "skipped-rl",
            "summary": "skipped — RL learns from reward, no demos needed",
            "metrics": {"reason": "reinforcement-learning task uses a reward function, not demonstrations"},
            "artifacts": [],
        }
    seed = 10
    dataset = ctx.store_text("dataset", f"robomimic HDF5 seed: {seed} demos for {ctx.task_label}", kind="dataset")
    return {
        "status": "done",
        "summary": f"{seed} seed demos ({ctx.params.get('capture_source', 'dataset')})",
        "metrics": {"format": "robomimic HDF5", "seed_demos": seed,
                    "source": ctx.params.get("capture_source", "dataset")},
        "artifacts": [dataset],
    }


def run_real(ctx):
    if ctx.task_cfg.get("kind") == "rl":
        return {
            "status": "skipped-rl",
            "summary": "skipped — RL learns from reward, no demos needed",
            "metrics": {"reason": "reinforcement-learning task uses a reward function, not demonstrations"},
            "artifacts": [],
        }

    source = ctx.params.get("capture_source", "dataset")
    ds = isaac.isaaclab_root() / "datasets" / "dataset.hdf5"
    ds.parent.mkdir(parents=True, exist_ok=True)

    if source == "download" and not ds.exists():
        # download on the box (curl); the manual teleop alternative is:
        #   scripts/tools/record_demos.py --task <label> --viz kit \
        #     --dataset_file ./datasets/dataset.hdf5 --num_demos N --teleop_device keyboard
        subprocess.run(["curl", "-fSL", "-o", str(ds), SEED_DATASET_URL], check=False)

    if not ds.exists():
        return {
            "status": "skipped",
            "summary": "no seed dataset — record via teleop (record_demos.py) or set capture_source=download",
            "metrics": {"expected": str(ds), "source": source},
            "artifacts": [],
        }

    n = _count_demos(ds)
    return {
        "status": "done",
        "summary": f"{n if n is not None else 'seed'} demos ({source})",
        "metrics": {"format": "robomimic HDF5", "seed_demos": n, "source": source, "dataset": str(ds)},
        "artifacts": [{"name": "dataset", "kind": "dataset", "path": str(ds)}],
        "notes": "teleop is a manual pre-step; the loop consumes the seed HDF5 that exists",
    }
