"""Stage 2 — Simulate & Synthesize.

Stand up the task in the simulator and grow variety on top via domain
randomization (and optionally generative augmentation). Produces the
training-ready data the trainer consumes.
"""
from __future__ import annotations

import time

from stages import common, isaac


def _fresh(path, since: float) -> bool:
    """True only if the file exists AND was written during this run."""
    try:
        return path.exists() and path.stat().st_mtime >= since
    except Exception:
        return False


def run(ctx):
    return common.dispatch(ctx, run_mock, run_real)


def run_mock(ctx):
    num_envs = ctx.params.get("num_envs") or ctx.task_cfg.get("num_envs", 1024)
    dr_scale = ctx.params.get("dr_scale", 0.2)
    synthetic_samples = int(2000 * (1 + dr_scale))
    training_data = ctx.store_text(
        "training_data",
        f"training data: {ctx.task_label}, {num_envs} envs, dr_scale={dr_scale}",
        kind="training_data",
    )
    return {
        "status": "done",
        "summary": f"{num_envs} envs, domain-randomization scale {dr_scale}",
        "metrics": {
            "num_envs": num_envs,
            "dr_scale": dr_scale,
            "domain_randomization": ["textures", "lighting", "dynamics"],
            "synthetic_samples": synthetic_samples,
        },
        "artifacts": [training_data],
    }


def _synthesize_imitation(ctx):
    """Imitation path: annotate the seed demos, then Mimic-generate a large set."""
    mimic_task = ctx.task_cfg.get("mimic_label")
    gen_envs = int(ctx.params.get("num_envs") or ctx.task_cfg.get("generate_num_envs", 20))
    trials = int(ctx.params.get("generation_num_trials") or ctx.task_cfg.get("generation_num_trials", 1000))
    root = isaac.isaaclab_root()
    start = time.time()
    annotated = root / "datasets" / "annotated_dataset.hdf5"
    gen = root / "datasets" / "generated_dataset.hdf5"
    for f in (annotated, gen):   # remove stale intermediates so scripts write fresh (they won't overwrite)
        try:
            f.unlink()
        except Exception:
            pass

    _, _ = isaac.run_isaaclab(
        "scripts/imitation_learning/isaaclab_mimic/annotate_demos.py",
        ["--task", mimic_task, "--viz", "none", "--auto",
         "--input_file", "./datasets/dataset.hdf5", "--output_file", "./datasets/annotated_dataset.hdf5"],
        ctx.run_dir / "annotate_stdout.log", timeout=1800)
    if not _fresh(annotated, start):
        return {"status": "failed", "summary": "annotate produced no fresh dataset — see annotate_stdout.log",
                "metrics": {"step": "annotate"}, "artifacts": []}

    gen = root / "datasets" / "generated_dataset.hdf5"
    _, _ = isaac.run_isaaclab(
        "scripts/imitation_learning/isaaclab_mimic/generate_dataset.py",
        ["--viz", "none", "--num_envs", str(gen_envs), "--generation_num_trials", str(trials),
         "--input_file", "./datasets/annotated_dataset.hdf5", "--output_file", "./datasets/generated_dataset.hdf5"],
        ctx.run_dir / "generate_stdout.log", timeout=7200)
    if not _fresh(gen, start):
        return {"status": "failed", "summary": "mimic generate produced no fresh dataset — see generate_stdout.log",
                "metrics": {"step": "generate"}, "artifacts": []}

    n = isaac.count_hdf5_demos(gen)
    return {
        "status": "done",
        "summary": f"Mimic generated {n if n is not None else trials} demos",
        "metrics": {"synthesizer": "Isaac Lab Mimic", "generation_num_trials": trials,
                    "generated_demos": n, "gen_envs": gen_envs, "dataset": str(gen)},
        "artifacts": [{"name": "generated_dataset", "kind": "dataset", "path": str(gen)}],
    }


def run_real(ctx):
    if ctx.task_cfg.get("kind") == "imitation":
        return _synthesize_imitation(ctx)
    # For an RL task the environment (and its domain randomization) is defined by
    # the Isaac Lab task config and instantiated by the train stage. Here we
    # record that configuration as the real Simulate report.
    num_envs = ctx.params.get("num_envs") or ctx.task_cfg.get("num_envs")
    dr_scale = ctx.params.get("dr_scale", 0.2)
    return {
        "status": "done",
        "summary": f"{num_envs} envs, domain-randomization scale {dr_scale}",
        "metrics": {
            "task": ctx.task_label,
            "num_envs": num_envs,
            "dr_scale": dr_scale,
            "domain_randomization": ["Isaac Lab event cfg"],
            "note": "env instantiated by the train stage for RL tasks",
        },
        "artifacts": [],
    }
