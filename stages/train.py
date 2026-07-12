"""Stage 3 — Train.

Shape a policy to the task: RL (reward) for the smoke-test task, or imitation
learning on the captured + synthetic data for the manipulation task. Produces a
checkpoint the validator consumes.
"""
from __future__ import annotations

import re
import shutil
import time

from stages import common, isaac


def run(ctx):
    return common.dispatch(ctx, run_mock, run_real)


def run_mock(ctx):
    algo = "PPO" if ctx.task_cfg.get("kind") == "rl" else "BC"
    steps = 150
    final_reward = common.improve(base=440.0, step=30.0, iteration=ctx.iteration, cap=500.0)
    curve = [[int(s * steps / 8), round(final_reward * (s / 8) ** 0.6, 1)] for s in range(9)]
    checkpoint = ctx.store_text(
        "checkpoint",
        f"checkpoint: {algo} on {ctx.task_label}, iteration {ctx.iteration}, reward {final_reward}",
        kind="checkpoint",
    )
    return {
        "status": "done",
        "summary": f"{algo}, final reward {final_reward}",
        "metrics": {
            "algo": algo,
            "steps": steps,
            "final_reward": final_reward,
            "reward_curve": curve,
            "wall_clock_s": 168,
        },
        "artifacts": [checkpoint],
    }


def _train_imitation(ctx):
    """Imitation path: behavior cloning with robomimic on the generated dataset."""
    root = isaac.isaaclab_root()
    gen = root / "datasets" / "generated_dataset.hdf5"
    if not gen.exists():
        return {"status": "skipped", "summary": "no generated dataset — run synthesize first",
                "metrics": {"expected": str(gen)}, "artifacts": []}
    # robomimic's train.py calls input() to confirm overwriting an existing model
    # dir; headless there is no stdin -> OSError and the script dies. Remove the
    # stale experiment dir so it creates a fresh one without prompting.
    exp_dir = root / "logs" / "robomimic" / ctx.task_label
    if exp_dir.exists():
        shutil.rmtree(exp_dir, ignore_errors=True)
    start = time.time()
    rc, out = isaac.run_isaaclab(
        "scripts/imitation_learning/robomimic/train.py",
        ["--task", ctx.task_label, "--algo", "bc", "--dataset", "./datasets/generated_dataset.hdf5"],
        ctx.run_dir / "train_stdout.log", timeout=14400)
    if rc != 0:
        return {"status": "failed", "summary": f"BC training exited {rc}",
                "metrics": {"returncode": rc, "framework": "robomimic"}, "artifacts": []}
    succ = [float(x) for x in re.findall(r"[Ss]uccess[ _]?[Rr]ate[:=]?\s*([0-9.]+)", out)]
    best_success = round(max(succ), 3) if succ else None
    ckpts = sorted((p for p in (root / "logs" / "robomimic").glob("**/*.pth") if p.stat().st_mtime >= start),
                   key=lambda p: p.stat().st_mtime)
    ckpt = ckpts[-1] if ckpts else None
    if ckpt is None:
        return {"status": "failed", "summary": "BC training produced no fresh checkpoint — see train_stdout.log",
                "metrics": {"framework": "robomimic"}, "artifacts": []}
    metrics = {"algo": "BC", "framework": "robomimic", "best_success_rate": best_success}
    artifacts = []
    if ckpt is not None:
        metrics["checkpoint"] = str(ckpt)
        artifacts.append({"name": "checkpoint", "kind": "checkpoint", "path": str(ckpt)})
    return {"status": "done",
            "summary": f"BC {ctx.task_label}" + (f", best success {best_success}" if best_success is not None else ""),
            "metrics": metrics, "artifacts": artifacts}


def run_real(ctx):
    if ctx.task_cfg.get("kind") == "imitation":
        return _train_imitation(ctx)
    # rsl_rl (not rl_games) so that the eval/play step exports policy.onnx natively.
    framework = "rsl_rl"
    task = ctx.task_label
    iters = int(ctx.params.get("max_iterations", 150))
    script = f"scripts/reinforcement_learning/{framework}/train.py"
    live = bool(ctx.params.get("livestream"))
    num_envs = ctx.params.get("num_envs")
    args = ["--task", task, "--max_iterations", str(iters)]
    if num_envs:
        args += ["--num_envs", str(int(num_envs))]
    args += isaac.display_args(live)
    log = ctx.run_dir / "train_stdout.log"
    start = time.time()
    rc, out = isaac.run_isaaclab(script, args, log)
    if rc != 0:
        return {
            "status": "failed",
            "summary": f"training exited with code {rc} (see train_stdout.log)",
            "metrics": {"returncode": rc, "framework": framework},
            "artifacts": [],
        }

    rewards = [float(x) for x in re.findall(r"[Mm]ean reward:?\s*([-0-9.]+)", out)]
    final_reward = round(rewards[-1], 3) if rewards else None
    wt = re.search(r"Total time:\s*([0-9.]+)", out) or re.search(r"Training time:\s*([0-9.]+)", out)
    wall = float(wt.group(1)) if wt else None
    curve = [[i, r] for i, r in enumerate(rewards)]
    if not curve and final_reward is not None:
        curve = [[0, 0.0], [iters, final_reward]]

    root = isaac.isaaclab_root()
    ckpts = sorted((p for p in (root / "logs" / framework).glob("**/model_*.pt") if p.stat().st_mtime >= start),
                   key=lambda p: p.stat().st_mtime)
    ckpt = ckpts[-1] if ckpts else None
    if final_reward is None and ckpt is None:
        return {"status": "failed", "summary": "training produced no reward or checkpoint — see train_stdout.log",
                "metrics": {"framework": framework}, "artifacts": []}

    metrics = {
        "algo": "PPO",
        "framework": framework,
        "max_iterations": iters,
        "final_reward": round(final_reward, 3) if final_reward is not None else None,
        "reward_curve": curve,
        "wall_clock_s": wall,
    }
    artifacts = []
    if ckpt is not None:
        metrics["checkpoint"] = str(ckpt)
        artifacts.append({"name": "checkpoint", "kind": "checkpoint", "path": str(ckpt)})
    return {
        "status": "done",
        "summary": f"PPO {task}, final reward {metrics['final_reward']}",
        "metrics": metrics,
        "artifacts": artifacts,
    }
