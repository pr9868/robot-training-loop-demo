"""Stage 4 — Validate.

Run the trained policy back in simulation, score it over N episodes, and record
a rollout clip. Sim-eval only — a good score is necessary, not a safety
certificate; the production-safety half is intentionally left as an open seam.
"""
from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

from stages import common, isaac


def _run_since(ctx) -> float:
    """Epoch of when train started — used to ignore stale videos from earlier runs."""
    tstart = (ctx.prior.get("train", {}) or {}).get("started")
    if tstart:
        try:
            return dt.datetime.fromisoformat(tstart).timestamp()
        except Exception:
            return 0.0
    return 0.0


def _newest_fresh_video(since: float):
    logs_root = isaac.isaaclab_root() / "logs"
    if not logs_root.exists():
        return None
    vids = sorted((p for p in logs_root.glob("**/videos/**/*.mp4") if p.stat().st_mtime >= since),
                  key=lambda p: p.stat().st_mtime)
    return str(vids[-1]) if vids else None


def run(ctx):
    return common.dispatch(ctx, run_mock, run_real)


def run_mock(ctx):
    episodes = 200
    success_rate = common.improve(base=0.72, step=0.09, iteration=ctx.iteration, cap=0.98)
    video = ctx.store_text(
        "eval_video",
        f"rollout video placeholder: {ctx.task_label}, success {success_rate}",
        kind="video",
    )
    return {
        "status": "done",
        "summary": f"{round(success_rate * 100)}% success over {episodes} episodes",
        "metrics": {
            "success_rate": success_rate,
            "episodes": episodes,
            "ep_len_mean": 187,
            "safety_certified": False,
        },
        "artifacts": [video],
        "notes": "sim-eval only; sim-to-real / production-safety proof is unsolved and out of scope",
    }


def _validate_imitation(ctx):
    ckpt = (ctx.prior.get("train", {}).get("metrics", {}) or {}).get("checkpoint")
    if not ckpt:
        return {"status": "skipped", "summary": "no BC checkpoint from train", "metrics": {}, "artifacts": []}
    live = bool(ctx.params.get("livestream"))
    # robomimic's play.py does NOT accept --video/--video_length (those belong to
    # the rsl_rl play script). Run the rollout headless — or livestream it for live
    # screen-recording — and parse the success rate from stdout.
    rc, out = isaac.run_isaaclab(
        "scripts/imitation_learning/robomimic/play.py",
        ["--task", ctx.task_label, "--num_rollouts", "50", "--checkpoint", ckpt,
         "--horizon", "400", *isaac.display_args(live)],
        ctx.run_dir / "validate_stdout.log", timeout=2400)
    succ = [float(x) for x in re.findall(r"[Ss]uccess[ _]?[Rr]ate[:=]?\s*([0-9.]+)", out)]
    success_rate = round(succ[-1], 3) if succ else None
    if success_rate is None and rc not in (0, 124):
        return {"status": "failed",
                "summary": "rollout produced no success rate — see validate_stdout.log",
                "metrics": {"returncode": rc}, "artifacts": []}
    video = _newest_fresh_video(_run_since(ctx))
    return {
        "status": "done",
        "summary": (f"{round(success_rate * 100)}% success" if success_rate is not None else "eval complete")
                   + (" (video captured)" if video else ""),
        "metrics": {"episodes": 50, "success_rate": success_rate, "safety_certified": False,
                    "timed_out": rc == 124},
        "artifacts": [{"name": "eval_video", "kind": "video", "path": video}] if video else [],
        "notes": "sim-eval only; production-safety proof is out of scope",
    }


def run_real(ctx):
    if ctx.task_cfg.get("kind") == "imitation":
        return _validate_imitation(ctx)
    framework = "rsl_rl"
    task = ctx.task_label
    ckpt = (ctx.prior.get("train", {}).get("metrics", {}) or {}).get("checkpoint")
    if not ckpt:
        return {
            "status": "skipped",
            "summary": "no real checkpoint from train — run train in real mode first",
            "metrics": {},
            "artifacts": [],
        }

    live = bool(ctx.params.get("livestream"))
    script = f"scripts/reinforcement_learning/{framework}/play.py"
    args = ["--task", task, "--num_envs", "32", "--checkpoint", ckpt,
            "--video", "--video_length", "200", *isaac.display_args(live)]
    log = ctx.run_dir / "validate_stdout.log"
    # play.py runs continuously; bound it so the loop can't hang. Video is
    # written well before the timeout.
    rc, out = isaac.run_isaaclab(script, args, log, timeout=240)

    rewards = [float(x) for x in re.findall(r"reward[:=]\s*([-0-9.]+)", out, re.I)]
    eval_reward = round(sum(rewards) / len(rewards), 3) if rewards else None
    # only videos created during THIS run (avoid picking up a stale one).
    video = _newest_fresh_video(_run_since(ctx))

    timed_out = rc == 124
    metrics = {
        "episodes": 32,
        "eval_reward": eval_reward,
        "safety_certified": False,
        "timed_out": timed_out,
    }
    artifacts = [{"name": "eval_video", "kind": "video", "path": video}] if video else []
    return {
        "status": "done",
        "summary": (f"eval reward {eval_reward}" if eval_reward is not None else "eval complete")
                   + (" (video captured)" if video else ""),
        "metrics": metrics,
        "artifacts": artifacts,
        "notes": "sim-eval only; production-safety proof is out of scope",
    }
