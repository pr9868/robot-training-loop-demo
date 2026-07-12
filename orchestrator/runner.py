"""The loop runner.

Usage:
    python -m orchestrator.runner --task cartpole --mode mock
    python -m orchestrator.runner --task franka --mode mock --iterations 2

Loads ``loop.yaml``, resolves the stage DAG, and runs each stage in dependency
order, writing one report per stage plus a ``loop.json`` manifest. When the
final stage emits a ``next`` hint, its parameters seed the next iteration —
that is the return belt.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from orchestrator import store

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE_INDEX = {"capture": 1, "simulate": 2, "train": 3, "validate": 4, "deploy": 5}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


@dataclass
class Context:
    run_dir: Path
    run_id: str
    task: str
    task_cfg: dict[str, Any]
    mode: str
    iteration: int = 1
    params: dict[str, Any] = field(default_factory=dict)
    prior: dict[str, Any] = field(default_factory=dict)
    log: Callable[[str], None] = print

    @property
    def task_label(self) -> str:
        return self.task_cfg.get("label", self.task)

    def store_text(self, name: str, text: str, kind: str) -> dict[str, Any]:
        return store.put_text(self.run_dir, name, text, kind)


def _topo_order(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_name = {s["name"]: s for s in stages}
    resolved: list[str] = []
    visiting: set[str] = set()

    def visit(name: str) -> None:
        if name in resolved:
            return
        if name in visiting:
            raise ValueError(f"cycle detected in loop.yaml at stage '{name}'")
        visiting.add(name)
        for dep in by_name[name].get("depends_on", []):
            if dep not in by_name:
                raise ValueError(f"stage '{name}' depends on unknown stage '{dep}'")
            visit(dep)
        visiting.discard(name)
        resolved.append(name)

    for s in stages:
        visit(s["name"])
    return [by_name[n] for n in resolved]


def load_spec(spec_path: Path) -> dict[str, Any]:
    return yaml.safe_load(spec_path.read_text())


def _init_manifest(ctx: Context, order: list[str], real_stages: set[str]) -> dict[str, Any]:
    return {
        "run_id": ctx.run_id,
        "task": ctx.task,
        "task_label": ctx.task_label,
        "mode": ctx.mode,
        "iteration": ctx.iteration,
        "order": order,
        "stages": {name: "pending" for name in order},
        "real_stages": sorted(real_stages),
        "timings": {},
        "history": [],
        "created": _now(),
        "updated": _now(),
        "next": None,
    }


def run_loop(
    task: str,
    mode: str = "mock",
    iterations: int = 1,
    spec_path: Path | None = None,
    runs_dir: Path | None = None,
    real_stages: set[str] | None = None,
    livestream: bool = False,
    num_envs: int | None = None,
    max_iterations: int | None = None,
    dr_scale: float | None = None,
    capture_source: str | None = None,
    generation_num_trials: int | None = None,
) -> Path:
    base_mode = mode
    real_stages = real_stages or set()
    spec = load_spec(spec_path or REPO_ROOT / "loop.yaml")
    tasks = spec.get("tasks", {})
    if task not in tasks:
        raise SystemExit(f"unknown task '{task}'. known: {', '.join(tasks) or '(none)'}")
    ordered = _topo_order(spec["stages"])
    order_names = [s["name"] for s in ordered]

    run_id = f"{task}-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = (runs_dir or REPO_ROOT / "runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = Context(
        run_dir=run_dir,
        run_id=run_id,
        task=task,
        task_cfg=tasks[task],
        mode=mode,
        params={
            "dr_scale": dr_scale if dr_scale is not None else 0.2,
            "max_iterations": max_iterations if max_iterations is not None else 150,
            "num_envs": num_envs,
            "livestream": livestream,
            "capture_source": capture_source or "dataset",
            "generation_num_trials": generation_num_trials,
        },
    )
    manifest = _init_manifest(ctx, order_names, real_stages)
    manifest["livestream"] = livestream
    manifest["config"] = {
        "num_envs": ctx.params["num_envs"] or tasks[task].get("num_envs"),
        "max_iterations": ctx.params["max_iterations"],
        "dr_scale": ctx.params["dr_scale"],
        "capture_source": ctx.params.get("capture_source"),
        "generation_num_trials": ctx.params.get("generation_num_trials"),
    }
    store.write_manifest(run_dir, manifest)

    for iteration in range(1, iterations + 1):
        ctx.iteration = iteration
        ctx.prior = {}
        manifest["iteration"] = iteration
        manifest["stages"] = {name: "pending" for name in order_names}
        ctx.log(f"\n=== iteration {iteration}  (task={task}, mode={mode}) ===")

        for spec_stage in ordered:
            name = spec_stage["name"]
            index = STAGE_INDEX.get(name, len(ctx.prior) + 1)
            ctx.mode = "real" if (base_mode == "real" or name in real_stages) else "mock"
            started = _now()
            manifest["stages"][name] = "running"
            manifest.setdefault("timings", {})[name] = {"started": started}
            manifest["updated"] = started
            store.write_manifest(run_dir, manifest)

            module = importlib.import_module(spec_stage["module"])
            partial = module.run(ctx)
            ended = _now()

            report = {
                "stage": name,
                "index": index,
                "run_id": run_id,
                "iteration": iteration,
                "task": task,
                "task_label": ctx.task_label,
                "mode": ctx.mode,
                "started": started,
                "ended": ended,
                "resources": spec_stage.get("resources", {}),
                "inputs": spec_stage.get("inputs", []),
                "outputs": spec_stage.get("outputs", []),
                **partial,
            }
            store.write_report(run_dir, index, name, report)
            ctx.prior[name] = report
            manifest["stages"][name] = report.get("status", "done")
            manifest["timings"].setdefault(name, {})["ended"] = ended
            manifest["updated"] = ended
            store.write_manifest(run_dir, manifest)
            ctx.log(f"  [{index}] {name:9s} {report.get('status',''):9s} {report.get('summary','')}")

        deploy = ctx.prior.get("deploy", {})
        nxt = deploy.get("next")
        manifest["next"] = nxt
        manifest["history"].append(
            {
                "iteration": iteration,
                "train_reward": ctx.prior.get("train", {}).get("metrics", {}).get("final_reward"),
                "success_rate": ctx.prior.get("validate", {}).get("metrics", {}).get("success_rate"),
                "eval_reward": ctx.prior.get("validate", {}).get("metrics", {}).get("eval_reward"),
                "latency_p50_ms": ctx.prior.get("deploy", {}).get("metrics", {}).get("latency_p50_ms"),
            }
        )
        store.write_manifest(run_dir, manifest)

        if nxt and iteration < iterations:
            for k, v in (nxt.get("params") or {}).items():
                if isinstance(v, (int, float)) and isinstance(ctx.params.get(k), (int, float)):
                    ctx.params[k] = round(ctx.params[k] + v, 4)
                else:
                    ctx.params[k] = v
            ctx.log(f"  return belt -> next iteration params: {ctx.params}")

    ctx.log(f"\nrun complete: {run_dir}")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the robot training loop.")
    ap.add_argument("--task", default="cartpole", help="task preset from loop.yaml")
    ap.add_argument("--mode", default="mock", choices=["mock", "real"])
    ap.add_argument("--iterations", type=int, default=1)
    ap.add_argument("--real-stages", default="",
                    help="comma-separated stages to run in real mode even if --mode is mock (e.g. simulate,train)")
    ap.add_argument("--livestream", action="store_true",
                    help="launch the sim with WebRTC livestream (live view) instead of pure headless")
    ap.add_argument("--num-envs", type=int, default=None, help="override the task's parallel env count")
    ap.add_argument("--max-iterations", type=int, default=None, help="training iterations for the train stage")
    ap.add_argument("--dr-scale", type=float, default=None, help="domain-randomization scale")
    ap.add_argument("--capture-source", default=None, choices=["dataset", "download"],
                    help="imitation seed demos: existing dataset.hdf5 or download the pre-recorded set")
    ap.add_argument("--generation-num-trials", type=int, default=None, help="Mimic demos to generate")
    ap.add_argument("--spec", type=Path, default=None)
    ap.add_argument("--runs-dir", type=Path, default=None)
    args = ap.parse_args()
    real_stages = {s.strip() for s in args.real_stages.split(",") if s.strip()}
    run_loop(args.task, args.mode, args.iterations, args.spec, args.runs_dir, real_stages,
             args.livestream, args.num_envs, args.max_iterations, args.dr_scale,
             args.capture_source, args.generation_num_trials)


if __name__ == "__main__":
    main()
