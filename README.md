# robot-training-loop-demo

A minimal, orchestrated **robot training loop** that runs end to end on a single GPU. One task flows through five stages — **Capture → Simulate & Synthesize → Train → Validate → Deploy** — each stage writes a small JSON report, a lightweight runner executes them in dependency order from a declarative `loop.yaml`, and a browser dashboard shows the run. The final stage writes a `next_run` hint that feeds the next iteration.

Supports both reinforcement-learning tasks (e.g. Cartpole, via rsl_rl PPO) and imitation-learning tasks (e.g. Franka cube-stack, via Isaac Lab Mimic + robomimic behavior cloning).

> This repository is the reference implementation. The companion series covers the [five-stage mental model](https://roughcut.dev/writing/a-robot-training-center-is-one-loop/), the [build and measured runs](https://roughcut.dev/projects/testing-the-robot-training-loop/), and [what changed between reinforcement and imitation learning](https://roughcut.dev/projects/what-the-robot-training-loop-taught-me/).

## Experience at a glance

The dashboard is both the launch surface and the run record. During a run, the five stage cards make the handoff visible without reading a terminal:

![Cartpole training in progress: Capture is skipped, Simulate is complete, Train is running, and Validate and Deploy are pending](docs/media/snapshots/cartpole-running-stage.png)

After completion, the same contract exposes two very different execution shapes. Cartpole learns by reinforcement inside the simulator, so nearly all of its three-minute run lands in Train:

![Completed Cartpole dashboard with configuration, stage timing, reward, validation, and deployment evidence](docs/media/snapshots/cartpole-complete-dashboard.png)

Franka learns by imitation. Its expanded stage cards show the handoff from 10 seed demonstrations to 1,000 Mimic-generated demonstrations, offline behavior-cloning training, and a 72% result over 50 simulated evaluation episodes:

![Completed Franka imitation-learning run with expanded Capture, Simulate, Train, and Validate evidence](docs/media/snapshots/franka-stage-details.png)

A [sample run report (PDF)](docs/media/reports/franka_stack-20260711-214634__report.pdf), example rollout clips, full auto-captured screenshots, and a media provenance note are under [`docs/media/`](./docs/media/).

## Modes

- **mock** — the whole loop runs on a laptop with no GPU and no simulator, emitting realistic stage reports. Use it to run the orchestrator and dashboard offline.
- **real** — the same loop with the stages backed by a GPU simulator and RL/imitation training (Isaac Sim + Isaac Lab).

## Prerequisites

**Mock mode:** Python 3.9+ and the packages in `requirements.txt`. No GPU.

**Real mode** (confirmed working versions):

| Component | Version |
|---|---|
| OS | Ubuntu 22.04 |
| GPU | NVIDIA (tested on L40S, 48 GB) |
| Python | 3.12 |
| Isaac Sim | 6.0.1.0 |
| Isaac Lab | `release/3.0.0-beta2` |
| PyTorch | 2.10.0 + cu128 |

> Isaac Lab `main` targets Isaac Sim 5.1; use the `release/3.0.0-beta2` branch with Isaac Sim 6.

## Quick start (mock, no GPU)

```bash
pip install -r requirements.txt

# run one full loop pass on the smoke-test task
python -m orchestrator.runner --task cartpole --mode mock

# run a task for multiple iterations (return belt feeds the next pass)
python -m orchestrator.runner --task franka_stack --mode mock --iterations 2

# open the dashboard (serves the runs/ folder)
python -m server.server
# then open http://localhost:8080/
```

## Real mode

Real mode runs the stages against Isaac Sim / Isaac Lab on a GPU host. Each stage module exposes a `run_real(ctx)` hook (the mock path `run_mock(ctx)` shows the report shape each must produce). Start the server from inside the Isaac Lab Python environment so its spawned subprocess inherits it, then launch runs from the dashboard.

`tools/capture_rollout.py` records an offscreen MP4 of a trained imitation policy's rollouts (robomimic's `play.py` has no native `--video`).

## Layout

```
loop.yaml            # the five-stage DAG (tasks + dependencies + inputs/outputs)
orchestrator/        # the lightweight runner + content-addressable artifact store
stages/              # capture, simulate, train, validate, deploy (mock + real hooks)
dashboard/           # browser SPA that reads runs/<id>/*.json
server/              # stdlib HTTP server: static dashboard + /api/runs + POST /api/run
tools/               # capture_rollout.py (offscreen rollout recorder)
scripts/             # helper scripts
runs/                # per-run state and reports (git-ignored)
```

## Stage report contract

Every stage writes one JSON report into `runs/<run_id>/` with a shared envelope (`stage`, `status`, `metrics`, `artifacts`, and — for deploy — `next`). The `loop.json` manifest tracks the task, the current iteration, and the stage-status map. That contract is the only coupling between stages and the dashboard, so either can be developed independently.

## Design notes

- Decoupled stages over a shared artifact store; no stage imports another.
- The loop is a declarative `loop.yaml` DAG interpreted by a small runner.
- Content-addressable artifacts (stored by hash, referenced from reports).
- The return belt is a file: `deploy` writes `next_run`; the runner starts the next iteration from it.

## License

MIT — see [LICENSE](./LICENSE).
