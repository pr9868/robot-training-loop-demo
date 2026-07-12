# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""Play a trained robomimic BC policy and record an OFFSCREEN mp4 of the rollouts.

This is a thin variant of Isaac Lab's robomimic play.py. It keeps the exact env
setup, policy loading, and rollout loop, but:
  * forces --enable_cameras and --headless,
  * creates the env with render_mode="rgb_array",
  * wraps it in gymnasium RecordVideo so frames are written to disk as an mp4.

No livestream, no display, no resolution handshake — a real video file lands in
--video_dir. Run it the same way as play.py, e.g.:

  cd ~/IsaacLab
  ./isaaclab.sh -p ~/robot-training-loop-demo/tools/capture_rollout.py \
    --task Isaac-Stack-Cube-Franka-IK-Rel-v0 --num_rollouts 10 \
    --checkpoint <path-to>/model_epoch_2000.pth --horizon 400 \
    --video_dir ~/robot-training-loop-demo/rollout_videos
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Record a robomimic policy rollout to mp4.")
parser.add_argument("--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--checkpoint", type=str, default=None, help="Pytorch model checkpoint to load.")
parser.add_argument("--horizon", type=int, default=400, help="Step horizon of each rollout.")
parser.add_argument("--num_rollouts", type=int, default=10, help="Number of rollouts.")
parser.add_argument("--seed", type=int, default=101, help="Random seed.")
parser.add_argument("--norm_factor_min", type=float, default=None, help="Optional: min normalization factor.")
parser.add_argument("--norm_factor_max", type=float, default=None, help="Optional: max normalization factor.")
parser.add_argument("--video_dir", type=str, default="rollout_videos", help="Where to write the mp4.")

# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Offscreen recording needs cameras on and no window.
args_cli.enable_cameras = True
args_cli.headless = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import copy
import os
import random

import gymnasium as gym
import numpy as np
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils
import torch

from isaaclab_tasks.utils import parse_env_cfg


def rollout(policy, env, raw, success_term, horizon, device):
    """Single rollout. `env` is the RecordVideo-wrapped env (step through it so
    frames are captured); `raw` is env.unwrapped (for cfg / success / spaces)."""
    policy.start_episode()
    obs_dict, _ = env.reset()
    traj = dict(actions=[], obs=[], next_obs=[])

    for i in range(horizon):
        # Prepare observations
        obs = copy.deepcopy(obs_dict["policy"])
        for ob in obs:
            obs[ob] = torch.squeeze(obs[ob])

        # Image observations, if any
        if hasattr(raw.cfg, "image_obs_list"):
            for image_name in raw.cfg.image_obs_list:
                if image_name in obs_dict["policy"].keys():
                    image = torch.squeeze(obs_dict["policy"][image_name])
                    image = image.permute(2, 0, 1).clone().float()
                    image = image / 255.0
                    image = image.clip(0.0, 1.0)
                    obs[image_name] = image

        traj["obs"].append(obs)

        # Compute actions
        actions = policy(obs)

        # Unnormalize actions
        if args_cli.norm_factor_min is not None and args_cli.norm_factor_max is not None:
            actions = ((actions + 1) * (args_cli.norm_factor_max - args_cli.norm_factor_min)) / 2 + args_cli.norm_factor_min

        actions = torch.from_numpy(actions).to(device=device).view(1, raw.action_space.shape[1])

        # Apply actions (through the wrapped env so RecordVideo grabs a frame)
        obs_dict, _, terminated, truncated, _ = env.step(actions)
        obs = obs_dict["policy"]

        traj["actions"].append(actions.tolist())
        traj["next_obs"].append(obs)

        if bool(success_term.func(raw, **success_term.params)[0]):
            return True, traj
        elif terminated or truncated:
            return False, traj

    return False, traj


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1, use_fabric=not args_cli.disable_fabric)

    # dictionary obs mode for robomimic
    env_cfg.observations.policy.concatenate_terms = False
    env_cfg.terminations.time_out = None
    env_cfg.recorders = None
    success_term = env_cfg.terminations.success
    env_cfg.terminations.success = None

    # Create the env with rgb_array render, then wrap with RecordVideo.
    video_dir = os.path.abspath(args_cli.video_dir)
    os.makedirs(video_dir, exist_ok=True)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array")
    video_kwargs = {
        "video_folder": video_dir,
        "step_trigger": lambda step: step == 0,          # start at first step
        "video_length": args_cli.num_rollouts * args_cli.horizon,  # upper bound; close() flushes the rest
        "disable_logger": True,
        "name_prefix": "franka_rollout",
    }
    env = gym.wrappers.RecordVideo(env, **video_kwargs)
    raw = env.unwrapped

    torch.manual_seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    random.seed(args_cli.seed)
    raw.seed(args_cli.seed)

    device = TorchUtils.get_torch_device(try_to_use_cuda=True)

    with torch.inference_mode():
        results = []
        for trial in range(args_cli.num_rollouts):
            print(f"[INFO] Starting trial {trial}")
            policy, _ = FileUtils.policy_from_checkpoint(ckpt_path=args_cli.checkpoint, device=device)
            terminated, traj = rollout(policy, env, raw, success_term, args_cli.horizon, device)
            results.append(terminated)
            print(f"[INFO] Trial {trial}: {terminated}\n")

    print(f"\nSuccessful trials: {results.count(True)}, out of {len(results)} trials")
    print(f"Success rate: {results.count(True) / len(results)}")
    print(f"Trial Results: {results}\n")

    env.close()
    print(f"[INFO] Video(s) written to: {video_dir}")


if __name__ == "__main__":
    main()
    simulation_app.close()
