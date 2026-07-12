"""Helper for invoking Isaac Lab from a stage's real-mode implementation.

The orchestrator shells out to Isaac Lab's launcher (its own Python env) rather
than importing it in-process, keeping the runner independent of the simulator.
Set ISAACLAB_PATH if Isaac Lab is not at ~/IsaacLab.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path


def isaaclab_root() -> Path:
    return Path(os.environ.get("ISAACLAB_PATH", Path.home() / "IsaacLab"))


def count_hdf5_demos(path) -> int | None:
    """Count demos in a robomimic HDF5 (the 'data' group). Best-effort."""
    try:
        import h5py
        with h5py.File(str(path), "r") as f:
            return len(f["data"].keys()) if "data" in f else None
    except Exception:
        return None


def display_args(livestream: bool) -> list[str]:
    """Headless in the background, or WebRTC livestream for a live view.

    Livestream mode 1 targets public networks (connecting from a browser over
    the internet to the host's public IP). The WebRTC browser client is served
    on :8211; media needs TCP 49100 + UDP 47998 open. Set PUBLIC_IP (see
    run_isaaclab) to the host's public IP.
    """
    return ["--livestream", "1"] if livestream else ["--headless"]


def run_isaaclab(
    script: str,
    args: list[str],
    log_path: Path | None = None,
    timeout: float | None = None,
) -> tuple[int, str]:
    """Run `isaaclab.sh -p <script> <args...>` from the Isaac Lab root.

    Returns (returncode, combined output). returncode 124 means it hit the
    timeout (used to bound scripts like play.py that otherwise run forever).
    Requires the env_isaaclab conda environment to be active. If PUBLIC_IP or
    STREAM_HOST is set, it is passed through so remote WebRTC livestream works.
    """
    root = isaaclab_root()
    cmd = [str(root / "isaaclab.sh"), "-p", script, *args]
    env = os.environ.copy()
    public_ip = os.environ.get("PUBLIC_IP") or os.environ.get("STREAM_HOST")
    if public_ip:
        env["PUBLIC_IP"] = public_ip
    try:
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True,
                              timeout=timeout, env=env)
        rc, out = proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or "")
    except subprocess.TimeoutExpired as e:
        rc = 124
        out = (e.stdout or "") + "\n" + (e.stderr or "") if isinstance(e.stdout, str) else "(timed out)"
    if log_path is not None:
        Path(log_path).write_text(out)
    return rc, out
