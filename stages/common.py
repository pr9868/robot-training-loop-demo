"""Shared helpers for stage modules."""
from __future__ import annotations

from typing import Any, Callable


def dispatch(ctx, run_mock: Callable, run_real: Callable) -> dict[str, Any]:
    """Route a stage to its mock or real implementation based on ctx.mode."""
    if ctx.mode == "real":
        return run_real(ctx)
    return run_mock(ctx)


def not_implemented(stage: str, detail: str) -> dict[str, Any]:
    """Uniform placeholder for real-mode stages not yet wired to a GPU backend."""
    raise NotImplementedError(
        f"[{stage}] real mode not implemented yet. {detail}\n"
        f"Wire the GPU backend in stages/{stage}.py:run_real() and run on a GPU box."
    )


def improve(base: float, step: float, iteration: int, cap: float) -> float:
    """A gently improving curve across iterations, for the mock flywheel."""
    return round(min(cap, base + step * (iteration - 1)), 4)
