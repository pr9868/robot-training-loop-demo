"""The five loop stages: capture, simulate, train, validate, deploy.

Each module exposes ``run(ctx)`` and dispatches to ``run_mock`` (offline,
no GPU) or ``run_real`` (GPU simulator / trainer). The mock path documents the
report shape each stage produces; the real path is where a GPU backend wires in.
"""
