"""Lightweight, single-node orchestrator for the robot training loop.

Interprets a declarative `loop.yaml` DAG, runs stages in dependency order,
stores artifacts content-addressably, and closes the loop via a `next_run`
hint written by the final stage. Mirrors the integration model of production
Physical-AI orchestrators so the same loop lifts to a cluster unchanged.
"""
