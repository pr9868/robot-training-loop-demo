"""Tiny HTTP server for the loop dashboard — standard library only.

Routes:
    GET  /                     -> dashboard/index.html
    GET  /app.js, /styles.css  -> dashboard assets
    GET  /api/runs             -> list of runs (newest first)
    GET  /api/runs/<id>        -> manifest + all stage reports, aggregated
    GET  /runs/<id>/<path>     -> raw artifact/report files
    POST /api/run              -> start a loop run {task, mode, iterations}

Usage:  python -m server.server   (then open http://localhost:8080/)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

REPO_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = REPO_ROOT / "dashboard"
RUNS = REPO_ROOT / "runs"
PORT = 8080


def _total_seconds(timings: dict) -> float | None:
    import datetime as dt
    ts = [v for v in (timings or {}).values() if v.get("started") and v.get("ended")]
    if not ts:
        return None
    starts = [dt.datetime.fromisoformat(v["started"]) for v in ts]
    ends = [dt.datetime.fromisoformat(v["ended"]) for v in ts]
    return (max(ends) - min(starts)).total_seconds()


def _runs_list() -> list[dict]:
    if not RUNS.exists():
        return []
    out = []
    # Sort newest-first by the timestamp in the run id (task-YYYYMMDD-HHMMSS),
    # not the whole name — otherwise runs group alphabetically by task.
    def _ts(d):
        parts = d.name.rsplit("-", 2)
        return "-".join(parts[-2:]) if len(parts) == 3 else d.name
    for d in sorted(RUNS.iterdir(), key=_ts, reverse=True):
        manifest = d / "loop.json"
        if d.is_dir() and manifest.exists():
            try:
                m = json.loads(manifest.read_text())
            except json.JSONDecodeError:
                continue
            hist = (m.get("history") or [{}])[-1]
            out.append(
                {
                    "run_id": m.get("run_id", d.name),
                    "task": m.get("task"),
                    "iteration": m.get("iteration"),
                    "updated": m.get("updated"),
                    "real": bool(m.get("real_stages")),
                    "reward": hist.get("train_reward"),
                    "eval": hist.get("eval_reward") if hist.get("eval_reward") is not None else hist.get("success_rate"),
                    "latency_p50_ms": hist.get("latency_p50_ms"),
                    "total_s": _total_seconds(m.get("timings")),
                }
            )
    return out


def _tasks() -> list[dict]:
    try:
        from orchestrator.runner import load_spec
        spec = load_spec(REPO_ROOT / "loop.yaml")
        return [{"key": k, "label": v.get("label", k), "kind": v.get("kind", "rl")}
                for k, v in (spec.get("tasks") or {}).items()]
    except Exception:
        return []


def _run_detail(run_id: str) -> dict | None:
    d = RUNS / run_id
    manifest = d / "loop.json"
    if not manifest.exists():
        return None
    m = json.loads(manifest.read_text())
    reports = []
    for f in sorted(d.glob("[0-9][0-9]_*.json")):
        try:
            reports.append(json.loads(f.read_text()))
        except json.JSONDecodeError:
            pass
    m["reports"] = reports
    return m


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            return self._file(DASHBOARD / "index.html", "text/html")
        if path in ("/app.js", "/styles.css"):
            ctype = "text/javascript" if path.endswith(".js") else "text/css"
            return self._file(DASHBOARD / path.lstrip("/"), ctype)
        if path.endswith((".png", ".jpg", ".jpeg", ".svg")):
            ctype = ("image/svg+xml" if path.endswith(".svg")
                     else "image/jpeg" if path.endswith((".jpg", ".jpeg")) else "image/png")
            return self._file(DASHBOARD / os.path.basename(path), ctype)
        if path == "/api/config":
            return self._json(200, {"stream_host": os.environ.get("STREAM_HOST", ""), "live_port": 8211})
        if path == "/api/tasks":
            return self._json(200, _tasks())
        if path == "/api/runs":
            return self._json(200, _runs_list())
        if path.startswith("/api/runs/"):
            detail = _run_detail(path[len("/api/runs/"):])
            return self._json(200, detail) if detail else self._json(404, {"error": "not found"})
        if path.startswith("/runs/"):
            return self._file(REPO_ROOT / path.lstrip("/"), "application/octet-stream")
        if path == "/api/artifact":
            q = parse_qs(urlparse(self.path).query)
            p = (q.get("path") or [""])[0]
            name = (q.get("name") or [None])[0]
            dl = (q.get("dl") or ["0"])[0] == "1"
            return self._serve_artifact(p, name, dl)
        self._json(404, {"error": "not found"})

    def _serve_artifact(self, p: str, name: str | None = None, dl: bool = False) -> None:
        if not p:
            return self._json(400, {"error": "no path"})
        rp = os.path.realpath(p)
        isaaclab = os.environ.get("ISAACLAB_PATH", os.path.expanduser("~/IsaacLab"))
        allowed = [os.path.realpath(str(RUNS)), os.path.realpath(isaaclab)]
        if not any(rp == a or rp.startswith(a + os.sep) for a in allowed):
            return self._json(403, {"error": "forbidden"})
        if not os.path.isfile(rp):
            return self._json(404, {"error": "not found"})
        ext = rp.rsplit(".", 1)[-1].lower()
        ctype = {"mp4": "video/mp4", "json": "application/json"}.get(ext, "application/octet-stream")
        fname = os.path.basename(name) if name else os.path.basename(rp)
        data = open(rp, "rb").read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'{"attachment" if dl else "inline"}; filename="{fname}"')
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/run":
            return self._json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        cmd = [
            sys.executable, "-m", "orchestrator.runner",
            "--task", str(body.get("task", "cartpole")),
            "--mode", str(body.get("mode", "mock")),
            "--iterations", str(int(body.get("iterations", 1))),
        ]
        real_stages = str(body.get("real_stages", "")).strip()
        if real_stages:
            cmd += ["--real-stages", real_stages]
        if body.get("livestream"):
            cmd.append("--livestream")
        for key, flag in (("num_envs", "--num-envs"), ("max_iterations", "--max-iterations"),
                          ("dr_scale", "--dr-scale"), ("capture_source", "--capture-source"),
                          ("generation_num_trials", "--generation-num-trials")):
            val = body.get(key)
            if val not in (None, ""):
                cmd += [flag, str(val)]
        subprocess.Popen(cmd, cwd=REPO_ROOT)
        self._json(202, {"status": "started", "cmd": " ".join(cmd)})

    def _file(self, p: Path, ctype: str) -> None:
        if not p.exists() or not p.is_file():
            return self._json(404, {"error": f"{p.name} not found"})
        self._send(200, p.read_bytes(), ctype)

    def log_message(self, *args) -> None:  # quiet
        pass


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    print(f"dashboard: http://localhost:{PORT}/")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
