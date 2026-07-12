#!/usr/bin/env bash
# Run the loop locally in mock mode, then start the dashboard.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pip install -q -r requirements.txt

echo "== cartpole smoke test (1 iteration) =="
python -m orchestrator.runner --task cartpole --mode mock

echo "== franka manipulation (2 iterations, watch the flywheel) =="
python -m orchestrator.runner --task franka --mode mock --iterations 2

echo
echo "starting dashboard on http://localhost:8080/  (Ctrl-C to stop)"
python -m server.server
