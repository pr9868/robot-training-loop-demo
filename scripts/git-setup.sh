#!/usr/bin/env bash
# One-time: initialize this folder as its own git repo and connect it to a
# remote. Run from the project root. Edit REMOTE to your repository URL.
set -euo pipefail
cd "$(dirname "$0")/.."

REMOTE="${1:-git@github.com:USER/robot-training-loop-demo.git}"

git init
git add .
git commit -m "Initial commit: orchestrated robot training loop (mock mode)"
git branch -M main
git remote add origin "$REMOTE"
echo "Remote set to $REMOTE. Push with:  git push -u origin main"
