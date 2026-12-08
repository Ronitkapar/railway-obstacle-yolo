#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# One-Command GPU Runner — Railway Track Obstacle Detection (Phase 1 Baseline)
# =============================================================================
# Usage:
#   chmod +x run.sh
#   ./run.sh                    # Full pipeline: setup -> prepare -> train -> eval -> export
#   ./run.sh --skip-prepare     # Reuse already prepared dataset
#   ./run.sh --dry-run          # Verify GPU, dependencies, and config without training

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "========================================================================"
echo " Railway Track Obstacle Detection — Phase 1 YOLO11 GPU Pipeline"
echo "========================================================================"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 is not installed or not in PATH."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[SETUP] Creating Python virtual environment (.venv)..."
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "[SETUP] Upgrading pip and installing dependencies from requirements.txt..."
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt

echo "[CHECK] Verifying NVIDIA GPU availability..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
else
  echo "[WARN] nvidia-smi not found. If running on a GPU machine, verify NVIDIA drivers."
fi

echo "[RUN] Launching end-to-end pipeline..."
python run_pipeline.py "$@"
