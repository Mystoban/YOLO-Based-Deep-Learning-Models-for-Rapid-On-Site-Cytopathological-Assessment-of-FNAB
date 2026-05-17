#!/usr/bin/env bash
# One-time setup for Thesis web app (Linux / macOS)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo ""
echo "=== Thesis setup ==="

command -v python3 >/dev/null || { echo "python3 not found"; exit 1; }
command -v npm >/dev/null || { echo "npm not found"; exit 1; }
command -v git >/dev/null || { echo "git not found"; exit 1; }

PY=python3
if ! $PY -c "import sys; exit(0 if sys.version_info >= (3, 10) else 1)"; then
  echo "Python 3.10+ required"
  exit 1
fi

$PY scripts/ensure_yolov5.py

CLUSTER="$ROOT/yolov5/finetuned_checkpoints/yolov5m_cluster.onnx"
CELL="$ROOT/yolov5/finetuned_checkpoints/yolov5m_cell.onnx"
if [[ ! -f "$CLUSTER" || ! -f "$CELL" ]]; then
  echo ""
  echo "WARNING: ONNX weights missing."
  echo "  Place yolov5m_cluster.onnx and yolov5m_cell.onnx in yolov5/finetuned_checkpoints/"
fi

if [[ ! -d "$ROOT/.venv" ]]; then
  echo ""
  echo "Creating Python virtual environment..."
  $PY -m venv .venv
fi

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

echo ""
echo "Installing Python dependencies (this may take several minutes)..."
pip install --upgrade pip
pip install -r requirements.txt
pip install -r yolov5/requirements.txt

echo ""
echo "Installing frontend dependencies..."
(cd frontend && npm install)

echo ""
echo "Running environment check..."
python scripts/check_environment.py
CODE=$?

echo ""
if [[ $CODE -eq 0 ]]; then
  echo "Setup complete. Start the app with:"
  echo "  ./scripts/start.sh"
else
  echo "Setup finished with warnings — fix failed checks above."
fi
exit $CODE
