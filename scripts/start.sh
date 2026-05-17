#!/usr/bin/env bash
# Start backend + frontend dev servers (Linux / macOS)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ ! -f "$ROOT/.venv/bin/python" ]]; then
  echo "Virtual environment not found. Run: ./scripts/setup.sh"
  exit 1
fi

if [[ ! -d "$ROOT/frontend/node_modules" ]]; then
  echo "Frontend not installed. Run: ./scripts/setup.sh"
  exit 1
fi

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"

echo "Starting Thesis app..."
echo "  Backend:  http://127.0.0.1:5000"
echo "  Frontend: http://localhost:5173"
echo "Press Ctrl+C to stop both."
echo ""

trap 'kill 0' EXIT INT TERM

cd "$ROOT" && python run.py &
sleep 2
cd "$ROOT/frontend" && npm run dev &
wait
