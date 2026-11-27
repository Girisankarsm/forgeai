#!/usr/bin/env bash
set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "============================================================"
echo "  FORGE/AI // AGENT FOUNDRY - SINGLE COMMAND LAUNCHER"
echo "============================================================"

# Trap SIGINT and SIGTERM to kill background children on exit
cleanup() {
    echo ""
    echo "[!] Shutting down ForgeAI services..."
    kill $(jobs -p) 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

# 1. Check Python virtual environment
if [ ! -d ".venv" ]; then
    echo "[1/4] Creating virtual environment (.venv)..."
    python3.11 -m venv .venv || python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -e ".[dev]"
else
    echo "[1/4] Python virtual environment ready."
fi

# 2. Check frontend dependencies
if [ ! -d "web/node_modules" ]; then
    echo "[2/4] Installing web dependencies..."
    (cd web && npm install)
else
    echo "[2/4] Web dependencies ready."
fi

# 3. Start Backend API
echo "[3/4] Starting FastAPI backend on http://localhost:8000 ..."
.venv/bin/uvicorn forgeai.api.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

# Wait for API to come online
echo "Waiting for API to bind..."
for i in {1..30}; do
    if curl -s http://localhost:8000/api/health >/dev/null 2>&1 || curl -s http://localhost:8000/ >/dev/null 2>&1; then
        echo "API online!"
        break
    fi
    sleep 0.5
done

# 4. Start Foundry Frontend (Vite)
echo "[4/4] Starting Foundry Web UI on http://localhost:5173 ..."
(cd web && npm run dev) &
WEB_PID=$!

echo ""
echo "============================================================"
echo "  FORGE/AI IS RUNNING:"
echo "  - Foundry Web UI : http://localhost:5173"
echo "  - Backend API    : http://localhost:8000"
echo "  - API Docs       : http://localhost:8000/docs"
echo "============================================================"
echo "Press Ctrl+C to stop all services."
echo ""

# Keep process alive
wait
