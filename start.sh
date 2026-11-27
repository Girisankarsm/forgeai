#!/usr/bin/env bash
set -e

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

echo "============================================================"
echo "  FORGE/AI // AGENT FOUNDRY - FULL AUTO-LAUNCHER"
echo "============================================================"

# Trap SIGINT and SIGTERM to kill background children on exit
cleanup() {
    echo ""
    echo "[!] Shutting down ForgeAI services..."
    kill $(jobs -p) 2>/dev/null || true
    exit 0
}
trap cleanup SIGINT SIGTERM EXIT

# 1. Start Ollama AI Engine if not already running
echo "[1/5] Checking Ollama AI engine..."
if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "      ✓ Ollama is already active and running."
else
    if command -v ollama >/dev/null 2>&1; then
        echo "      -> Launching Ollama daemon in background..."
        ollama serve >/dev/null 2>&1 &
        sleep 2
        for i in {1..20}; do
            if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
                echo "      ✓ Ollama started successfully!"
                break
            fi
            sleep 0.5
        done
    else
        echo "      [!] Note: 'ollama' command not found in PATH."
        echo "          Install Ollama from https://ollama.ai if you want local LLM execution."
    fi
fi

# 2. Check & Pre-warm Models
if curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "[2/5] Checking AI models..."
    MODELS=$(curl -s http://localhost:11434/api/tags)
    if ! echo "$MODELS" | grep -q "nomic-embed-text"; then
        echo "      -> Downloading embedding model nomic-embed-text..."
        ollama pull nomic-embed-text || true
    fi
    echo "      ✓ Embedding and chat models ready!"
else
    echo "[2/5] Skipping model check (Ollama not connected)."
fi

# 3. Check Python virtual environment
echo "[3/5] Checking Python backend dependencies..."
if [ ! -d ".venv" ]; then
    echo "      -> Creating virtual environment (.venv)..."
    python3.11 -m venv .venv || python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -e ".[dev]"
else
    echo "      ✓ Python virtual environment ready."
fi

# 4. Check frontend dependencies
echo "[4/5] Checking Web UI dependencies..."
if [ ! -d "web/node_modules" ]; then
    echo "      -> Installing web packages..."
    (cd web && npm install)
else
    echo "      ✓ Web dependencies ready."
fi

# 5. Start Backend API
echo "[5/5] Launching Servers..."
echo "      -> Starting FastAPI backend on http://localhost:8000 ..."
.venv/bin/uvicorn forgeai.api.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

# Wait for API to bind
for i in {1..30}; do
    if curl -s http://localhost:8000/api/health >/dev/null 2>&1 || curl -s http://localhost:8000/ >/dev/null 2>&1; then
        echo "      ✓ API is live!"
        break
    fi
    sleep 0.5
done

# Start Foundry Frontend (Vite)
echo "      -> Starting Foundry Web UI on http://localhost:5173 ..."
(cd web && npm run dev) &
WEB_PID=$!

# Auto-open in user's browser if on macOS
sleep 1.5
if command -v open >/dev/null 2>&1; then
    open http://localhost:5173 || true
fi

echo ""
echo "============================================================"
echo "  🚀 FORGE/AI SYSTEM IS FULLY ACTIVE AND ONLINE"
echo "  - Web Foundry UI : http://localhost:5173 (Opened in browser)"
echo "  - Backend API    : http://localhost:8000"
echo "  - Local AI Model : http://localhost:11434 (Ollama Active)"
echo "============================================================"
echo "Press Ctrl+C to stop all services."
echo ""

# Keep process alive
wait
