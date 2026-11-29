#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

API_PID=""
WEB_PID=""
OLLAMA_PID=""

cleanup() {
    echo ""
    echo "[!] Shutting down ForgeAI services..."
    for pid in "$WEB_PID" "$API_PID" "$OLLAMA_PID"; do
        if [ -n "$pid" ]; then
            kill "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup SIGINT SIGTERM EXIT

echo "[1/4] Checking Python backend dependencies..."
if [ ! -d ".venv" ]; then
    python3.11 -m venv .venv || python3 -m venv .venv
    .venv/bin/pip install --upgrade pip
    .venv/bin/pip install -e ".[dev]"
fi

echo "[2/4] Checking frontend dependencies..."
if [ ! -d "web/node_modules" ]; then
    (cd web && npm install)
fi

setting() {
    .venv/bin/python -c \
        'import sys; from forgeai.settings import get_settings; print(getattr(get_settings(), sys.argv[1]))' \
        "$1"
}

OLLAMA_BASE_URL="$(setting ollama_base_url)"
EMBED_MODEL="$(setting embed_model)"
API_HOST="$(setting api_host)"
API_PORT="$(setting api_port)"
WEB_HOST="$(setting web_host)"
WEB_BASE_URL="$(setting web_base_url)"
WEB_PORT="$(setting web_port)"

echo "[3/4] Checking Ollama..."
if ! curl --fail --silent "$OLLAMA_BASE_URL/api/tags" >/dev/null 2>&1; then
    if ! command -v ollama >/dev/null 2>&1; then
        echo "[!] Ollama is unavailable. Install it or set OLLAMA_BASE_URL."
        exit 1
    fi
    ollama serve >/dev/null 2>&1 &
    OLLAMA_PID=$!
    for _ in {1..20}; do
        if curl --fail --silent "$OLLAMA_BASE_URL/api/tags" >/dev/null 2>&1; then
            break
        fi
        sleep 0.5
    done
    if ! curl --fail --silent "$OLLAMA_BASE_URL/api/tags" >/dev/null 2>&1; then
        echo "[!] Ollama did not become ready at $OLLAMA_BASE_URL."
        exit 1
    fi
fi

MODEL_TAGS="$(curl --fail --silent "$OLLAMA_BASE_URL/api/tags")"
if ! printf '%s' "$MODEL_TAGS" | grep -Fq "$EMBED_MODEL"; then
    ollama pull "$EMBED_MODEL"
fi

echo "[4/4] Launching API and Foundry UI..."
.venv/bin/uvicorn forgeai.api.main:app --host "$API_HOST" --port "$API_PORT" &
API_PID=$!

API_HEALTH_URL="http://${API_HOST}:${API_PORT}/api/health"
for _ in {1..30}; do
    if curl --fail --silent "$API_HEALTH_URL" >/dev/null 2>&1; then
        break
    fi
    sleep 0.5
done
if ! curl --fail --silent "$API_HEALTH_URL" >/dev/null 2>&1; then
    echo "[!] API did not become ready at $API_HEALTH_URL."
    exit 1
fi

WEB_HOST="$WEB_HOST" WEB_PORT="$WEB_PORT" \
    VITE_API_PROXY_TARGET="http://${API_HOST}:${API_PORT}" \
    npm --prefix "$ROOT_DIR/web" run dev -- --host "$WEB_HOST" --port "$WEB_PORT" &
WEB_PID=$!

if command -v open >/dev/null 2>&1; then
    open "$WEB_BASE_URL" || true
fi

echo "ForgeAI API: $API_HEALTH_URL"
echo "ForgeAI UI:  $WEB_BASE_URL"
wait "$API_PID" "$WEB_PID"
