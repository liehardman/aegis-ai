#!/usr/bin/env bash
# scripts/run_dev.sh - Launch Aegis in development mode
#
# Usage:
#   ./scripts/run_dev.sh         # boot uvicorn + auto-reload
#   ./scripts/run_dev.sh tests   # run pytest instead
#   ./scripts/run_dev.sh seed    # just seed Qdrant then exit

set -euo pipefail

cd "$(dirname "$0")/.."

# --- 1. Verify .env exists ---
if [ ! -f .env ]; then
    echo "⚠ No .env file found. Copying .env.example -> .env"
    cp .env.example .env
    echo "  Edit .env to add your OPENROUTER_API_KEY and RIME_API_KEY."
fi

# --- 2. Verify venv ---
if [ ! -d .venv ]; then
    echo "🔧 Creating Python 3.11 venv at .venv ..."
    python3.11 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
else
    source .venv/bin/activate
fi

# --- 3. Branch on arg ---
case "${1:-serve}" in
    serve)
        echo "🚀 Starting Aegis Voice on http://localhost:8000"
        exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
        ;;
    tests|test|pytest)
        echo "🧪 Running pytest..."
        exec pytest -v "$@"
        ;;
    seed)
        echo "🌱 Seeding Qdrant..."
        exec python -c "
import asyncio
from app.services.qdrant_service import get_qdrant
asyncio.run(get_qdrant())
print('Seeding complete.')
"
        ;;
    *)
        echo "Usage: $0 {serve|tests|seed}"
        exit 1
        ;;
esac
