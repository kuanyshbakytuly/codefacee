#!/usr/bin/env bash
set -e

# ── CodeFace startup script ──────────────────────────────────────────────────

echo ""
echo "🔥  CodeFace – Code Roast Engine"
echo "─────────────────────────────────"
echo ""

cd "$(dirname "$0")"

# ── Virtual environment ───────────────────────────────────────────────────────
# Recreate if it exists but isn't writable by the current user
if [ -d ".venv" ] && [ ! -w ".venv" ]; then
  echo "⚠  .venv not writable (wrong owner). Removing and recreating…"
  rm -rf .venv
fi

if [ ! -d ".venv" ]; then
  echo "📦 Creating virtual environment…"
  python3 -m venv .venv
fi

echo "⚡ Activating .venv…"
source .venv/bin/activate

# ── Dependencies ──────────────────────────────────────────────────────────────
if ! python3 -c "import fastapi" 2>/dev/null; then
  echo "📦 Installing Python dependencies…"
  pip install -r backend/requirements.txt -q
fi

# ── Check required env vars ───────────────────────────────────────────────────
if [ -z "$OPENAI_API_KEY" ]; then
  echo "⚠  OPENAI_API_KEY not set!"
  echo "   export OPENAI_API_KEY=sk-..."
  echo ""
fi

# DashScope key (US Virginia region – pre-filled from hackathon)
export DASHSCOPE_API_KEY="${DASHSCOPE_API_KEY:-sk-dc048b3279f243a38ace927113a4d024}"

# Optional: set BASE_URL for image-to-video (requires public URL)
# export BASE_URL="https://your-ngrok-url.ngrok-free.app"

echo "🚀 Starting server on http://localhost:8000"
echo "   Press Ctrl+C to stop."
echo ""

uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
