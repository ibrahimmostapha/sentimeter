
#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/venv/bin:$PATH"

# Start internal FastAPI server
uvicorn ml_service.app:app --host 127.0.0.1 --port 8000 &
PY_PID=$!

# Start public Express server
node /app/backend/server.js &
NODE_PID=$!

# Graceful shutdown
cleanup() {
    kill -TERM "$PY_PID" "$NODE_PID" 2>/dev/null || true
}

trap cleanup TERM INT EXIT

# Stop container if either server exits
EXIT_CODE=0
wait -n "$PY_PID" "$NODE_PID" || EXIT_CODE=$?

cleanup
wait || true
exit "$EXIT_CODE"
