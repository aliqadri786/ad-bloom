#!/bin/sh
set -eu

APP_PORT="${PORT:-10000}"

echo "=================================="
echo "Starting Ad Bloom"
echo "PORT=$APP_PORT"
echo "=================================="

exec uvicorn app.main:app \
    --host 0.0.0.0 \
    --port "$APP_PORT" \
    --workers 1 \
    --log-level info
