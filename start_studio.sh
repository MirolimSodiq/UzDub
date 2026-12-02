#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "🎬 UzDub Studio ishga tushmoqda -> http://127.0.0.1:8765"
exec ./envs/core/bin/python studio/server.py --host 127.0.0.1 --port 8765
