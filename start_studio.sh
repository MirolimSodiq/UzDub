#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "🎬 UzDub Studio ishga tushmoqda -> http://127.0.0.1:${DUB_PORT:-8765}"
if [[ ! -x ./envs/core/bin/python && -x ../anime-dub/envs/core/bin/python ]]; then
  export DUB_ENVS="$(cd ../anime-dub/envs && pwd)"
  export DUB_OFFLINE="${DUB_OFFLINE:-1}"
fi
export PYTHONDONTWRITEBYTECODE=1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
exec "${DUB_ENVS:-./envs}/core/bin/python" studio/server.py --host 127.0.0.1 --port "${DUB_PORT:-8765}"
