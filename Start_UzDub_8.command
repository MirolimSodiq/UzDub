#!/bin/bash
set -eu
cd "$(dirname "$0")"
export DUB_OFFLINE=0
export UZ_TRANSLATION_MODEL=auto-cli
export DUB_CREDENTIAL_FILE="${DUB_CREDENTIAL_FILE:-$PWD/.env}"
export PATH="$HOME/.local/bin:$PATH"
exec ./start_studio.sh
