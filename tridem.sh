#!/usr/bin/env bash
# Tridem in the terminal (Linux).   ./tridem.sh [--connect http://host:8080]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
py=$(command -v python3 || true)
[ -n "$py" ] && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || { echo "Tridem's app needs Python 3.10 or newer (package python3)."; exit 1; }
if ! cmp -s app/requirements.txt app/.venv/installed 2>/dev/null; then            # the first start, or after an update
  echo "Preparing the app (only the first time)..."
  rm -rf app/.venv
  if command -v uv >/dev/null; then
    uv venv -q --python "$py" app/.venv && uv pip install -q --require-hashes --only-binary :all: --python app/.venv/bin/python -r app/requirements.txt
  elif "$py" -m venv app/.venv >/dev/null 2>&1; then
    app/.venv/bin/python -m pip install -q --disable-pip-version-check --require-hashes --only-binary :all: -r app/requirements.txt
  else
    rm -rf app/.venv; echo "Python cannot make a private folder yet. On Ubuntu and Debian: sudo apt install python3-venv"; echo "README.md lists everything Tridem needs (What you need)."; exit 1
  fi
  cp app/requirements.txt app/.venv/installed
fi
PYTHONPATH=app exec app/.venv/bin/python -m tridem_app "$@"
