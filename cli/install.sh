#!/usr/bin/env bash
set -euo pipefail

if [ -z "${NG_INDEX_URL:-}" ]; then
  echo "Usage: NG_INDEX_URL=https://<host>/data bash install.sh" >&2
  exit 1
fi

BIN_DIR="${PREFIX:-$HOME/.local}/bin"
mkdir -p "$BIN_DIR" "$HOME/.cache/ngindex"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/ngindex.py" ]; then
  cp "$SCRIPT_DIR/ngindex.py" "$BIN_DIR/ngindex"
else
  curl -fsSL "${NG_INDEX_URL%/data}/cli/ngindex.py" -o "$BIN_DIR/ngindex"
fi
chmod +x "$BIN_DIR/ngindex"
NG_INDEX_URL="$NG_INDEX_URL" "$BIN_DIR/ngindex" sync
echo "Installed ngindex to $BIN_DIR/ngindex"
