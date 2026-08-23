#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="${BOOKVOICE_VENV:-$PROJECT_DIR/.venv}"
DEV_INSTALL=0

if [[ "${1:-}" == "--dev" ]]; then
  DEV_INSTALL=1
elif [[ $# -gt 0 ]]; then
  printf 'Usage: %s [--dev]\n' "$0" >&2
  exit 2
fi

find_python() {
  if [[ -n "${BOOKVOICE_PYTHON:-}" ]]; then
    command -v "$BOOKVOICE_PYTHON" || return 1
    return
  fi
  local candidate
  for candidate in python3.13 python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      command -v "$candidate"
      return
    fi
  done
  return 1
}

PYTHON_BIN="$(find_python || true)"
if [[ -z "$PYTHON_BIN" ]]; then
  printf 'BookVoice requires Python 3.11 or newer. Install Python and retry.\n' >&2
  exit 1
fi

if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))'; then
  printf 'BookVoice requires Python 3.11 or newer; found: %s\n' "$($PYTHON_BIN --version 2>&1)" >&2
  exit 1
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel
if [[ "$DEV_INSTALL" -eq 1 ]]; then
  "$VENV_DIR/bin/python" -m pip install --editable "$PROJECT_DIR[dev]"
else
  "$VENV_DIR/bin/python" -m pip install --editable "$PROJECT_DIR"
fi

printf '\nBookVoice environment is ready: %s\n' "$VENV_DIR"
printf 'Start the WebUI with:\n  "%s/bin/bookvoice" serve --data-dir "%s/data"\n' "$VENV_DIR" "$PROJECT_DIR"

if ! command -v ffmpeg >/dev/null 2>&1; then
  printf '\nNote: FFmpeg was not found. Install it for audio conversion and MP3 export.\n'
  case "$(uname -s)" in
    Darwin) printf '  brew install ffmpeg\n' ;;
    Linux) printf '  Debian/Ubuntu: sudo apt install ffmpeg\n' ;;
  esac
fi
