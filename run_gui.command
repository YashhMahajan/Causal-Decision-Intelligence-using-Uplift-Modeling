#!/usr/bin/env bash
# Mac / Linux launcher. First run sets everything up (a few minutes); later runs start in seconds.
cd "$(dirname "$0")" || exit 1

PY=""
for c in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 9))' 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo
  echo "  Python 3.9 or newer was not found."
  echo "  Install it from https://www.python.org/downloads/ then double-click this file again."
  read -r -p "  Press Enter to close. " _; exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "  Setting up (first run only)..."
  "$PY" -m venv .venv || { echo "  Could not create the environment."; read -r -p "  Press Enter to close. " _; exit 1; }
fi
if [ ! -f .venv/.gui_ready ] || [ gui/requirements.txt -nt .venv/.gui_ready ]; then
  echo "  Installing packages (first run only, a few minutes)..."
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r gui/requirements.txt \
    && touch .venv/.gui_ready \
    || { echo "  Install failed. Check your internet connection and try again."; read -r -p "  Press Enter to close. " _; exit 1; }
fi
exec .venv/bin/python -m gui.server "$@"
