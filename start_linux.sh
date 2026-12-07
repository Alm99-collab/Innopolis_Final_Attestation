#!/bin/sh
cd "$(dirname "$0")" || exit 1
for py in python3.12 python3.13 python3.11 python3.14 python3; do
  if command -v "$py" >/dev/null 2>&1 && \
     "$py" -c 'import sys, venv; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 14) else 1)' 2>/dev/null; then
    exec "$py" run.py "$@"
  fi
done
echo "Не найден Python версии от 3.11 до 3.14 с модулем venv (Debian и Ubuntu: sudo apt install python3-venv)."
exit 1
