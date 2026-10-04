#!/usr/bin/env bash
# Measurement sweep for the serial build: N = 200..2000.
# Results are written to lab01_results.csv at the repository root.

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
CSV="$REPO/lab01_results.csv"
WORK="$HERE/data"

mkdir -p "$WORK"
cd "$HERE"

SIZES="${SIZES:-200 400 800 1200 1600 2000}"

if [ -z "${PY:-}" ]; then
  for c in "$HOME/labenv/bin/python" "python3"; do
    if "$c" -c "import numpy" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
: "${PY:?no python with numpy found - set PY=/path/to/python}"

[ -x ./matmul ] || make

echo "n,time_ms,gflops" > "$CSV"

for n in $SIZES; do
  echo "--- N=$n"
  "$PY" gen.py "$n" --out "$WORK" >/dev/null
  ./matmul "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt" "$CSV"
done

echo
echo "== $CSV"
cat "$CSV"
