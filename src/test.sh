#!/usr/bin/env bash
# Correctness suite for lab 1.
# For every size: generate -> multiply -> compare against NumPy.
# Exit code 0 means every size passed.

set -euo pipefail
cd "$(dirname "$0")"

SIZES="${SIZES:-200 400 800}"

# Pick the first interpreter that can import numpy; $PY overrides the search
if [ -z "${PY:-}" ]; then
  for c in "$HOME/labenv/bin/python" "../labenv/bin/python" "python3"; do
    if "$c" -c "import numpy" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
: "${PY:?no python with numpy found - set PY=/path/to/python}"

[ -x ./matmul ] || make

WORK=data_test
mkdir -p "$WORK"

fail=0
for n in $SIZES; do
  echo "=== N=$n"
  "$PY" gen.py "$n" --out "$WORK" >/dev/null
  ./matmul "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt"
  if "$PY" verify.py "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt"; then
    echo "    -> OK"
  else
    echo "    -> FAILED"
    fail=1
  fi
done

if [ "$fail" -eq 0 ]; then
  echo "ALL TESTS PASSED"
else
  echo "SOME TESTS FAILED"
fi
exit "$fail"
