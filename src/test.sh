#!/usr/bin/env bash
# Correctness suite for lab 2.
# Every (matrix size, thread count) pair is generated, multiplied and compared
# against the NumPy reference. Exit code 0 means every combination passed.

set -euo pipefail
cd "$(dirname "$0")"

SIZES="${SIZES:-200 400 800}"
THREADS="${THREADS:-1 2 4 8 16}"

if [ -z "${PY:-}" ]; then
  for c in "$HOME/labenv/bin/python" "python3"; do
    if "$c" -c "import numpy" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
: "${PY:?no python with numpy found - set PY=/path/to/python}"

[ -x ./matmul ] || make

WORK=data_test
mkdir -p "$WORK"

fail=0
runs=0
for n in $SIZES; do
  echo "=== N=$n"
  "$PY" gen.py "$n" --out "$WORK" >/dev/null

  for t in $THREADS; do
    runs=$((runs + 1))
    ./matmul "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt" "$t" >/dev/null
    if "$PY" verify.py "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt" --label "T=$t" >/dev/null 2>&1; then
      printf "    T=%-3s OK\n" "$t"
    else
      printf "    T=%-3s FAILED\n" "$t"
      fail=1
    fi
  done
done

echo
if [ "$fail" -eq 0 ]; then
  echo "ALL TESTS PASSED ($runs combinations)"
else
  echo "SOME TESTS FAILED"
fi
exit "$fail"
