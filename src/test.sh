#!/usr/bin/env bash
# Correctness suite for lab 4.
# Every kernel x block-size combination is run at small sizes and compared
# against the NumPy reference. Exit code 0 means every combination passed.

set -euo pipefail
cd "$(dirname "$0")"

SIZES="${SIZES:-200 400 800}"
BLOCKS="${BLOCKS:-8 16 32}"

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

  for k in naive tiled; do
    for b in $BLOCKS; do
      runs=$((runs + 1))
      ./matmul "$k" "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt" "$b" >/dev/null
      if "$PY" verify.py "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt" \
            --label "$k/$b" >/dev/null 2>&1; then
        printf "    %-6s block=%-3s OK\n" "$k" "$b"
      else
        printf "    %-6s block=%-3s WRONG RESULT\n" "$k" "$b"
        fail=1
      fi
    done
  done
done

echo
if [ "$fail" -eq 0 ]; then
  echo "ALL TESTS PASSED ($runs combinations)"
else
  echo "SOME TESTS FAILED"
fi
exit "$fail"
