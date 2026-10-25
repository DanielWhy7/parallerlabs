#!/usr/bin/env bash
# Correctness suite for lab 3.
# Every (matrix size, rank count) pair is distributed with mpirun and compared
# against the NumPy reference. Exit code 0 means every combination passed.

set -euo pipefail
cd "$(dirname "$0")"

SIZES="${SIZES:-200 400 800}"
RANKS="${RANKS:-1 2 4}"

if [ -z "${PY:-}" ]; then
  for c in "$HOME/labenv/bin/python" "python3"; do
    if "$c" -c "import numpy" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
: "${PY:?no python with numpy found - set PY=/path/to/python}"

[ -x ./matmul ] || make

WORK=data_test
mkdir -p "$WORK"

# allow more ranks than cores so the non-divisible cases can be exercised
MPI_RUN="mpirun --oversubscribe --bind-to none"

fail=0
runs=0
for n in $SIZES; do
  echo "=== N=$n"
  "$PY" gen.py "$n" --out "$WORK" >/dev/null

  for p in $RANKS; do
    runs=$((runs + 1))
    if $MPI_RUN -np "$p" ./matmul "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt" >/dev/null 2>&1; then
      if "$PY" verify.py "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt" --label "P=$p" >/dev/null 2>&1; then
        printf "    P=%-3s OK\n" "$p"
      else
        printf "    P=%-3s WRONG RESULT\n" "$p"
        fail=1
      fi
    else
      printf "    P=%-3s RUN FAILED\n" "$p"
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
