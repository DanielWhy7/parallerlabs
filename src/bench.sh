#!/usr/bin/env bash
# Measurement sweep for lab 4.
# Runs both kernels at every block size for every matrix size and records the
# kernel time, the H2D and D2H transfers and the total, into lab04_results.csv.

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
CSV="$REPO/lab04_results.csv"
WORK="$HERE/data"

mkdir -p "$WORK"
cd "$HERE"

SIZES="${SIZES:-200 400 800 1200 1600 2000 4096}"
BLOCKS="${BLOCKS:-8 16 32}"
KERNELS="${KERNELS:-naive tiled}"

if [ -z "${PY:-}" ]; then
  for c in "$HOME/labenv/bin/python" "python3"; do
    if "$c" -c "import numpy" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
: "${PY:?no python with numpy found - set PY=/path/to/python}"

[ -x ./matmul ] || make

echo "n,kernel,block,kernel_ms,h2d_ms,d2h_ms,transfer_ms,total_ms,gflops" > "$CSV"

for n in $SIZES; do
  echo "=== N=$n"
  "$PY" gen.py "$n" --out "$WORK" >/dev/null

  for k in $KERNELS; do
    for b in $BLOCKS; do
      # "-" skips the text dump: at N=4096 formatting C costs more than the kernel
      ./matmul "$k" "$WORK/A.txt" "$WORK/B.txt" - "$b" "$CSV"
    done
  done
done

echo
echo "== $CSV"
cat "$CSV"
