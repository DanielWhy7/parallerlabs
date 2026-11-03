#!/usr/bin/env bash
# Measurement sweep for lab 3 on the local machine.
# Writes lab03_results.csv at the repository root with per-run compute time,
# communication time, total time, GFLOP/s, speedup and efficiency.

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
CSV="$REPO/lab03_results.csv"
WORK="$HERE/data"

mkdir -p "$WORK"
cd "$HERE"

SIZES="${SIZES:-200 400 800 1200 1600 2000}"
RANKS="${RANKS:-1 2 4}"

if [ -z "${PY:-}" ]; then
  for c in "$HOME/labenv/bin/python" "python3"; do
    if "$c" -c "import numpy" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
: "${PY:?no python with numpy found - set PY=/path/to/python}"

[ -x ./matmul ] || make

MPI_RUN="mpirun --oversubscribe --bind-to none"

echo "n,ranks,compute_ms,comm_ms,time_ms,gflops,speedup,efficiency" > "$CSV"

for n in $SIZES; do
  echo "=== N=$n"
  "$PY" gen.py "$n" --out "$WORK" >/dev/null

  base_ms=""
  for p in $RANKS; do
    line=$($MPI_RUN -np "$p" ./matmul "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt")
    compute=$(echo "$line" | sed -E 's/.*compute_ms=([0-9.]+).*/\1/')
    comm=$(echo "$line"    | sed -E 's/.*comm_ms=([0-9.]+).*/\1/')
    ms=$(echo "$line"      | sed -E 's/.*time_ms=([0-9.]+).*/\1/')
    g=$(echo "$line"       | sed -E 's/.*gflops=([0-9.]+).*/\1/')

    if [ -z "$base_ms" ]; then
      base_ms="$ms"
    fi

    read -r sp ef <<<"$(awk -v base="$base_ms" -v ms="$ms" -v p="$p" 'BEGIN{
      s = (ms > 0) ? base / ms : 0;
      e = s / p;
      printf "%.4f %.4f", s, e
    }')"

    printf "  P=%-3s total=%10s ms  compute=%10s ms  comm=%8s ms  %8s GFLOP/s  S=%s E=%s\n" \
      "$p" "$ms" "$compute" "$comm" "$g" "$sp" "$ef"

    awk -v n="$n" -v p="$p" -v c="$compute" -v m="$comm" -v t="$ms" -v g="$g" \
        -v s="$sp" -v e="$ef" \
      'BEGIN{printf "%d,%d,%.3f,%.3f,%.3f,%.6f,%.4f,%.4f\n", n, p, c, m, t, g, s, e}' >> "$CSV"
  done
done

echo
echo "== $CSV"
cat "$CSV"
