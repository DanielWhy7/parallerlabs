#!/usr/bin/env bash
# Measurement sweep for lab 2: every matrix size across every thread count.
# Writes lab02_results.csv at the repository root with wall time, GFLOP/s,
# speedup S(p) = T1/Tp and parallel efficiency E(p) = S(p)/p.

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
CSV="$REPO/lab02_results.csv"
WORK="$HERE/data"

mkdir -p "$WORK"
cd "$HERE"

SIZES="${SIZES:-200 400 800 1200 1600 2000}"
THREADS="${THREADS:-1 2 4 8 16}"

# the T=1 run defines the baseline for speedup, so it must always be present
case " $THREADS " in
  *" 1 "*) ;;
  *) THREADS="1 $THREADS" ;;
esac

if [ -z "${PY:-}" ]; then
  for c in "$HOME/labenv/bin/python" "python3"; do
    if "$c" -c "import numpy" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
: "${PY:?no python with numpy found - set PY=/path/to/python}"

[ -x ./matmul ] || make

echo "n,threads,time_ms,gflops,speedup,efficiency" > "$CSV"

for n in $SIZES; do
  echo "=== N=$n"
  "$PY" gen.py "$n" --out "$WORK" >/dev/null

  base_ms=""
  for t in $THREADS; do
    out=$(./matmul "$WORK/A.txt" "$WORK/B.txt" "$WORK/C.txt" "$t")
    ms=$(echo "$out" | sed -E 's/.*time_ms=([0-9.]+).*/\1/')
    g=$(echo "$out"  | sed -E 's/.*gflops=([0-9.]+).*/\1/')

    if [ -z "$base_ms" ]; then
      base_ms="$ms"
    fi

    read -r sp ef <<<"$(awk -v base="$base_ms" -v ms="$ms" -v t="$t" 'BEGIN{
      s = (ms > 0) ? base / ms : 0;
      e = s / t;
      printf "%.4f %.4f", s, e
    }')"

    printf "  T=%-3s %10s ms  %8s GFLOP/s  S(p)=%s  E(p)=%s\n" "$t" "$ms" "$g" "$sp" "$ef"

    awk -v n="$n" -v t="$t" -v ms="$ms" -v g="$g" -v s="$sp" -v e="$ef" \
      'BEGIN{printf "%d,%d,%.3f,%.6f,%.4f,%.4f\n", n, t, ms, g, s, e}' >> "$CSV"
  done
done

echo
echo "== $CSV"
cat "$CSV"
