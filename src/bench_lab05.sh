#!/usr/bin/env bash
# Lab 05 harness: sweeps the mandelbrot thread implementation over thread counts
# and views, and records the aggregate time plus the per-worker times that
# workerThreadStart() reports.
#
# Writes lab05_results.csv at the repository root.

set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
CSV="$REPO/lab05_results.csv"
PROG="$HERE/prog1_mandelbrot_threads/mandelbrot"

THREADS="${THREADS:-1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16}"
VIEWS="${VIEWS:-1 2}"

[ -x "$PROG" ] || { echo "build prog1_mandelbrot_threads first" >&2; exit 1; }

echo "view,threads,serial_ms,thread_ms,speedup,worker_min_ms,worker_max_ms,imbalance" > "$CSV"

for v in $VIEWS; do
  echo "=== view $v"
  for t in $THREADS; do
    out=$("$PROG" -t "$t" -v "$v" 2>&1)

    serial=$(echo "$out" | sed -nE 's/.*\[mandelbrot serial\]:[^[]*\[([0-9.]+)\] ms.*/\1/p' | tail -1)
    threaded=$(echo "$out" | sed -nE 's/.*\[mandelbrot thread\]:[^[]*\[([0-9.]+)\] ms.*/\1/p' | tail -1)
    speedup=$(echo "$out" | sed -nE 's/.*\(([0-9.]+)x speedup.*/\1/p' | tail -1)

    # per-worker times from the final repetition
    workers=$(echo "$out" | sed -nE 's/^\[worker +[0-9]+\] +([0-9.]+) ms/\1/p' | tail -n "$t")
    wmin=$(echo "$workers" | sort -g | head -1)
    wmax=$(echo "$workers" | sort -g | tail -1)
    imbalance=$(awk -v a="$wmax" -v b="$wmin" 'BEGIN{ if (b > 0) printf "%.3f", a / b; else print "0" }')

    printf "  t=%-3s serial=%-9s thread=%-9s speedup=%sx  min=%-8s max=%-8s ratio=%s\n" \
      "$t" "$serial" "$threaded" "$speedup" "$wmin" "$wmax" "$imbalance"

    echo "$v,$t,$serial,$threaded,$speedup,$wmin,$wmax,$imbalance" >> "$CSV"
  done
done

echo
echo "== $CSV"
cat "$CSV"
