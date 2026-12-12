"""Plots for lab 05 (Stanford CS149 asst1).

Reads lab05_results.csv from the repository root and writes two charts there:
  lab05_mandelbrot_view1.png  speedup and per-worker balance for view 1
  lab05_mandelbrot_view2.png  the same for view 2
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
CSV_PATH = REPO / "lab05_results.csv"


def load():
    data = defaultdict(list)
    with open(CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            data[int(row["view"])].append(
                (
                    int(row["threads"]),
                    float(row["speedup"]),
                    float(row["worker_min_ms"]),
                    float(row["worker_max_ms"]),
                    float(row["imbalance"]),
                )
            )
    for v in data:
        data[v].sort()
    return dict(sorted(data.items()))


def main() -> None:
    data = load()

    for view, rows in data.items():
        threads = [r[0] for r in rows]
        speedup = [r[1] for r in rows]
        wmin = [r[2] for r in rows]
        wmax = [r[3] for r in rows]
        imbalance = [r[4] for r in rows]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        ax1.plot(threads, threads, "k--", linewidth=1.1, label="ideal (linear)")
        ax1.plot(threads, speedup, "o-", linewidth=1.8, markersize=5,
                 label="measured speedup")
        ax1.set_xlabel("Threads")
        ax1.set_ylabel("Speedup vs serial")
        ax1.set_title(f"Speedup, view {view} (interleaved rows)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=9)

        ax2.plot(threads, wmax, "^-", linewidth=1.6, markersize=5,
                 label="slowest worker, ms")
        ax2.plot(threads, wmin, "v-", linewidth=1.6, markersize=5,
                 label="fastest worker, ms")
        ax2.set_xlabel("Threads")
        ax2.set_ylabel("Worker time, ms")
        ax2.set_title(f"Per-worker balance, view {view} (max/min at t=4: "
                      f"{imbalance[threads.index(4)] if 4 in threads else float('nan'):.2f}x)")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=9)

        fig.tight_layout()
        out = REPO / f"lab05_mandelbrot_view{view}.png"
        fig.savefig(out, dpi=150)
        print(f"saved {out.name}")


if __name__ == "__main__":
    main()
