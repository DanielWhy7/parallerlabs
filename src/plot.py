"""Plot the lab 2 measurement results.

Reads lab02_results.csv from the repository root and writes two charts there:
  lab02_omp_speedup.png     speedup S(p) against thread count, with the ideal
  lab02_omp_efficiency.png  parallel efficiency E(p) against thread count
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless server, no display

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
CSV_PATH = REPO / "lab02_results.csv"
SPEEDUP_PNG = REPO / "lab02_omp_speedup.png"
EFFICIENCY_PNG = REPO / "lab02_omp_efficiency.png"


def load(path: Path):
    """Return {n: [(threads, speedup, efficiency), ...]} sorted by thread count."""
    by_size = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_size[int(row["n"])].append(
                (int(row["threads"]), float(row["speedup"]), float(row["efficiency"]))
            )
    for n in by_size:
        by_size[n].sort()
    return dict(sorted(by_size.items()))


def main() -> None:
    data = load(CSV_PATH)
    threads = sorted({t for rows in data.values() for t, _, _ in rows})

    # --- speedup ---
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.plot(threads, threads, "k--", linewidth=1.2, label="ideal S(p) = p")
    for n, rows in data.items():
        ax.plot([t for t, _, _ in rows], [s for _, s, _ in rows],
                "o-", linewidth=1.7, markersize=5, label=f"N = {n}")
    ax.set_xlabel("Threads p")
    ax.set_ylabel("Speedup S(p)")
    ax.set_title("OpenMP speedup, Intel i5-4690 (4 cores, no SMT)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(t) for t in threads])
    ax.set_xlim(threads[0] * 0.85, threads[-1] * 1.15)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(SPEEDUP_PNG, dpi=150)
    print(f"saved {SPEEDUP_PNG.relative_to(REPO)}")

    # --- efficiency ---
    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1.2, label="ideal E(p) = 1")
    for n, rows in data.items():
        ax.plot([t for t, _, _ in rows], [e for _, _, e in rows],
                "s-", linewidth=1.7, markersize=5, label=f"N = {n}")
    ax.set_xlabel("Threads p")
    ax.set_ylabel("Efficiency E(p) = S(p)/p")
    ax.set_title("OpenMP parallel efficiency, Intel i5-4690 (4 cores, no SMT)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(t) for t in threads])
    ax.set_xlim(threads[0] * 0.85, threads[-1] * 1.15)
    ax.set_ylim(0, 1.15)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(EFFICIENCY_PNG, dpi=150)
    print(f"saved {EFFICIENCY_PNG.relative_to(REPO)}")


if __name__ == "__main__":
    main()
