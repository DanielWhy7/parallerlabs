"""Plot the lab 3 measurement results.

Reads lab03_results.csv from the repository root and writes two charts there:
  lab03_mpi_speedup.png     speedup S(p) against rank count, with the ideal
  lab03_mpi_efficiency.png  parallel efficiency E(p) against rank count
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless server, no display

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
CSV_PATH = REPO / "lab03_results.csv"
SPEEDUP_PNG = REPO / "lab03_mpi_speedup.png"
EFFICIENCY_PNG = REPO / "lab03_mpi_efficiency.png"


def load(path: Path):
    """Return {n: [(ranks, speedup, efficiency), ...]} sorted by rank count."""
    by_size = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_size[int(row["n"])].append(
                (int(row["ranks"]), float(row["speedup"]), float(row["efficiency"]))
            )
    for n in by_size:
        by_size[n].sort()
    return dict(sorted(by_size.items()))


def main() -> None:
    data = load(CSV_PATH)
    ranks = sorted({r for rows in data.values() for r, _, _ in rows})

    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.plot(ranks, ranks, "k--", linewidth=1.2, label="ideal S(p) = p")
    for n, rows in data.items():
        ax.plot([r for r, _, _ in rows], [s for _, s, _ in rows],
                "o-", linewidth=1.7, markersize=5, label=f"N = {n}")
    ax.set_xlabel("MPI ranks p")
    ax.set_ylabel("Speedup S(p)")
    ax.set_title('MPI speedup on "Sergey Korolev"')
    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlim(ranks[0] * 0.85, ranks[-1] * 1.15)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(SPEEDUP_PNG, dpi=150)
    print(f"saved {SPEEDUP_PNG.relative_to(REPO)}")

    fig, ax = plt.subplots(figsize=(8, 5.6))
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1.2, label="ideal E(p) = 1")
    for n, rows in data.items():
        ax.plot([r for r, _, _ in rows], [e for _, _, e in rows],
                "s-", linewidth=1.7, markersize=5, label=f"N = {n}")
    ax.set_xlabel("MPI ranks p")
    ax.set_ylabel("Efficiency E(p) = S(p)/p")
    ax.set_title('MPI parallel efficiency on "Sergey Korolev"')
    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(r) for r in ranks])
    ax.set_xlim(ranks[0] * 0.85, ranks[-1] * 1.15)
    ax.set_ylim(0, 1.15)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(EFFICIENCY_PNG, dpi=150)
    print(f"saved {EFFICIENCY_PNG.relative_to(REPO)}")


if __name__ == "__main__":
    main()
