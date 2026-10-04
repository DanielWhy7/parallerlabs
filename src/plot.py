"""Plot the measurement results into reports/lab01/.

Reads reports/lab01/results.csv and writes reports/lab01/serial_perf.png:
execution time on the left, throughput on the right.
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless server, no display

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
REPORT_DIR = REPO / "reports" / "lab01"
CSV_PATH = REPORT_DIR / "results.csv"
PNG_PATH = REPORT_DIR / "serial_perf.png"


def load(path: Path):
    n, ms, gflops = [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            n.append(int(row["n"]))
            ms.append(float(row["time_ms"]))
            gflops.append(float(row["gflops"]))
    return n, ms, gflops


def main() -> None:
    n, ms, gflops = load(CSV_PATH)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(n, ms, "o-", color="#1f77b4", linewidth=1.8, markersize=6)
    ax1.set_xlabel("Matrix size N")
    ax1.set_ylabel("Time, ms")
    ax1.set_title("Multiplication time (serial)")
    ax1.grid(True, alpha=0.3)

    ax2.plot(n, gflops, "s-", color="#d62728", linewidth=1.8, markersize=6)
    ax2.set_xlabel("Matrix size N")
    ax2.set_ylabel("Performance, GFLOP/s")
    ax2.set_title("Performance (serial)")
    ax2.grid(True, alpha=0.3)

    for ax, y in ((ax1, ms), (ax2, gflops)):
        for xi, yi in zip(n, y):
            ax.annotate(f"{yi:.2f}", (xi, yi), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=8)
        ax.margins(y=0.15)  # headroom, otherwise the last label is clipped

    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=150)
    print(f"saved {PNG_PATH.relative_to(REPO)}")


if __name__ == "__main__":
    main()
