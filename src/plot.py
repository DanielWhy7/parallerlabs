"""Plot the lab 4 measurement results.

Reads lab04_results.csv, lab01_results.csv and lab02_results.csv from the
repository root and writes two charts there:
  lab04_cuda_kernels.png  naive vs shared-memory tiled, per block size
  lab04_cuda_pcie.png     kernel time vs PCIe transfer, and speedup vs the CPU labs
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless server, no display

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
CSV_PATH = REPO / "lab04_results.csv"
LAB01_CSV = REPO / "lab01_results.csv"
LAB02_CSV = REPO / "lab02_results.csv"
KERNELS_PNG = REPO / "lab04_cuda_kernels.png"
PCIE_PNG = REPO / "lab04_cuda_pcie.png"


def load_lab04(path: Path):
    """{block: {kernel: [(n, kernel_ms, gflops), ...]}}"""
    data = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            data[int(row["block"])][row["kernel"]].append(
                (int(row["n"]), float(row["kernel_ms"]), float(row["gflops"]))
            )
    for b in data:
        for k in data[b]:
            data[b][k].sort()
    return {b: dict(v) for b, v in data.items()}


def main() -> None:
    data = load_lab04(CSV_PATH)
    blocks = sorted(data)

    # ---------- kernel comparison ----------
    fig, axes = plt.subplots(1, len(blocks), figsize=(15, 4.8), sharey=True)
    for ax, b in zip(axes, blocks):
        for kernel, style in (("naive", "o--"), ("tiled", "s-")):
            rows = data[b].get(kernel, [])
            if not rows:
                continue
            ax.plot([r[0] for r in rows], [r[2] for r in rows], style,
                    linewidth=1.7, markersize=5, label=kernel)
        ax.set_title(f"block {b}x{b}")
        ax.set_xlabel("Matrix size N")
        ax.set_xscale("log", base=2)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Throughput, GFLOP/s")
    fig.suptitle("CUDA double-precision GEMM on RTX 5060 (sm_120): kernel comparison")
    fig.tight_layout()
    fig.savefig(KERNELS_PNG, dpi=150)
    print(f"saved {KERNELS_PNG.relative_to(REPO)}")

    # ---------- PCIe share and speedup vs CPU ----------
    best = {}
    for b in blocks:
        for kernel, rows in data[b].items():
            for n, _, g in rows:
                if n not in best or g > best[n][0]:
                    best[n] = (g, b, kernel)

    totals = {}
    with open(CSV_PATH, newline="") as f:
        for row in csv.DictReader(f):
            n = int(row["n"])
            if (int(row["block"]), row["kernel"]) == (best[n][1], best[n][2]):
                totals[n] = (float(row["kernel_ms"]), float(row["transfer_ms"]),
                             float(row["total_ms"]))

    lab01 = {}
    with open(LAB01_CSV, newline="") as f:
        for row in csv.DictReader(f):
            lab01[int(row["n"])] = float(row["time_ms"])

    lab02 = {}
    with open(LAB02_CSV, newline="") as f:
        for row in csv.DictReader(f):
            n = int(row["n"])
            t = float(row["time_ms"])
            if n not in lab02 or t < lab02[n]:
                lab02[n] = t

    sizes = sorted(totals)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    kernel_ms = [totals[n][0] for n in sizes]
    transfer_ms = [totals[n][1] for n in sizes]
    ax1.bar([str(n) for n in sizes], kernel_ms, label="kernel (compute)", color="#1f77b4")
    ax1.bar([str(n) for n in sizes], transfer_ms, bottom=kernel_ms,
            label="PCIe H2D + D2H", color="#ff7f0e")
    ax1.set_xlabel("Matrix size N")
    ax1.set_ylabel("Time, ms")
    ax1.set_title("Best kernel: compute vs PCIe transfer")
    ax1.legend(fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)

    common = [n for n in sizes if n in lab01 and n in lab02]
    ax2.plot([str(n) for n in common],
             [lab01[n] / totals[n][2] for n in common], "o-",
             linewidth=1.8, markersize=6, label="GPU vs lab 1 (serial CPU)")
    ax2.plot([str(n) for n in common],
             [lab02[n] / totals[n][2] for n in common], "s-",
             linewidth=1.8, markersize=6, label="GPU vs lab 2 (OpenMP, 4 threads)")
    ax2.axhline(1.0, color="k", linestyle="--", linewidth=1.1)
    ax2.set_xlabel("Matrix size N")
    ax2.set_ylabel("Speedup of the GPU (end-to-end) over CPU")
    ax2.set_title("GPU end-to-end speedup against the CPU labs")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(fontsize=9)

    fig.suptitle("RTX 5060: transfer overhead and comparison with CPU implementations")
    fig.tight_layout()
    fig.savefig(PCIE_PNG, dpi=150)
    print(f"saved {PCIE_PNG.relative_to(REPO)}")


if __name__ == "__main__":
    main()
