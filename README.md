# Parallel Programming Labs

Five coursework labs on parallel matrix multiplication and image generation,
taken from a serial baseline through OpenMP, MPI and CUDA to a Stanford CS149
assignment, all verified against independent references and benchmarked on real
hardware.

Student: Daniel Bikmetov · Samara University, group 6214-100503D
Course: *Parallel Programming*

## Labs

| # | Topic | Technology | Deadline | Report |
|---|---|---|---|---|
| 1 | Square matrix multiplication, serial baseline | `i-k-j` cache-friendly loops | 2026-10-05 | [lab01.md](lab01.md) |
| 2 | Same kernel across threads | OpenMP + 64-element tiling | 2026-10-15 | [lab02.md](lab02.md) |
| 3 | Same kernel across nodes | MPI on "Sergey Korolev" | 2026-11-10 | [lab03.md](lab03.md) |
| 4 | Same kernel on GPU | CUDA on RTX 5060 (`sm_120`) | 2026-12-02 | [lab04.md](lab04.md) |
| 5 | Stanford CS149 `asst1` | `std::thread` K-Means + Mandelbrot | 2026-12-15 | [lab05.md](lab05.md) |

## Results at a glance

Matrix multiplication of `N x N` doubles, best configuration per platform:

| Lab | Platform | Peak | Best case |
|---|---|---|---|
| 1 | i5-4690, 1 thread | 7.62 GFLOP/s | N = 400 |
| 2 | i5-4690, 4 threads OpenMP | 25.12 GFLOP/s | N = 800 |
| 3 | Korolev, 32 MPI ranks | 34.08 GFLOP/s | N = 2000 |
| 4 | RTX 5060, CUDA | **338.64 GFLOP/s** | N = 4096 |

Progression at N = 2000: **3963.4 ms** serial → **679.9 ms** OpenMP (5.8×) →
**469.5 ms** MPI (8.4×) → **63.5 ms** CUDA end-to-end (62.4× over serial).

Lab 5 is a different problem shape: K-Means on 1M × 100D points reaches **2.23×**
on four threads (Amdahl-limited to ~2.24× because only one function may be
parallelised), and Mandelbrot hits **3.76× / 3.79×** at 4 threads on both views
with a lock-free interleaved row decomposition.

## What each lab established

**Lab 1 — serial baseline.** The `i-k-j` loop order keeps the working rows of
`B` and `C` in cache. It plateaus at 7.62 GFLOP/s while the working set fits in
L3, then falls 47 % once `A + B + C` exceeds the 6 MiB cache. This failure mode
is what lab 2 fixes.

**Lab 2 — OpenMP.** 64-element tiling plus `collapse(2)` over `(i, j)` blocks
gives a race-free kernel with enough tasks to fill four threads. Tiling alone is
worth 1.78× at N = 2000 on a single thread; with 4 threads the total is 5.83×.
Scaling stops dead at 4 cores — this CPU has no SMT, so 8 and 16 threads only add
scheduling overhead (up to 1.43× slower at N = 200).

**Lab 3 — MPI on the cluster.** Row-wise decomposition with `MPI_Bcast` for `B`
and `MPI_Scatterv`/`Gatherv` for `A`, which handles non-divisible `N` (the naive
`MPI_Scatter` version aborts at N = 200 on 16 ranks). On "Sergey Korolev"
(SLURM 20.11.9, Intel MPI 5.1.3, 2× Xeon X5647, 4X QDR InfiniBand) 32 ranks reach
16.51× and 34.08 GFLOP/s. Efficiency is a function of problem size, not rank
count: the collectives cost a fixed 1–67 ms while compute falls as 1/p, so 84.7 %
of runtime is communication at N = 200 versus 14.2 % at N = 2000.

**Lab 4 — CUDA on the RTX 5060.** 338.64 GFLOP/s, which is **113 % of the card's
299.6 GFLOPS reference FP64 rating** — the kernel is at the hardware ceiling.
Shared-memory tiling buys only 1.8–2.7 % over the naive kernel because consumer
Blackwell runs double precision at **1:64** of FP32, making the arithmetic units
rather than memory the bottleneck. PCIe transfer is 62 % of end-to-end time at
N = 200 and 14 % at N = 4096.

**Lab 5 — CS149.** Two programs from the Stanford assignment. K-Means:
parallelising `computeAssignments` (74.7 % of runtime, itself 3.65× on four
threads) yields 2.23×, matching Amdahl's 2.24× prediction. Mandelbrot: static
interleaved row decomposition cuts the per-worker spread from 4.2× to 1.02× and
lifts view 1 from 2.38× to 3.76×, with peak scaling at exactly four threads.

## Quick start

Each lab's report contains its own build and run instructions. The active
implementation always lives in `src/`:

```bash
cd src
make                      # lab 5: builds the CS149 programs per subdirectory
```

For the earlier labs, check out the commit range of that lab:

```bash
git log --follow src/                       # each stage of the evolution
git show <lab-3-merge>:src/main.cpp         # the MPI implementation, for example
```

## Repository layout

```
LAB.md                    course assignment (translated)
README.md                 this file
lab01.md … lab05.md       one report per lab
lab05_results.csv         lab 5 measurements (view x thread x per-worker)
lab0X_results.csv         each lab's raw measurements
lab0X_*.png               charts for each lab
src/                      active implementation (currently CS149 asst1)
```

Reports and measurements sit flat at the top level, one `<lab>_*` file set per
lab. `src/` holds only the current lab: earlier implementations remain reachable
through Git history rather than living in parallel directories, so the
progression from serial to OpenMP to MPI to CUDA to the CS149 programs is
visible in `git log --follow` on the same paths.

## Conventions

- Every number in every report was produced by running the code in this
  repository; nothing is hand-written or estimated.
- Correctness is always checked against an independent reference — NumPy
  (`numpy.matmul` / `allclose`), the assignment's own serial implementation, or a
  bit-exact comparison against the serial Mandelbrot output.
- Generated inputs and build artefacts (`*.txt`, `*.dat`, `*.ppm`, `*.o`,
  binaries, `objs/`) are git-ignored, so a clone stays small — the lab 5 data set
  alone would be 767 MiB.
