# Parallel Programming Labs

Coursework for the *Parallel Programming* course: a progression from a plain
serial matrix multiplication to OpenMP, MPI and CUDA, all verified against NumPy
and benchmarked on real hardware.

Student: Daniel Bikmetov · Samara University, group 6214-100503D

## Labs

| # | Topic | Parallel technology | Deadline | Report |
|---|---|---|---|---|
| 1 | Square matrix multiplication, serial baseline | none (`i-k-j`) | 2026-10-05 | [lab01.md](lab01.md) |
| 2 | Same kernel across threads | OpenMP + cache tiling | 2026-10-15 | [lab02.md](lab02.md) |
| 3 | Same kernel across nodes | MPI (`Sergey Korolev`) | 2026-11-10 | [lab03.md](lab03.md) |
| 4 | Same kernel on GPU | CUDA (`RTX 5060`) | 2026-12-02 | [lab04.md](lab04.md) |
| 5 | Stanford CS149 assignment | — | 2026-12-15 | — |

## Quick start

The active implementation is a CUDA program. It needs the CUDA toolkit (nvcc)
and Python with NumPy and Matplotlib:

```bash
cd src
make                                      # nvcc, -arch=native
python3 gen.py 800                        # writes A.txt and B.txt
./matmul tiled A.txt B.txt C.txt 16       # kernel=naive|tiled, block=8|16|32
python3 verify.py A.txt B.txt C.txt       # compares against A @ B from NumPy
```

Correctness suite and sweep:

```bash
cd src
./test.sh        # kernels x block sizes, exits 0 when every combination verifies
./bench.sh       # full sweep -> ../lab04_results.csv
python3 plot.py  # -> ../lab04_cuda_kernels.png, ../lab04_cuda_pcie.png
```

The scripts pick the first Python interpreter that can `import numpy`, so a
virtualenv works without extra flags. Set `PY=` to override explicitly.

## Results so far

Lab 1 — serial `i-k-j` on an i5-4690: best 7.62 GFLOP/s at N = 400, falling to
4.04 GFLOP/s at N = 2000. See [lab01.md](lab01.md).

Lab 2 — OpenMP with 64-element tiling on the same i5-4690 (4 cores, no SMT):
peak 25.118 GFLOP/s at N = 800, p = 4; 5.83× over lab 1 at N = 2000. Scaling
stops at the four physical cores. See [lab02.md](lab02.md).

Lab 3 — MPI on "Sergey Korolev" (2× Xeon X5647 per node, 4X QDR InfiniBand),
1 to 32 ranks:

| N | p = 1, ms | p = 32, ms | S(32) | E(32) | GFLOP/s at p=32 |
|---:|---:|---:|---:|---:|---:|
| 200 | 8.548 | 1.716 | 4.9814 | 0.1557 | 9.32 |
| 800 | 358.724 | 37.961 | 9.4498 | 0.2953 | 26.98 |
| 1200 | 1201.856 | 113.721 | 10.5685 | 0.3303 | 30.39 |
| 2000 | 7750.804 | 469.461 | 16.5100 | 0.5159 | 34.08 |

Peak **34.08 GFLOP/s** at N = 2000, 32 ranks. Efficiency is a function of
problem size, not of rank count: 0.16 at N = 200 versus 0.52 at N = 2000, because
the collectives cost a fixed ~1–67 ms while compute falls as 1/p. Full analysis
in [lab03.md](lab03.md).

Lab 4 — CUDA on the RTX 5060 (Blackwell `sm_120`, 30 SMs), double precision:

| N | best kernel | kernel, ms | PCIe, ms | GFLOP/s | vs lab 2 (4 threads) |
|---:|---|---:|---:|---:|---:|
| 800 | tiled 16x16 | 3.095 | 2.888 | 330.88 | 6.8× |
| 2000 | tiled 16x16 | 47.304 | 16.231 | 338.24 | 10.7× |
| 4096 | tiled 16x16 | 405.857 | 66.852 | **338.64** | — |

Peak **338.64 GFLOP/s**, which is 113 % of the card's 299.6 GFLOPS reference FP64
rating — the kernel sits at the hardware ceiling. Shared-memory tiling buys only
1.8–2.7 % over the naive kernel, because consumer Blackwell runs FP64 at 1:64 of
FP32 and the arithmetic units, not memory, are the bottleneck. PCIe is 62 % of
end-to-end time at N = 200 and 14 % at N = 4096. Full analysis in
[lab04.md](lab04.md).

## Repository layout

```
LAB.md                    course assignment (translated)
README.md                 this file
lab01.md                  lab 1 report
lab01_results.csv         lab 1 measurements
lab01_serial_perf.png     lab 1 scaling plot
lab02.md                  lab 2 report
lab02_results.csv         lab 2 measurements (N x threads)
lab02_omp_speedup.png     lab 2 speedup chart
lab02_omp_efficiency.png  lab 2 efficiency chart
lab03.md                  lab 3 report
lab03_results.csv         lab 3 measurements (N x ranks, compute/comm split)
lab03_mpi_speedup.png     lab 3 speedup chart
lab03_mpi_efficiency.png  lab 3 efficiency chart
lab04.md                  lab 4 report
lab04_results.csv         lab 4 measurements (kernel vs PCIe, kernels x blocks)
lab04_cuda_kernels.png    lab 4 naive vs tiled per block size
lab04_cuda_pcie.png       lab 4 transfer overhead and CPU comparison
src/                      active source code, overwritten by each lab
  main.cu                 naive and shared-memory tiled CUDA kernels
  gen.py                  matrix generator (seed 42)
  verify.py               NumPy cross-check
  test.sh                 correctness suite (kernels x block sizes)
  bench.sh                full CUDA sweep
  plot.py                 kernel and PCIe charts
  Makefile                nvcc build
```

Reports and measurements sit at the top level, one `<lab>_*` file set per lab.
`src/` always holds the *current* lab implementation: earlier stages stay in the
Git history rather than in parallel directories, so the progression from serial
to OpenMP to MPI to CUDA is visible in `git log` on the same files (the lab 3
MPI kernel and its cluster script remain in history behind `git log --follow`).

## Conventions

- Every result is produced by running the code in this repository — no
  hand-written numbers.
- Matrix dumps (`*.txt`, `*.bin`, `*.dat`) and build artifacts are generated and
  git-ignored, so a clone stays small.
- Correctness is checked against an independent implementation (NumPy), never
  against the program's own output.
