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
| 4 | Same kernel on GPU | CUDA | 2026-12-02 | — |
| 5 | Stanford CS149 assignment | — | 2026-12-15 | — |

## Quick start

The active implementation is an MPI program. Locally it needs an MPI toolchain
(`mpicxx`, `mpirun`) and Python with NumPy and Matplotlib:

```bash
cd src
make                                      # OpenMPI build, -std=c++17
python3 gen.py 800                        # writes A.txt and B.txt
mpirun -np 4 ./matmul A.txt B.txt C.txt   # prints N, ranks, compute/comm/total, GFLOP/s
python3 verify.py A.txt B.txt C.txt       # compares against A @ B from NumPy
```

Correctness suite and sweep:

```bash
cd src
./test.sh        # sizes x rank counts, exits 0 when every combination verifies
./bench.sh       # local sweep -> ../lab03_results.csv
python3 plot.py  # -> ../lab03_mpi_speedup.png, ../lab03_mpi_efficiency.png
```

On the cluster the same sources build with `make cluster` and run through SLURM:

```bash
sbatch src/run_korolev.sh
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
src/                      active source code, overwritten by each lab
  main.cpp                MPI row-wise GEMM (Scatterv/Gatherv)
  gen.py                  matrix generator (seed 42)
  verify.py               NumPy cross-check
  test.sh                 correctness suite (sizes x ranks)
  bench.sh                local MPI sweep
  run_korolev.sh          SLURM batch script for the cluster
  plot.py                 speedup and efficiency charts
  Makefile                local build and `make cluster`
```

Reports and measurements sit at the top level, one `<lab>_*` file set per lab.
`src/` always holds the *current* lab implementation: earlier stages stay in the
Git history rather than in parallel directories, so the progression from serial
to OpenMP to MPI to CUDA is visible in `git log` on the same files.

## Conventions

- Every result is produced by running the code in this repository — no
  hand-written numbers.
- Matrix dumps (`*.txt`, `*.bin`, `*.dat`) and build artifacts are generated and
  git-ignored, so a clone stays small.
- Correctness is checked against an independent implementation (NumPy), never
  against the program's own output.
