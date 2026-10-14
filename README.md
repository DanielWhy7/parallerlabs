# Parallel Programming Labs

Coursework for the *Parallel Programming* course: a progression from a plain
serial matrix multiplication to OpenMP, MPI and CUDA, all verified against NumPy
and benchmarked on the same hardware.

Student: Daniel Bikmetov · Samara University, group 6214-100503D

## Labs

| # | Topic | Parallel technology | Deadline | Report |
|---|---|---|---|---|
| 1 | Square matrix multiplication, serial baseline | none (`i-k-j`) | 2026-10-05 | [lab01.md](lab01.md) |
| 2 | Same kernel across threads | OpenMP + cache tiling | 2026-10-15 | [lab02.md](lab02.md) |
| 3 | Same kernel across nodes | MPI (`Sergey Korolev`) | 2026-11-10 | — |
| 4 | Same kernel on GPU | CUDA | 2026-12-02 | — |
| 5 | Stanford CS149 assignment | — | 2026-12-15 | — |

## Quick start

The active implementation needs a C++17 compiler with OpenMP and Python with
NumPy and Matplotlib:

```bash
cd src
make                                      # -O3 -march=native -fopenmp -std=c++17
python3 gen.py 800                        # writes A.txt and B.txt
./matmul A.txt B.txt C.txt 4              # 4 threads: prints N, threads, time, GFLOP/s
python3 verify.py A.txt B.txt C.txt       # compares against A @ B from NumPy
```

Correctness suite and full measurement sweep:

```bash
cd src
./test.sh        # sizes x thread counts, exits 0 when every combination verifies
./bench.sh       # N = 200 ... 2000 x p = 1, 2, 4, 8, 16 -> ../lab02_results.csv
python3 plot.py  # writes ../lab02_omp_speedup.png and ../lab02_omp_efficiency.png
```

The scripts pick the first Python interpreter that can `import numpy`, so a
virtualenv works without extra flags. Set `PY=` to override explicitly.

## Results so far

Hardware: Intel Core i5-4690, 4 cores / 4 threads (**no SMT**), 6 MiB L3,
`double`, `-O3 -march=native`.

Lab 1 — serial `i-k-j`, best 7.62 GFLOP/s at N = 400, falling to 4.04 GFLOP/s at
N = 2000 once the working set leaves L3. See [lab01.md](lab01.md).

Lab 2 — OpenMP with 64-element tiling:

| N | serial (lab 1), ms | T=4, ms | speedup vs lab 1 |
|---:|---:|---:|---:|
| 200 | 2.119 | 0.970 | 2.18× |
| 400 | 16.787 | 5.999 | 2.80× |
| 800 | 152.687 | 40.768 | 3.75× |
| 1200 | 749.734 | 144.107 | 5.20× |
| 1600 | 1985.959 | 349.220 | 5.69× |
| 2000 | 3963.414 | 679.874 | 5.83× |

Peak **25.118 GFLOP/s** at N = 800, p = 4. Scaling stops at the four physical
cores: p = 8 and p = 16 give no further gain and cost up to 1.43× on small
matrices. Full analysis in [lab02.md](lab02.md).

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
src/                      active source code, overwritten by each lab
  main.cpp                tiled OpenMP kernel, thread count from the CLI
  gen.py                  matrix generator (seed 42)
  verify.py               NumPy cross-check
  test.sh                 correctness suite (sizes x threads)
  bench.sh                measurement sweep
  plot.py                 speedup and efficiency charts
  Makefile                build with -fopenmp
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
