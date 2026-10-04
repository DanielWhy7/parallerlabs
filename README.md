# Parallel Programming Labs

Coursework for the *Parallel Programming* course: a progression from a plain
serial matrix multiplication to OpenMP, MPI and CUDA, all verified against NumPy
and benchmarked on the same hardware.

Student: Daniel Bikmetov · Samara University, group 6214-100503D

## Labs

| # | Topic | Parallel technology | Deadline | Report |
|---|---|---|---|---|
| 1 | Square matrix multiplication, serial baseline | none (`i-k-j`) | 2026-10-05 | [lab01.md](lab01.md) |
| 2 | Same kernel across threads | OpenMP | 2026-10-15 | — |
| 3 | Same kernel across nodes | MPI (`Sergey Korolev`) | 2026-11-10 | — |
| 4 | Same kernel on GPU | CUDA | 2026-12-02 | — |
| 5 | Stanford CS149 assignment | — | 2026-12-15 | — |

## Quick start

Lab 1 needs a C++17 compiler and Python with NumPy and Matplotlib:

```bash
cd src
make                                      # -O3 -march=native -std=c++17
python3 gen.py 800                        # writes A.txt and B.txt
./matmul A.txt B.txt C.txt                # prints N, time and GFLOP/s
python3 verify.py A.txt B.txt C.txt       # compares against A @ B from NumPy
```

Correctness suite and full measurement sweep:

```bash
cd src
./test.sh        # N = 200, 400, 800, exits 0 when every size verifies
./bench.sh       # N = 200 ... 2000, writes ../lab01_results.csv
python3 plot.py  # writes ../lab01_serial_perf.png
```

The scripts pick the first Python interpreter that can `import numpy`, so a
virtualenv works without extra flags. Set `PY=` to override explicitly.

## Results so far (lab 1, serial)

Intel Core i5-4690, 4 cores, 6 MiB L3, `double`, `-O3 -march=native`:

| N | Time, ms | GFLOP/s |
|---:|---:|---:|
| 200 | 2.119 | 7.55 |
| 400 | 16.787 | 7.62 |
| 800 | 152.687 | 6.71 |
| 1200 | 749.734 | 4.61 |
| 1600 | 1985.959 | 4.12 |
| 2000 | 3963.414 | 4.04 |

Peak is 7.62 GFLOP/s at N = 400; throughput falls 47 % by N = 2000 once the
working set leaves the 6 MiB L3 cache. Full analysis in [lab01.md](lab01.md).

## Repository layout

```
LAB.md                  course assignment (translated)
README.md               this file
lab01.md                lab 1 report
lab01_results.csv       lab 1 measurements
lab01_serial_perf.png   lab 1 scaling plot
src/                    active source code, overwritten by each lab
  main.cpp              i-k-j multiplication, timing, GFLOP/s
  gen.py                matrix generator (seed 42)
  verify.py             NumPy cross-check
  test.sh               correctness suite
  bench.sh              measurement sweep
  plot.py               scaling plots
  Makefile              build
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
