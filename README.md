# Parallel Programming Labs

Coursework for the *Parallel Programming* course: a progression from a plain
serial matrix multiplication to OpenMP, MPI and CUDA, all verified against NumPy
and benchmarked on the same hardware.

Student: Daniel Bikmetov · Samara University, group 6214-100503D

## Lab index

| # | Topic | Parallel technology | Status |
|---|---|---|---|
| 1 | Square matrix multiplication, serial baseline | none (`i-k-j`) | **done** |
| 2 | Same kernel parallelised across threads | OpenMP | planned |
| 3 | Same kernel across nodes (cluster `Sergey Korolev`) | MPI | planned |
| 4 | Same kernel on GPU | CUDA | planned |
| 5 | Stanford CS149 assignment | — | planned |

## Quick start

Lab 1 needs a C++17 compiler and Python with NumPy and Matplotlib:

```bash
cd lab01_serial
make                                      # -O3 -march=native -std=c++17
python3 gen.py 800                        # writes A.txt and B.txt
./matmul A.txt B.txt C.txt                # prints N, time and GFLOP/s
python3 verify.py A.txt B.txt C.txt       # compares against A @ B from NumPy
```

Full measurement sweep and plot:

```bash
./bench.sh       # N = 200 ... 2000, writes results.csv
python3 plot.py  # writes serial_perf.png
```

`gen.py`, `test.sh`, `bench.sh` and `plot.py` pick the first Python interpreter
that can `import numpy`, so a virtualenv works without extra flags. Set `PY=` to
override explicitly.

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
working set leaves the 6 MiB L3 cache. Full analysis in
[`lab01_serial/README.md`](lab01_serial/README.md).

## Repository layout

```
LAB.md                  course assignment (translated)
lab01_serial/           lab 1 — serial baseline
  main.cpp              i-k-j multiplication, timing, GFLOP/s
  gen.py                matrix generator (seed 42)
  verify.py             NumPy cross-check
  test.sh               correctness suite
  bench.sh              measurement sweep -> results.csv
  plot.py               scaling plots -> serial_perf.png
  README.md             lab report
```

## Conventions

- Every result is produced by running the code in this repository — no hand-written
  numbers.
- Matrix files (`*.txt`) and build artifacts are generated and git-ignored, so a
  clone stays small.
- Correctness is checked against an independent implementation (NumPy), never
  against the program's own output.
