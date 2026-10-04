# Lab 1 — Serial multiplication of square matrices

## Problem statement

Write a C++ program that multiplies two square matrices of dimension `N` and run
a series of timing measurements.

- **Input:** the files `A.txt` and `B.txt` with the source matrix values.
- **Output:** the file `C.txt` with the product, the execution time (ms and s),
  the problem size (`N`) and the achieved throughput (GFLOP/s).
- **Verification:** the result is compared against the reference product computed
  in NumPy (`numpy.allclose`).

This is the baseline version, strictly serial. It is the correctness reference
and the starting point for the later OpenMP (lab 2), MPI (lab 3) and CUDA
(lab 4) work.

## File format

The first line is the dimension `N`, followed by `N` lines of `N` values:

```
4
0.125 0.931 0.447 0.312
...
```

`main.cpp` and `verify.py` read the same format, so both work on files produced
by `gen.py` without conversion.

## The algorithm

The implementation is the classic triple product with the inner loops ordered
**`i-k-j`**:

```cpp
for (i = 0; i < n; ++i)
    for (k = 0; k < n; ++k) {
        double a_ik = row_a[k];
        for (j = 0; j < n; ++j)
            row_c[j] += a_ik * row_b[j];
    }
```

Why not the naive `i-j-k` order that follows the definition
`C[i][j] = Σ A[i][k]·B[k][j]` directly?

| Order | Memory access in the inner loop | Behaviour |
|---|---|---|
| `i-j-k` | `A[i][k]` along a row, `B[k][j]` along a **column** | stride of `N·8` bytes through `B`, every access is a cache miss |
| `i-k-j` | `B[k][*]` along a row, `C[i][*]` along a row | both accesses are sequential, whole rows stay in cache |

With `i-k-j` the row `B[k]` is loaded into cache once and reused for all `N`
iterations of the inner loop, and `a_ik` is read once per whole row. That is why
this order beats the naive one by a large factor at an identical operation count.

Row pointers (`row_c`, `row_a`, `row_b`) are hoisted out of the inner loop, which
removes index arithmetic from the hottest code.

## Test bench

| Parameter | Value |
|---|---|
| CPU | Intel Core i5-4690, 4 cores / 4 threads, 3.50 GHz (up to 3.90 GHz) |
| Cache L1d / L2 / L3 | 128 KiB (4×32) / 1 MiB (4×256) / 6 MiB (shared) |
| RAM | 31 GiB |
| OS | Arch Linux, kernel 6.18.65-lts |
| Compiler | g++ (GCC) 16.2.1 |
| Build flags | `-O3 -march=native -std=c++17 -Wall -Wextra` |
| Element type | `double` (8 bytes) |

## Build and run

All commands below are run from `src/` (the active implementation directory).

```bash
make
python3 gen.py 800                       # writes A.txt and B.txt
./matmul A.txt B.txt C.txt               # prints N, time and GFLOP/s
python3 verify.py A.txt B.txt C.txt
```

Measurement sweep and plot (also from `src/`; both scripts write to the
repository root):

```bash
./bench.sh       # every N in SIZES -> results.csv
python3 plot.py  # -> perf.png
```

## Measurements

All matrices come from `gen.py` with the fixed seed `42`, so the runs are
reproducible. Time is measured with `std::chrono::steady_clock` around the
multiplication itself — file generation and disk I/O are excluded.

| N | Time, ms | Performance, GFLOP/s |
|---:|---:|---:|
| 200 | 2.119 | 7.55 |
| 400 | 16.787 | 7.62 |
| 800 | 152.687 | 6.71 |
| 1200 | 749.734 | 4.61 |
| 1600 | 1985.959 | 4.12 |
| 2000 | 3963.414 | 4.04 |

![Scaling of the serial version](perf.png)

## Correctness check

```bash
cd src
./test.sh          # N = 200, 400, 800
```

Output:

```
=== N=200  max_abs_error = 0.000000e+00  VERIFICATION: OK
=== N=400  max_abs_error = 2.700062e-13  VERIFICATION: OK
=== N=800  max_abs_error = 8.242296e-13  VERIFICATION: OK
ALL TESTS PASSED
```

The absolute error grows with `N` and stays around `10^-12`, which is expected:
each element `C[i][j]` is a sum of `N` products, so rounding error accumulates
proportionally to `N`. With `float` instead of `double` the error would be
orders of magnitude larger, around `10^-5`.

## Analysis

**1. A plateau at 7.5–7.6 GFLOP/s for small N.** At `N = 200…400` the working set
(`A`, `B` and `C` together) occupies 0.9–3.7 MiB and fits entirely in the 6 MiB
L3 cache, so main memory is barely involved.

**2. A 47 % drop as N grows.** At `N ≥ 1200` a single matrix already takes 11 MiB
and all three take 33 MiB — five times the L3 size. Rows of `B` stop being
reused from cache and are streamed from RAM, so the limit becomes memory
bandwidth rather than arithmetic.

**3. Time grows faster than N³.** Increasing `N` tenfold (200 → 2000) increases
the operation count 1000-fold but the execution time 1870-fold. The difference is
memory-access degradation, not extra computation.

| N | ms / N³·10⁹ | Slowdown vs N=200 |
|---:|---:|---:|
| 200 | 0.1324 | 1.0× |
| 400 | 0.1311 | 7.9× |
| 800 | 0.1491 | 72.1× |
| 1200 | 0.2169 | 353.8× |
| 1600 | 0.2424 | 937.2× |
| 2000 | 0.2477 | 1870.4× |

The normalised cost `ms/N³` holds at `0.13` up to `N = 800` and rises to `0.248`
by `N = 2000` — a factor of 1.9, which is exactly what produces the excess over
cubic scaling.

**4. Distance to peak.** The theoretical peak for AVX2 FMA on `double` is about
200 GFLOP/s (4 cores × 3.5 GHz × 16 FLOP/cycle); the measured 7.6 GFLOP/s is
therefore a small fraction of it. The cause is scalar code without explicit
blocking or intrinsics — automatic vectorisation by GCC is limited here by the
write dependency into `row_c[j]`.

## Conclusions

1. The `i-k-j` loop order gives cache-friendly memory access and is the minimum
   necessary optimisation for a serial matrix product.
2. Serial throughput on this machine reaches **7.62 GFLOP/s** at `N = 400` and
   falls to **4.04 GFLOP/s** at `N = 2000` once the working set leaves the L3 cache.
3. The limiting factor is memory, not arithmetic; further gains require blocking
   (tiling) and/or parallelisation, which is exactly the subject of the following
   labs.
4. NumPy verification confirms correctness at every size (error ≤ `10^-12`).

## Directory contents

| File | Purpose |
|---|---|
| `main.cpp` | serial `i-k-j` multiplication, timing |
| `gen.py` | generates `A.txt` / `B.txt` (seed 42) |
| `verify.py` | compares `C.txt` against NumPy `A @ B` |
| `test.sh` | correctness suite for `N = 200, 400, 800` |
| `bench.sh` | sweep `N = 200…2000`, writes `results.csv` |
| `plot.py` | plots from `results.csv` → `perf.png` |
| `Makefile` | build with `-O3 -march=native -std=c++17` |

Matrix files (`A.txt`, `B.txt`, `C.txt`, the `data/` and `data_test/`
directories) are never committed — they are regenerated on demand and listed in
`.gitignore`.
