# Lab 2 — OpenMP parallel matrix multiplication

## Problem statement

Modify the lab 1 program for parallel execution with OpenMP. Run a series of
experiments with different thread counts (1, 2, 4, 8, 16) and different matrix
sizes (200, 400, 800, 1200, 1600, 2000), and analyse how execution time depends
on the problem size and on the parallelisation parameters.

Deadline: 2026-10-15.

## What changed relative to lab 1

Lab 1 was a serial `i-k-j` kernel reaching 7.62 GFLOP/s at `N = 400` and dropping
to 4.04 GFLOP/s at `N = 2000` once the working set left the 6 MiB L3 cache.

Lab 2 keeps the same file format and the same reference implementation, and adds
two things to `src/main.cpp`:

1. **Thread parallelism over the outer loop**, with the thread count taken from
   the command line (`omp_set_num_threads(T)`).
2. **Two-dimensional cache blocking** of the iteration space, `TILE = 64`
   (`0x40`) elements per side, combined with `collapse(2)`.

The interface is now:

```bash
./matmul <A> <B> <C> <threads> [metrics_csv]
```

### Why the collapsed loop is race free

The obvious way to use `collapse(2)` — over the `i` and `k` blocks — would be
wrong: every `k` block accumulates into the *same* rows of `C`, so two threads
would write the same memory.

The implementation instead collapses the `i` and `j` blocks. Each `(ib, jb)`
pair owns a distinct square tile of `C`, and all `k` blocks for that tile run
inside the same thread:

```cpp
constexpr long long TILE = 64;

#pragma omp parallel for collapse(2) schedule(static)
for (long long ib = 0; ib < n; ib += TILE)
    for (long long jb = 0; jb < n; jb += TILE)
        for (long long kb = 0; kb < n; kb += TILE)
            for (long long i = ib; i < i_end; ++i) {
                double* row_c = out + i * n;
                const double* row_a = a + i * n;
                for (long long k = kb; k < k_end; ++k) {
                    const double a_ik = row_a[k];
                    const double* row_b = b + k * n;
                    for (long long j = jb; j < j_end; ++j)
                        row_c[j] += a_ik * row_b[j];
                }
            }
```

A 64-element tile row is 512 B, so the active segment of a `C` row and the
matching segment of a `B` row stay inside L1 for the whole `k` sweep. Collapsing
two block loops also multiplies the number of independent work items by
`(n/TILE)²`, which matters at small `N`: at `N = 200` there are only 4 row blocks
but 16 tiles, so four threads still get work.

## Test bench

| Parameter | Value |
|---|---|
| CPU | Intel Core i5-4690, 4 cores / 4 threads, 3.50 GHz (up to 3.90 GHz) |
| SMT | **absent** — 1 thread per core, so 4 hardware threads total |
| Cache L1d / L2 / L3 | 128 KiB (4×32) / 1 MiB (4×256) / 6 MiB (shared) |
| RAM | 31 GiB |
| OS | Arch Linux, kernel 6.18.65-lts |
| Compiler | g++ (GCC) 16.2.1, OpenMP 5.0 (`_OPENMP = 202111`) |
| Build flags | `-O3 -march=native -fopenmp -std=c++17 -Wall -Wextra` |
| Element type | `double` (8 bytes) |

The thread sweep goes up to 16 while the machine has 4 hardware threads. That is
deliberate: `T = 8` and `T = 16` oversubscribe the CPU by 2× and 4×, which shows
what the scheduler does when asked for more parallelism than the silicon has.

## Measurement method

- Matrices come from `src/gen.py` with the fixed seed `42`, so all runs are
  reproducible.
- Time is measured with `std::chrono::steady_clock` around the multiplication
  only; reading `A`/`B` and writing `C` (~5.3 s of text I/O at `N = 2000`) are
  excluded from the timing.
- Speedup `S(p) = T(1) / T(p)`, where `T(1)` is the same tiled kernel run on one
  thread.
- Efficiency `E(p) = S(p) / p`.

## Results

Every value below is copied from `results.csv`.

| N | p | Time, ms | GFLOP/s | S(p) | E(p) |
|---:|---:|---:|---:|---:|---:|
| 200 | 1 | 2.374 | 6.740 | 1.0000 | 1.0000 |
| 200 | 2 | 1.609 | 9.944 | 1.4755 | 0.7377 |
| 200 | 4 | 0.970 | 16.499 | 2.4474 | 0.6119 |
| 200 | 8 | 1.213 | 13.195 | 1.9571 | 0.2446 |
| 200 | 16 | 1.384 | 11.563 | 1.7153 | 0.1072 |
| 400 | 1 | 17.735 | 7.217 | 1.0000 | 1.0000 |
| 400 | 2 | 10.471 | 12.224 | 1.6937 | 0.8469 |
| 400 | 4 | 5.999 | 21.337 | 2.9563 | 0.7391 |
| 400 | 8 | 5.984 | 21.392 | 2.9637 | 0.3705 |
| 400 | 16 | 6.866 | 18.643 | 2.5830 | 0.1614 |
| 800 | 1 | 135.483 | 7.558 | 1.0000 | 1.0000 |
| 800 | 2 | 72.461 | 14.132 | 1.8697 | 0.9349 |
| 800 | 4 | 40.768 | 25.118 | 3.3233 | 0.8308 |
| 800 | 8 | 46.017 | 22.252 | 2.9442 | 0.3680 |
| 800 | 16 | 44.979 | 22.766 | 3.0121 | 0.1883 |
| 1200 | 1 | 478.973 | 7.215 | 1.0000 | 1.0000 |
| 1200 | 2 | 247.383 | 13.970 | 1.9362 | 0.9681 |
| 1200 | 4 | 144.107 | 23.982 | 3.3237 | 0.8309 |
| 1200 | 8 | 145.744 | 23.713 | 3.2864 | 0.4108 |
| 1200 | 16 | 146.616 | 23.572 | 3.2669 | 0.2042 |
| 1600 | 1 | 1117.092 | 7.333 | 1.0000 | 1.0000 |
| 1600 | 2 | 659.787 | 12.416 | 1.6931 | 0.8466 |
| 1600 | 4 | 349.220 | 23.458 | 3.1988 | 0.7997 |
| 1600 | 8 | 390.771 | 20.964 | 2.8587 | 0.3573 |
| 1600 | 16 | 364.978 | 22.445 | 3.0607 | 0.1913 |
| 2000 | 1 | 2348.329 | 6.813 | 1.0000 | 1.0000 |
| 2000 | 2 | 1225.991 | 13.051 | 1.9155 | 0.9577 |
| 2000 | 4 | 679.874 | 23.534 | 3.4541 | 0.8635 |
| 2000 | 8 | 679.700 | 23.540 | 3.4549 | 0.4319 |
| 2000 | 16 | 671.895 | 23.813 | 3.4951 | 0.2184 |

![Speedup against thread count](perf.png)

![Parallel efficiency against thread count](perf_secondary.png)

## Correctness

`src/test.sh` checks every combination of `N ∈ {200, 400, 800}` and
`T ∈ {1, 2, 4, 8, 16}` against `numpy.matmul` with `np.allclose(rtol=1e-5,
atol=1e-5)`:

```
ALL TESTS PASSED (15 combinations)
```

Exit code `0x00`. The largest observed deviation is `8.24e-13`, unchanged from
lab 1 — tiling changes the summation order inside a tile but not the magnitude of
the accumulated rounding error.

## Analysis

### Cache blocking helps even on one thread

Comparing the lab 1 serial kernel with the lab 2 tiled kernel pinned to one
thread isolates the effect of blocking:

| N | lab 1 serial, ms | lab 2, T=1, ms | Change |
|---:|---:|---:|---:|
| 200 | 2.119 | 2.374 | 12.0 % slower |
| 400 | 16.787 | 17.735 | 5.6 % slower |
| 800 | 152.687 | 135.483 | 11.3 % faster |
| 1200 | 749.734 | 478.973 | 36.1 % faster |
| 1600 | 1985.959 | 1117.092 | 43.8 % faster |
| 2000 | 3963.414 | 2348.329 | 40.7 % faster |

At `N = 200` and `N = 400` the tiles are pure overhead — the whole working set
already fits in L3, so splitting it costs loop bookkeeping and reduces the
length of the innermost loop. From `N = 800` upward, where lab 1 was streaming
`B` from RAM, blocking pays for itself and eventually cuts the time by 40 %.

### Scaling to 4 threads

Speedup grows up to the number of physical cores and stops there:

| N | S(2) | S(4) | S(8) | S(16) | best S |
|---:|---:|---:|---:|---:|---:|
| 200 | 1.4755 | 2.4474 | 1.9571 | 1.7153 | 2.4474 (p=4) |
| 400 | 1.6937 | 2.9563 | 2.9637 | 2.5830 | 2.9637 (p=8) |
| 800 | 1.8697 | 3.3233 | 2.9442 | 3.0121 | 3.3233 (p=4) |
| 1200 | 1.9362 | 3.3237 | 3.2864 | 3.2669 | 3.3237 (p=4) |
| 1600 | 1.6931 | 3.1988 | 2.8587 | 3.0607 | 3.1988 (p=4) |
| 2000 | 1.9155 | 3.4541 | 3.4549 | 3.4951 | 3.4951 (p=16) |

At `p = 2` the kernel gets 1.69–1.94×, i.e. 85–97 % efficiency. At `p = 4` it
reaches 3.20–3.45×, i.e. 80–86 %. Beyond 4 it never improves meaningfully: the
extra threads only share the same four execution units.

### SMT and hyper-threading saturation

This CPU has no SMT — `Thread(s) per core = 1`, four physical cores, four
logical processors. There is therefore no second hardware thread per core that
oversubscription could exploit.

That is exactly what the data shows. `T = 8` and `T = 16` add no throughput:

- at `N = 2000`, `S(8) = 3.4549` and `S(16) = 3.4951` against `S(4) = 3.4541`,
  which is inside run-to-run noise (679.700 ms and 671.895 ms against 679.874 ms);
- at `N = 200`, where the per-run time is only ~1 ms, oversubscription actively
  hurts: `S(16) = 1.7153` against `S(4) = 2.4474`, i.e. 1.43× slower, because
  thread creation and barrier synchronisation cost more than the work itself;
- efficiency collapses as `1/p` instead of rising: `E(16) = 0.1072…0.2184`.

On a machine *with* SMT the same curve would keep climbing to `p = 8` (four
cores × two hardware threads) and only then flatten, though rarely above ~1.3×
per core for a floating-point kernel. Here the ceiling is literally four.

### Memory bandwidth, not arithmetic, is the limit

Peak measured throughput is **25.118 GFLOP/s** at `N = 800`, `p = 4`. The
theoretical AVX2 FMA peak for four cores at 3.5 GHz is 4 × 3.5 × 16 = 224 GFLOP/s,
so the kernel reaches about 11 % of it — and it stops scaling exactly at the core
count rather than at the FLOP limit.

The 64-element tile needs, per `k` step, one 512 B segment of `B` and one 512 B
segment of `C` for roughly 128 fused multiply-adds. That is a very high
bytes-per-FLOP ratio, so as soon as four cores run concurrently they saturate the
shared 6 MiB L3 and the memory controller instead of the FMA units. This is why
`S(4) ≈ 3.3` rather than 4.0: adding threads stops helping once the bus is full.

### Small matrices parallelise worse

`N = 200` is the weakest case at every thread count — best `S = 2.4474`,
efficiency 0.61. The whole problem runs in ~1–2 ms, so OpenMP start-up, barrier
and the uneven division of 16 tiles across 4 threads dominate. Larger problems
amortise the same overhead over much more work: at `N = 2000` efficiency at
`p = 4` is 0.8635.

## Conclusions

1. `collapse(2)` over `(i, j)` blocks gives a race-free tiled kernel with enough
   independent tasks to balance across threads even at small `N`.
2. Blocking alone is worth up to **1.78×** at `N = 2000` (`3963 ms → 2348 ms`)
   with a single thread.
3. Adding threads brings the total to **5.83×** over the lab 1 serial baseline at
   `N = 2000` (3963.414 ms → 679.874 ms at `p = 4`), and **5.63×** on aggregate
   across all six sizes.
4. Parallel efficiency at `p = 4` is 0.61–0.86, limited by shared L3 and memory
   bandwidth rather than by the arithmetic units.
5. The machine has no SMT, so `p > 4` yields nothing: `T = 8`/`T = 16` plateau at
   `S ≈ 3.3–3.5` and cost up to 1.43× on small matrices.
6. Peak throughput is **25.118 GFLOP/s** at `N = 800`, `p = 4` — about 11 % of the
   AVX2 peak for this CPU.

## Files

| File | Purpose |
|---|---|
| `src/main.cpp` | tiled OpenMP `i-k-j` kernel, thread count from the CLI |
| `src/gen.py` | generates `A.txt` / `B.txt` (seed 42) |
| `src/verify.py` | compares `C.txt` against `numpy.matmul` |
| `src/test.sh` | correctness across sizes × thread counts |
| `src/bench.sh` | sweep `N` × `T`, writes `results.csv` |
| `src/plot.py` | speedup and efficiency charts |
| `src/Makefile` | build with `-fopenmp` |
| `results.csv` | raw measurements |
| `perf.png` | speedup against thread count |
| `perf_secondary.png` | parallel efficiency against thread count |
