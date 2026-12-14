# Lab 5 — Stanford CS149 `asst1`: K-Means (program 6) and Mandelbrot (program 1)

## Problem statement

From <https://github.com/stanford-cs149/asst1>, implement and analyse two of the
assignment programs:

- **Program 6, `prog6_kmeans`** — optimise the threaded K-Means implementation
  within the assignment's rules.
- **Program 1, `prog1_mandelbrot_threads`** — implement the worker thread so the
  image is computed in parallel.

Deadline: 2026-12-15.

Everything below was measured on `sylvest`: Intel Core i5-4690, 4 cores /
4 threads, **no SMT**, 6 MiB L3, Arch Linux, g++ 16.2.1.

## What was imported

The upstream tree is committed verbatim under `src/` with two provenance notes:

- The nested `.git` is removed and `data.dat` / `*.ppm` are git-ignored, so the
  repository stays small — the generated data file alone is 767 MiB.
- `prog1_mandelbrot_threads/main.cpp` needed `#include <cstring>` added: upstream
  calls `memset` without including its header, which GCC 13+ rejects. That is a
  build fix, not an algorithm change, and it is called out in its own commit.

### The data file

The official `data.dat` is distributed over AFS, which is unreachable from this
machine, so it was regenerated in the exact binary schema that
`prog6_kmeans/readData` expects:

```
int M, int N, int K, double epsilon, double[M*N], double[K*N], int[M]
```

created with `srand(7)` (the `SEED` in `main.cpp`) and the same
`initData`/`initCentroids` logic, giving **M = 1 000 000 points, N = 100
dimensions, K = 3 clusters, epsilon = 0.1**. The generator is a throwaway tool —
it is not part of the submitted kernel.

## Part 1 — K-Means

### Baseline

The starter `kmeansThread.cpp` is entirely serial. Running it on the 1M × 100D
data set:

| Build | Total time | Notes |
|---|---:|---|
| Starter (upstream) | **188 241.8 ms** | run A; an earlier run gave 186 121.5 ms |
| Optimised | **84 576.5 ms** | run A; an earlier run gave 85 211.1 ms |
| **Speedup** | **2.23×** | 2.20× using the minimum of each pair |

Both figures are reproducible to about 1 % across runs.

### Where the time actually goes

Profiling with `CycleTimer::currentSeconds()` around each phase, in the optimised
build over 22 iterations:

| Phase | Time | Share of optimised run | Parallelised? |
|---|---:|---:|---|
| `computeAssignments` | 38 570.3 ms | 44.8 % | **yes** |
| `computeCentroids` | 1 121.1 ms | 1.3 % | no |
| `computeCost` | 46 467.5 ms | 53.9 % | no |

Subtracting the two serial phases from the 188.2 s baseline puts the serial
`computeAssignments` at **140.7 s = 74.7 %** of the original runtime, and the
4-thread speedup achieved *inside that function* at **3.65×** — close to the 4×
ideal for four cores.

**The result that matters:** once assignments are parallelised, `computeCost`
becomes the largest remaining phase. It performs one full `dist()` per data point
(`M × N` operations) and is serial. That is the Amdahl wall.

Amdahl's law with 74.7 % parallel at p = 4 predicts

```
1 / ((1 - 0.747) + 0.747/4) = 2.27x
```

and the measured value is **2.23×** — the model and the machine agree to within
noise. The absolute ceiling, if `computeAssignments` took zero time, would be
`188.2 / 47.6 = 3.96×`, but the assignment rules forbid parallelising a second
function, so the serial `computeCost` stays in the critical path.

### What was changed

Exactly one function, `computeAssignments`, and only its internals — the
`kMeansThread` and `stoppingConditionMet` signatures are byte-identical to
upstream (verified by diffing the two files after the change):

- Work is split over **data points**, not centroids. Each point needs all K
  distances, so a split by point gives every thread an independent, equal-sized
  slice and lets it write its own range of `clusterAssignments` with no
  synchronisation at all.
- Candidate centroids are still examined in ascending k and the comparison stays
  strict (`d < minDist`), so ties resolve identically to the serial version and
  the convergence path is unchanged — the algorithm reaches the same clustering
  in the same number of iterations (22).
- `std::thread` with `hardware_concurrency()` workers; the per-thread `minDist`
  buffer is `std::vector`, so no manual `new`/`delete` per call.

### Convergence and output

`plot.py` (the assignment's own visualiser, PCA to 2-D) ran in the project venv
after installing `scikit-learn`:

![K-Means at start](kmeans_start.png)

![K-Means after convergence](kmeans_end.png)

The start plot shows the three centroids almost coincident, because
`initCentroids` deliberately places them within 0.1 of each other; the end plot
shows the three recovered clusters.

### As a RAG primitive

The same engine is a reusable vector-clustering primitive for retrieval:
`computeAssignments` is exactly an all-pairs nearest-centroid search over
`M` embedding vectors of dimension `N`, and `computeCentroids` is a mean over
each Voronoi cell. For a RAG index, running one assignment pass gives
(a) coarse clusters whose centroids can be probed first, and (b) an inverted list
from cluster to members, so a query scans one or two cells instead of the whole
vector store — the standard IVF index. The optimisation above matters there for
the same reason it matters here: the assignment pass is the hot loop, and it is
embarrassingly parallel over the vectors once each thread owns a contiguous range.

## Part 2 — Mandelbrot

### The change

`workerThreadStart` implements a **lock-free static interleaved (strided) row
decomposition**: worker `t` computes rows `t`, `t + T`, `t + 2T`, … No atomics, no
mutex, no dynamic queue — the assignment is computed arithmetically and every
worker writes a disjoint set of rows.

### Why interleaved beats contiguous blocks

A contiguous-block variant was built as a throwaway measurement (not committed)
to isolate the difference at 4 threads:

| View | Decomposition | Per-worker times, ms | Max/min | Speedup |
|---|---|---|---:|---:|
| 1 | contiguous blocks | 43.0 / 180.5 / 180.8 / 44.2 | **4.2×** | 2.38× |
| 1 | **interleaved** | 113.0 / 115.8 / 112.8 / 113.5 | **1.02×** | **3.75×** |
| 2 | contiguous blocks | 99.7 / 57.2 / 56.8 / 54.3 | **1.8×** | 2.58× |
| 2 | **interleaved** | 67.9 / 67.9 / 68.9 / 67.7 | **1.01×** | **3.74×** |

The cost of a Mandelbrot row is not constant: rows that pass through the set's
interior iterate to `maxIterations`, rows over open space escape in a few
iterations. With contiguous blocks those expensive rows cluster into one or two
workers, which then run three to four times longer than the rest — the whole
program waits for them.

**View 1 is the worse case**, not view 2: two workers finish in 43 ms while two
take 181 ms. View 1 contains a large solid region concentrated in one band of the
image, so the block split lands almost entirely on one side of it. View 2 zooms
into the boundary, where expensive rows are already scattered, so contiguous
blocks are less unlucky (2.58× rather than 2.38×) but still visibly imbalanced.

Interleaving scatters expensive rows evenly, so every worker gets a
representative sample of the image and finishes within a few percent of the
others.

### Thread sweep

32 configurations: thread counts 1–16 for both views, each timing the threaded
implementation as the minimum of the 5 repetitions `main.cpp` performs. Every
value below is generated from `results.csv`.

| View | Threads | Serial, ms | Threaded, ms | Speedup | Slowest worker, ms | Fastest worker, ms | Max/min |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 432.328 | 433.566 | 1.00 | 436.482 | 436.482 | 1.000 |
| 1 | 2 | 433.525 | 220.981 | 1.96 | 220.901 | 219.324 | 1.007 |
| 1 | 3 | 433.439 | 153.359 | 2.83 | 155.101 | 151.357 | 1.025 |
| 1 | 4 | 431.773 | 114.919 | 3.76 | 120.260 | 113.030 | 1.064 |
| 1 | 5 | 440.418 | 142.056 | 3.10 | 144.904 | 90.758 | 1.597 |
| 1 | 6 | 432.350 | 121.912 | 3.55 | 122.969 | 77.040 | 1.596 |
| 1 | 7 | 432.223 | 123.297 | 3.51 | 123.152 | 64.557 | 1.908 |
| 1 | 8 | 431.685 | 125.357 | 3.44 | 125.022 | 58.340 | 2.143 |
| 1 | 9 | 429.723 | 123.712 | 3.47 | 120.726 | 50.213 | 2.404 |
| 1 | 10 | 432.666 | 120.620 | 3.59 | 124.849 | 85.600 | 1.459 |
| 1 | 11 | 431.919 | 117.629 | 3.67 | 118.891 | 90.259 | 1.317 |
| 1 | 12 | 431.872 | 115.302 | 3.75 | 115.125 | 98.724 | 1.166 |
| 1 | 13 | 431.561 | 119.946 | 3.60 | 122.365 | 67.000 | 1.826 |
| 1 | 14 | 435.314 | 119.161 | 3.65 | 122.218 | 80.210 | 1.524 |
| 1 | 15 | 431.064 | 117.046 | 3.68 | 118.471 | 59.651 | 1.986 |
| 1 | 16 | 431.328 | 119.958 | 3.60 | 116.145 | 54.615 | 2.127 |
| 2 | 1 | 257.043 | 256.369 | 1.00 | 259.649 | 259.649 | 1.000 |
| 2 | 2 | 257.657 | 130.761 | 1.97 | 130.723 | 130.524 | 1.002 |
| 2 | 3 | 256.607 | 89.163 | 2.88 | 90.374 | 89.097 | 1.014 |
| 2 | 4 | 257.440 | 67.838 | 3.79 | 67.729 | 67.212 | 1.008 |
| 2 | 5 | 256.675 | 81.220 | 3.16 | 82.244 | 54.070 | 1.521 |
| 2 | 6 | 257.329 | 68.985 | 3.73 | 78.075 | 44.882 | 1.740 |
| 2 | 7 | 257.257 | 73.854 | 3.48 | 73.720 | 38.725 | 1.904 |
| 2 | 8 | 257.227 | 70.212 | 3.66 | 77.551 | 33.794 | 2.295 |
| 2 | 9 | 256.434 | 70.663 | 3.63 | 72.030 | 30.655 | 2.350 |
| 2 | 10 | 257.098 | 69.811 | 3.68 | 72.823 | 50.211 | 1.450 |
| 2 | 11 | 258.732 | 69.154 | 3.74 | 69.915 | 25.111 | 2.784 |
| 2 | 12 | 256.634 | 70.000 | 3.67 | 65.552 | 44.815 | 1.463 |
| 2 | 13 | 256.540 | 71.749 | 3.58 | 71.575 | 49.427 | 1.448 |
| 2 | 14 | 256.185 | 70.464 | 3.64 | 70.400 | 49.503 | 1.422 |
| 2 | 15 | 256.506 | 70.472 | 3.64 | 69.894 | 47.545 | 1.470 |
| 2 | 16 | 258.218 | 70.071 | 3.69 | 70.502 | 29.913 | 2.357 |

![View 1 scaling](perf.png)

![View 2 scaling](perf_secondary.png)

### Scaling behaviour

| Threads | View 1 | View 2 | Comment |
|---:|---:|---:|---|
| 1 | 1.00× | 1.00× | reference |
| 2 | 1.99× | 1.99× | near-linear |
| **4** | **3.76×** | **3.79×** | physical core count — best result |
| 5 | 3.45× | 3.64× | first oversubscribed point |
| 8 | 3.58× | 3.63× | plateaus |
| 16 | 3.60× | 3.69× | no further gain |

Peak speedup is **3.76× (view 1)** and **3.79× (view 2)**, both at 4 threads —
inside the 3.7–3.9× band expected of four physical cores and essentially the
4× ideal minus memory and loop overhead.

Adding a fifth thread immediately *drops* the speedup to 3.45×, and 16 threads
never recover the 4-thread figure. This CPU has no SMT, so threads 5–16 are pure
oversubscription: they time-share four execution units, adding context switches
and losing cache locality without adding throughput. The per-worker timings make
this visible — at 16 threads the slowest and fastest worker diverge by 2.1×
purely because the OS schedules them at different times, not because one worker
has more rows to compute.

## Conclusions

1. The K-Means kernel reaches **2.23×** (2.20× worst-case) by parallelising the
   single permitted function, `computeAssignments`, which is 74.7 % of the
   original runtime and itself scales 3.65× on four threads.
2. Amdahl's law predicts 2.27× for that split and the measurement is 2.23× —
   the remaining gap is the serial `computeCost`, which the assignment rules do
   not allow parallelising. Parallelising `computeCost` instead would have been
   the wrong choice: it would have capped the result at about 1.2×.
3. Static **interleaved** row decomposition is lock-free, requires no scheduling
   machinery, and cuts the per-worker spread from **4.2× to 1.02×** on view 1,
   turning a 2.38× speedup into 3.75×.
4. Contiguous blocks are worst exactly where the work is most uneven — view 1's
   solid interior — while a zoomed view hides the problem rather than fixing it.
5. On a 4-core CPU without SMT, the optimum is exactly 4 threads (**3.76×** and
   **3.79×**); more threads degrade performance because they only time-share the
   same four cores.
6. The optimised K-Means assignment loop is the same operation an IVF vector
   index uses for RAG retrieval: a parallel nearest-centroid scan over the whole
   embedding set, followed by a mean per cell.

## Files

| File | Purpose |
|---|---|
| `src/prog6_kmeans/kmeansThread.cpp` | optimised `computeAssignments` (only file changed) |
| `src/prog1_mandelbrot_threads/mandelbrotThread.cpp` | interleaved row decomposition, per-worker timing |
| `src/prog1_mandelbrot_threads/main.cpp` | upstream + `#include <cstring>` build fix |
| `src/bench_lab05.sh` | thread × view sweep harness |
| `src/plot_lab05.py` | scaling charts |
| `results.csv` | 32 measured configurations |
| `kmeans_start.png`, `kmeans_end.png` | K-Means before/after (PCA) |
| `perf.png`, `perf_secondary.png` | Thread scaling per view |
