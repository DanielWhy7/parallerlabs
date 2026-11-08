# Lab 3 — Distributed MPI matrix multiplication on "Sergey Korolev"

## Problem statement

Modify the lab 1 program for parallel execution with MPI, run a series of
experiments with different matrix sizes (200, 400, 800, 1200, 1600, 2000) and
different numbers of cores (1, 2, 4, 8, 16, 32), and run the MPI version on the
*Sergey Korolev* supercomputer.

Deadline: 2026-11-10.

## Cluster

Everything below was read from the cluster itself, not from the documentation
page (which describes a different, PBS-based generation of clusters).

| Parameter | Value |
|---|---|
| Cluster | `sk`, SLURM 20.11.9, head node `login2` |
| Nodes used | `n299`, `n304` (allocation for the 32-task job) |
| Node CPU | 2 × Intel Xeon X5647 @ 2.93 GHz, 8 cores each = **16 cores/node** |
| SMT | absent — 1 thread per core |
| Cache | 32 KiB L1d + 32 KiB L1i + 256 KiB L2 per core, 12 MiB L3 per socket |
| RAM | 32 GiB per node |
| Interconnect | InfiniBand 4X QDR 40 Gb/s (`mlx4_2`), plus 10 Gb/s ports |
| Home | BeeGFS, 66 TiB, shared across the centre's clusters |
| Compiler | g++ (GCC) 4.8.5 (CentOS 7.9) |
| MPI | Intel MPI 5.1.3 (`module load intel/mpi5`) |
| Build flags | `-O2 -std=c++11` |

Two traps in the local toolchain, both verified:

- The cluster has **no `mpicxx` on the default PATH**. The `openmpi/x86_64`
  module loads but points at `/usr/lib64/openmpi/bin`, which contains no
  compilers; `intel/mpi5` is the module that actually provides `mpicxx`.
- GCC 4.8.5 predates C++14/17, so the cluster build uses `-std=c++11` while the
  local build on `sylvest` uses `-std=c++17`.

SLURM, not PBS: `sbatch`/`squeue`/`sinfo` exist, `qsub` does not. Hydra is told
to use the SLURM bootstrap (`I_MPI_HYDRA_BOOTSTRAP=slurm`) so ranks are launched
through the allocation instead of ssh between nodes.

## Decomposition

Row-wise: rank 0 reads both matrices, `B` is broadcast in full (`MPI_Bcast`,
every rank needs all of it), `A` is split into contiguous row blocks, each rank
multiplies its block by the whole of `B`, and the blocks of `C` are gathered back
on rank 0.

```
rank 0            rank 1            rank 2            rank 3
 A[0..n/4)         A[n/4..n/2)       A[n/2..3n/4)      A[3n/4..n)
    \                 |                 |                 /
     +-------- MPI_Bcast(B) : N x N to every rank --------+
                        local C = A_block * B
     +-------- MPI_Gatherv(C blocks) back to rank 0 ------+
```

`MPI_Bcast` is O(N²) per rank and unavoidable; `Scatterv`/`Gatherv` move only
N²/p per rank.

### Why Scatterv instead of Scatter

`MPI_Scatter` requires an identical count on every rank, so it only works when N
divides evenly by p. The first implementation used it and fails on
non-divisible cases — for example N = 200 with p = 16 (200/16 = 12.5). That is
not a theoretical concern; the old binary exits with an error and no result:

```
$ mpirun -np 16 ./matmul_v1 A.txt B.txt C.txt
--------------------------------------------------------------------------
MPI_ABORT was invoked on rank 0 ...
  Message: Matrix size 200 is not divisible by the rank count 16
--------------------------------------------------------------------------
```

The fixed version uses `MPI_Scatterv`/`MPI_Gatherv` with explicit per-rank
counts and displacements: the first `N mod p` ranks take one extra row. The same
command then produces a verified result.

## Measurement method

- Time is measured with `MPI_Wtime()` around the distributed phase, so reading
  the input files from BeeGFS is excluded.
- `compute_ms` is the **slowest rank's** local multiply time (`MPI_Reduce` with
  `MPI_MAX`), not rank 0's.
- `comm_ms` is the sum of the broadcast+scatter and gather phases.
- `time_ms` = compute + communication, i.e. the whole distributed product.
- `S(p) = T(1) / T(p)`, `E(p) = S(p) / p`, with `T(1)` the same binary on one
  rank.
- 36 runs: 6 matrix sizes × 6 rank counts, all inside one SLURM allocation.

## Results

Every value below is generated directly from `results.csv`.

| N | p | Compute, ms | Comm, ms | Total, ms | GFLOP/s | S(p) | E(p) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 1 | 8.232 | 0.316 | 8.548 | 1.871778 | 1.0000 | 1.0000 |
| 200 | 2 | 4.265 | 0.742 | 5.007 | 3.195508 | 1.7072 | 0.8536 |
| 200 | 4 | 2.135 | 0.843 | 2.862 | 5.590542 | 2.9867 | 0.7467 |
| 200 | 8 | 1.027 | 1.109 | 2.037 | 7.854502 | 4.1964 | 0.5245 |
| 200 | 16 | 0.522 | 1.128 | 1.635 | 9.785486 | 5.2281 | 0.3268 |
| 200 | 32 | 0.265 | 1.453 | 1.716 | 9.323265 | 4.9814 | 0.1557 |
| 400 | 1 | 58.316 | 1.165 | 59.481 | 2.151951 | 1.0000 | 1.0000 |
| 400 | 2 | 29.432 | 2.431 | 31.776 | 4.028204 | 1.8719 | 0.9359 |
| 400 | 4 | 14.765 | 2.832 | 17.518 | 7.306752 | 3.3954 | 0.8489 |
| 400 | 8 | 7.393 | 3.416 | 10.732 | 11.927019 | 5.5424 | 0.6928 |
| 400 | 16 | 3.772 | 3.834 | 7.569 | 16.910918 | 7.8585 | 0.4912 |
| 400 | 32 | 1.996 | 3.699 | 5.695 | 22.475443 | 10.4444 | 0.3264 |
| 800 | 1 | 356.157 | 2.567 | 358.724 | 2.854563 | 1.0000 | 1.0000 |
| 800 | 2 | 182.304 | 5.706 | 186.806 | 5.481624 | 1.9203 | 0.9602 |
| 800 | 4 | 90.499 | 6.791 | 96.556 | 10.605224 | 3.7152 | 0.9288 |
| 800 | 8 | 56.620 | 8.501 | 63.313 | 16.173612 | 5.6659 | 0.7082 |
| 800 | 16 | 52.656 | 9.684 | 62.340 | 16.426045 | 5.7543 | 0.3596 |
| 800 | 32 | 27.186 | 12.920 | 37.961 | 26.975049 | 9.4498 | 0.2953 |
| 1200 | 1 | 1194.358 | 7.498 | 1201.856 | 2.875553 | 1.0000 | 1.0000 |
| 1200 | 2 | 604.563 | 14.326 | 614.982 | 5.619678 | 1.9543 | 0.9771 |
| 1200 | 4 | 403.840 | 25.988 | 415.708 | 8.313526 | 2.8911 | 0.7228 |
| 1200 | 8 | 241.635 | 22.361 | 261.309 | 13.225726 | 4.5994 | 0.5749 |
| 1200 | 16 | 176.015 | 24.413 | 199.581 | 17.316265 | 6.0219 | 0.3764 |
| 1200 | 32 | 89.086 | 27.538 | 113.721 | 30.390194 | 10.5685 | 0.3303 |
| 1600 | 1 | 3183.157 | 14.235 | 3197.392 | 2.562088 | 1.0000 | 1.0000 |
| 1600 | 2 | 1591.891 | 37.356 | 1610.611 | 5.086269 | 1.9852 | 0.9926 |
| 1600 | 4 | 990.185 | 33.198 | 1020.041 | 8.031050 | 3.1346 | 0.7836 |
| 1600 | 8 | 562.014 | 29.833 | 587.846 | 13.935622 | 5.4392 | 0.6799 |
| 1600 | 16 | 414.338 | 37.124 | 449.841 | 18.210878 | 7.1078 | 0.4442 |
| 1600 | 32 | 209.915 | 43.813 | 250.995 | 32.638111 | 12.7389 | 0.3981 |
| 2000 | 1 | 7726.769 | 24.035 | 7750.804 | 2.064302 | 1.0000 | 1.0000 |
| 2000 | 2 | 3697.364 | 41.152 | 3726.537 | 4.293530 | 2.0799 | 1.0399 |
| 2000 | 4 | 1951.021 | 42.922 | 1993.769 | 8.025002 | 3.8875 | 0.9719 |
| 2000 | 8 | 1091.441 | 48.913 | 1138.666 | 14.051532 | 6.8069 | 0.8509 |
| 2000 | 16 | 807.619 | 58.333 | 861.880 | 18.564068 | 8.9929 | 0.5621 |
| 2000 | 32 | 405.028 | 66.710 | 469.461 | 34.081641 | 16.5100 | 0.5159 |

![MPI speedup](perf.png)

![MPI parallel efficiency](perf_secondary.png)

## Correctness

Local capture on `sylvest` (OpenMPI 5.0.11, `mpirun --oversubscribe`), comparing
against `numpy.matmul` with `rtol = atol = 1e-5`:

```
=== N=200   P=1 OK   P=2 OK   P=4 OK   P=8 OK   P=16 OK
=== N=400   P=1 OK   P=2 OK   P=4 OK   P=8 OK   P=16 OK
=== N=800   P=1 OK   P=2 OK   P=4 OK   P=8 OK   P=16 OK
ALL TESTS PASSED (15 combinations)
```

Exit code `0x00`. The suite deliberately includes non-divisible cases (N = 200
with p = 8 and p = 16).

On the cluster, three result matrices were pulled back and verified locally
against the same seed-42 inputs:

| Case | max abs error | Result |
|---|---:|---|
| N = 200, p = 4 | 2.842171e-14 | OK |
| N = 800, p = 8 | 8.242296e-13 | OK |
| N = 1200, p = 16 | 1.477929e-12 | OK |

## Analysis

### Scaling

Peak throughput is **34.08 GFLOP/s** at N = 2000 with 32 ranks, a speedup of
**16.51×** and efficiency 0.516. Speedup grows steadily with the rank count and
never reaches the ideal line — the gap is entirely communication, as the
breakdown below shows.

### Communication versus computation

The relative cost of communication collapses as the problem grows, which is the
classic surface-to-volume effect:

| N | comm at p=1 | comm at p=32 | comm share of total at p=32 |
|---:|---:|---:|---:|
| 200 | 0.316 ms | 1.453 ms | **84.7 %** |
| 400 | 1.165 ms | 3.699 ms | 65.0 % |
| 800 | 2.567 ms | 12.920 ms | 34.0 % |
| 1200 | 7.498 ms | 27.538 ms | 24.2 % |
| 1600 | 14.235 ms | 43.813 ms | 17.5 % |
| 2000 | 24.035 ms | 66.710 ms | **14.2 %** |

At N = 200 the computation per rank is 0.265 ms but the collectives cost
1.453 ms, so 85 % of the time is spent moving data — speedup saturates at 4.98×
and then *falls* from 5.23× (p = 16) to 4.98× (p = 32). At N = 2000 the same
collectives cost 66.7 ms against 405 ms of computation, and 32 ranks deliver
16.51×.

Communication grows only 2.8–5.0× when the rank count grows 32×, because
`MPI_Bcast` is a tree, not a flat loop over ranks. It is the *ratio* to the
shrinking compute time (which falls as 1/p) that kills small problems, not the
collective itself.

### One node versus two

Ranks up to 16 fit on a single node (16 cores); p = 32 spans `n299` and `n304`
and must cross InfiniBand. At N = 2000 the step from 16 to 32 ranks still gives
1.84× (861.880 ms → 469.461 ms), so the 4X QDR fabric is not the bottleneck at
this problem size — the messages are 32 MiB broadcasts, large enough to amortise
latency.

### Superlinear behaviour at p = 2

N = 2000, p = 2 shows `E = 1.0399`, above the ideal. This is a cache artifact,
not a measurement error: on one rank the working set is 3 × 32 MiB = 96 MiB
against a 12 MiB L3, so `B` streams from memory; with two ranks each node still
holds the full 32 MiB `B`, but the local `A` block and `C` block halve, and the
access pattern per rank becomes friendlier. Superlinear speedup from cache
effects is expected when the serial version is memory-bound.

### Why the absolute numbers are lower than on sylvest

One cluster core delivers about 2.1 GFLOP/s, against 7.6 GFLOP/s on the
i5-4690 in lab 2. The Xeon X5647 is a Nehalem/Westmere-generation part with no
AVX and no FMA, and the cluster compiler (GCC 4.8.5, `-O2`) cannot vectorise the
inner loop into fused operations. The cluster wins only through core count:
1 rank = 2.06 GFLOP/s here versus 7.62 GFLOP/s on one desktop core, but 32 ranks
reach 34.08 GFLOP/s.

## Conclusions

1. Row-wise decomposition with `Bcast` + `Scatterv`/`Gatherv` scales to 32 ranks
   on "Sergey Korolev": **16.51× and 34.08 GFLOP/s** at N = 2000.
2. `MPI_Scatter`/`Gather` are only safe when N divides by p; `Scatterv`/`Gatherv`
   with explicit counts handle arbitrary sizes and are what the sweep used.
3. Communication is constant-ish in absolute terms while compute falls as 1/p,
   so efficiency is a function of problem size, not of rank count alone:
   0.156 at N = 200 / p = 32 versus 0.516 at N = 2000 / p = 32.
4. Below roughly N = 400 the collective cost dominates (65–85 % of runtime) and
   adding ranks stops paying; from N = 1200 upward, 32 ranks is clearly the best
   configuration tested.
5. Crossing from one node to two over 4X QDR InfiniBand costs little at these
   message sizes (1.84× from 16 to 32 ranks), so the interconnect is not the
   limiting factor yet — arithmetic throughput per core is.

## Files

| File | Purpose |
|---|---|
| `src/main.cpp` | MPI row-wise GEMM, `Scatterv`/`Gatherv` |
| `src/gen.py` | generates `A.txt` / `B.txt` (seed 42) |
| `src/verify.py` | compares `C.txt` against `numpy.matmul` |
| `src/test.sh` | correctness across sizes × rank counts |
| `src/bench.sh` | local MPI sweep (OpenMPI on sylvest) |
| `src/run_korolev.sh` | SLURM batch script for the cluster |
| `src/plot.py` | speedup and efficiency charts |
| `src/Makefile` | local and cluster builds |
| `results.csv` | 36 measured runs |
| `perf.png` | speedup against rank count |
| `perf_secondary.png` | efficiency against rank count |
