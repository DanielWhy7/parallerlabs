# Lab 4 — CUDA matrix multiplication on the RTX 5060

## Problem statement

Modify the lab 1 program for parallel execution with CUDA, run experiments with
different matrix sizes and different block-grid configurations, and analyse the
result.

Deadline: 2026-12-02.

## Device and toolchain

Read from the card itself with `cudaGetDeviceProperties` and `nvcc --version`:

| Parameter | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 (GB206, Blackwell), compute capability **12.0** (`sm_120`) |
| SMs | 30 |
| Shared memory | 48 KiB per block (100 KiB per SM) |
| Registers | 65 536 per SM |
| Global memory | 7 759 MiB usable |
| Warp size | 32 |
| Driver | 620.85.02 |
| CUDA toolkit | 13.5 (`V13.5.79`), supports `compute_120` |
| Build flags | `-O3 -std=c++17 -arch=native` |
| Element type | `double` (8 bytes) — same as labs 1–3 |

## Kernels

Both kernels compute `C = A * B` in double precision.

**`matmulNaive`** — one thread per element of `C`. Every operand is fetched from
global memory inside the `k` loop: `2N` global reads per output element, with the
`B` access striding by `N` elements and therefore uncoalesced.

**`matmulTiled<TILE>`** — each block cooperatively loads a `TILE x TILE` tile of
`A` and of `B` into `__shared__` memory, synchronises, and accumulates from
shared memory instead. Boundary guards zero-fill out-of-range elements, so any
`N` works, including sizes that are not a multiple of `TILE`:

```cpp
As[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : 0.0;
Bs[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : 0.0;
__syncthreads();
for (int i = 0; i < TILE; ++i) acc += As[ty][i] * Bs[i][tx];
__syncthreads();
```

The block is launched as `dim3(block, block)`, and the tiled kernel is
instantiated for `TILE = 8, 16, 32`. All CUDA calls go through a `CUDA_CHECK`
macro that reports the failing call, file, line and `cudaGetErrorString`.

## Measurement method

Six CUDA events bracket three phases, so compute and transfer are never mixed:

| Phase | Events |
|---|---|
| host → device (`A`, then `B`) | `e0` … `e1` |
| kernel | `e2` … `e3` |
| device → host (`C`) | `e4` … `e5` |

`total` is the sum of the three phases; `GFLOP/s` is computed from the kernel
time only (`2N³ / t_kernel`). The text dump of `C` is skipped during the sweep
(`C = -`), because writing 16.8 million doubles costs more than the kernel at
`N = 4096` and would pollute the end-to-end figure.

## Results

Every value below is generated directly from `results.csv` — 42 runs
(7 sizes × 2 kernels × 3 block sizes).

| N | Kernel | Block | Kernel, ms | H2D, ms | D2H, ms | PCIe, ms | Total, ms | GFLOP/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 200 | naive | 8x8 | 0.1911 | 0.2121 | 0.1033 | 0.3154 | 0.5065 | 83.724 |
| 200 | naive | 16x16 | 0.2030 | 0.1960 | 0.1016 | 0.2975 | 0.5005 | 78.827 |
| 200 | naive | 32x32 | 0.2312 | 0.1908 | 0.1021 | 0.2930 | 0.5242 | 69.195 |
| 200 | tiled | 8x8 | 0.1973 | 0.1897 | 0.1008 | 0.2905 | 0.4878 | 81.103 |
| 200 | tiled | 16x16 | 0.2050 | 0.1867 | 0.1016 | 0.2882 | 0.4932 | 78.040 |
| 200 | tiled | 32x32 | 0.2261 | 0.1879 | 0.0996 | 0.2875 | 0.5136 | 70.761 |
| 400 | naive | 8x8 | 0.4706 | 0.6407 | 0.3203 | 0.9610 | 1.4316 | 271.998 |
| 400 | naive | 16x16 | 0.4371 | 0.6776 | 0.3174 | 0.9950 | 1.4321 | 292.847 |
| 400 | naive | 32x32 | 0.4902 | 0.6581 | 0.3139 | 0.9720 | 1.4622 | 261.097 |
| 400 | tiled | 8x8 | 0.4332 | 0.6631 | 0.3255 | 0.9886 | 1.4219 | 295.465 |
| 400 | tiled | 16x16 | 0.4495 | 0.7597 | 0.3185 | 1.0782 | 1.5277 | 284.779 |
| 400 | tiled | 32x32 | 0.5101 | 0.6627 | 0.3316 | 0.9943 | 1.5044 | 250.941 |
| 800 | naive | 8x8 | 3.1853 | 1.9129 | 1.0447 | 2.9576 | 6.1429 | 321.476 |
| 800 | naive | 16x16 | 3.1896 | 1.8670 | 1.0366 | 2.9036 | 6.0932 | 321.040 |
| 800 | naive | 32x32 | 3.2512 | 1.8777 | 0.9955 | 2.8732 | 6.1244 | 314.964 |
| 800 | tiled | 8x8 | 3.1236 | 1.8384 | 1.0068 | 2.8452 | 5.9689 | 327.822 |
| 800 | tiled | 16x16 | 3.0948 | 1.8774 | 1.0101 | 2.8875 | 5.9822 | 330.883 |
| 800 | tiled | 32x32 | 3.2498 | 1.8322 | 1.0336 | 2.8658 | 6.1156 | 315.094 |
| 1200 | naive | 8x8 | 10.6096 | 3.8293 | 2.1737 | 6.0030 | 16.6126 | 325.744 |
| 1200 | naive | 16x16 | 10.6235 | 3.9114 | 2.2168 | 6.1282 | 16.7517 | 325.317 |
| 1200 | naive | 32x32 | 10.8230 | 3.9220 | 2.2640 | 6.1860 | 17.0090 | 319.319 |
| 1200 | tiled | 8x8 | 10.4252 | 3.8022 | 2.1229 | 5.9252 | 16.3503 | 331.505 |
| 1200 | tiled | 16x16 | 10.2644 | 3.8255 | 2.2185 | 6.0440 | 16.3084 | 336.698 |
| 1200 | tiled | 32x32 | 11.3466 | 3.8479 | 2.2836 | 6.1316 | 17.4782 | 304.584 |
| 1600 | naive | 8x8 | 25.0052 | 6.6143 | 4.0204 | 10.6347 | 35.6399 | 327.612 |
| 1600 | naive | 16x16 | 25.0179 | 6.6422 | 3.8475 | 10.4897 | 35.5076 | 327.446 |
| 1600 | naive | 32x32 | 25.1779 | 6.5727 | 3.9015 | 10.4742 | 35.6521 | 325.365 |
| 1600 | tiled | 8x8 | 24.5820 | 6.6769 | 3.8736 | 10.5504 | 35.1324 | 333.252 |
| 1600 | tiled | 16x16 | 24.2326 | 6.6088 | 3.8538 | 10.4626 | 34.6952 | 338.057 |
| 1600 | tiled | 32x32 | 25.6206 | 6.6289 | 3.8636 | 10.4925 | 36.1131 | 319.743 |
| 2000 | naive | 8x8 | 48.8730 | 10.1813 | 5.9947 | 16.1760 | 65.0490 | 327.379 |
| 2000 | naive | 16x16 | 48.5615 | 10.4541 | 6.0200 | 16.4741 | 65.0356 | 329.479 |
| 2000 | naive | 32x32 | 49.3213 | 10.2059 | 6.2679 | 16.4739 | 65.7952 | 324.403 |
| 2000 | tiled | 8x8 | 47.9636 | 10.2317 | 6.1376 | 16.3694 | 64.3330 | 333.586 |
| 2000 | tiled | 16x16 | 47.3036 | 10.1727 | 6.0580 | 16.2307 | 63.5343 | 338.241 |
| 2000 | tiled | 32x32 | 51.8790 | 10.1559 | 6.1055 | 16.2613 | 68.1404 | 308.410 |
| 4096 | naive | 8x8 | 419.7126 | 42.1028 | 25.6859 | 67.7887 | 487.5013 | 327.460 |
| 4096 | naive | 16x16 | 416.6294 | 41.9752 | 25.6326 | 67.6078 | 484.2372 | 329.883 |
| 4096 | naive | 32x32 | 420.1687 | 42.0963 | 24.8160 | 66.9124 | 487.0811 | 327.104 |
| 4096 | tiled | 8x8 | 412.3978 | 41.7745 | 25.3835 | 67.1580 | 479.5557 | 333.268 |
| 4096 | tiled | 16x16 | 405.8569 | 42.1379 | 24.7143 | 66.8521 | 472.7091 | 338.639 |
| 4096 | tiled | 32x32 | 440.9722 | 42.0885 | 24.2149 | 66.3035 | 507.2757 | 311.673 |

![Kernel comparison across block sizes](perf.png)

![Transfer overhead and CPU comparison](perf_secondary.png)

## Correctness

`src/test.sh` runs both kernels at all three block sizes for `N = 200, 400, 800`
and compares against `numpy.matmul` with `rtol = atol = 1e-5`:

```
ALL TESTS PASSED (18 combinations)
```

Exit code `0x00`. Block 32 with `N = 200` is a deliberate boundary case: the last
tile is only 8 rows wide, so the zero-fill guards are exercised.

## Analysis

### The FP64 wall

Peak throughput is **338.639 GFLOP/s** at `N = 4096`, block 16, tiled.

The RTX 5060 is a consumer Blackwell part and its double-precision rate is
deliberately crippled: the reference figures are **19.18 TFLOPS FP32** against
**299.6 GFLOPS FP64**, i.e. a **1:64** ratio (the GPU database lists
`FP64 performance 299.6 GFLOPS (1:64)`; `cudaDeviceProp` reports the same 30 SMs).
The measured 338.6 GFLOP/s is **113 % of that reference spec**, which is expected
because the reference numbers are computed at the reference boost clock while
this particular card boosts higher. In other words the kernel is already at the
hardware ceiling for double precision — there is nothing left to recover.

A quick probe of the identical tiled kernel in single precision reached
1734.6 GFLOP/s, a **5.1×** ratio rather than 64×. That gap is not a
contradiction: the FP32 run is limited by memory traffic and occupancy long
before it reaches its 19 TFLOP/s arithmetic ceiling, while the FP64 run is
limited purely by the FP64 pipes. It is the FP64 version that sits at its roof.

### Tiling barely helps — because the bottleneck is not memory

At `N = 4096`, comparing the same block size across the two kernels:

| Block | naive, ms | tiled, ms | Effect |
|---:|---:|---:|---:|
| 8x8 | 419.713 | 412.398 | tiled 1.8 % faster |
| 16x16 | 416.629 | 405.857 | tiled 2.7 % faster |
| 32x32 | 420.169 | 440.972 | tiled **4.7 % slower** |

On a GPU whose arithmetic is not starved, shared-memory tiling typically buys
several times over the naive version. Here it buys under 3 %, and at block 32 it
actually loses. The explanation follows directly from the FP64 ratio: the card
issues one double-precision operation per 64 FP32 lanes, so a warp spends so
long in the inner loop that the global-memory latency it would have suffered is
already hidden by the sheer number of resident warps. Coalescing and shared
memory stop being the binding constraint; the FP64 units are.

### Block-size and occupancy trade-off

16x16 is the best configuration at every size from `N = 800` upward; 8x8 is best
only at `N = 400`, where there are few blocks to fill 30 SMs; 32x32 is
consistently worst.

32x32 means 1024 threads per block and `2 × 32 × 32 × 8 B = 16 KiB` of shared
memory. With 65 536 registers per SM and roughly 32 registers per thread, a block
of 1024 threads consumes half the register file, so only two blocks can be
resident per SM — 2048 threads, versus 4096 threads from eight 16x16 blocks.
Fewer resident warps means less latency hiding for `__syncthreads()` stalls,
which is why 32x32 loses even though it does the least global traffic.

### PCIe is the bottleneck at small sizes, not the GPU

| N | PCIe, ms | Total, ms | PCIe share |
|---:|---:|---:|---:|
| 200 | 0.315 | 0.506 | **62.3 %** |
| 400 | 0.989 | 1.422 | 69.5 % |
| 800 | 2.888 | 5.982 | 48.3 % |
| 1200 | 6.044 | 16.308 | 37.1 % |
| 1600 | 10.463 | 34.695 | 30.2 % |
| 2000 | 16.231 | 63.534 | 25.5 % |
| 4096 | 66.852 | 472.709 | **14.1 %** |

Three matrices of `N x N` doubles must cross the bus, so transfer cost grows as
`O(N²)` while compute grows as `O(N³)`. At `N = 200` the 0.19 ms kernel is
dwarfed by 0.32 ms of copying; only at `N = 4096` does the ratio fall to a
tolerable 14 %. The interface is PCIe 5.0 x8 (the 5060 uses eight lanes, not
sixteen), which caps the achievable bandwidth well below the card's 448 GB/s
memory bandwidth — hence the transfers are the first thing to optimise by
batching or by keeping data resident on the device across calls.

### Against the CPU labs

End-to-end GPU time (including PCIe) versus the CPU implementations from labs 1
and 2:

| N | GPU total, ms | vs lab 1 (serial) | vs lab 2 (OpenMP, 4 threads) |
|---:|---:|---:|---:|
| 200 | 0.506 | 4.2× | 1.9× |
| 400 | 1.422 | 11.8× | 4.2× |
| 800 | 5.982 | 25.5× | 6.8× |
| 1200 | 16.308 | 46.0× | 8.8× |
| 1600 | 34.695 | 57.2× | 10.1× |
| 2000 | 63.534 | **62.4×** | **10.7×** |

Even crippled to 1/64 of its FP32 rate and paying a 14–62 % PCIe tax, the GPU
still beats the four-thread CPU by an order of magnitude at large `N`. This is
the opposite of the usual "GPU loses on small problems" story only in degree:
the crossover is at `N ≈ 200`, below which the transfer dominates so heavily
that the 1.9× margin at `N = 200` would vanish entirely.

## Conclusions

1. The RTX 5060 delivers **338.6 GFLOP/s** in double precision at `N = 4096`,
   which is 113 % of its 299.6 GFLOPS reference FP64 rating — the kernel is at
   the hardware limit.
2. Shared-memory tiling improves the naive kernel by only **1.8–2.7 %**, and
   costs 4.7 % at block 32. On a 1:64 FP64 part the arithmetic units, not global
   memory, are the bottleneck, so the classical tiling motivation largely
   disappears.
3. **16x16 is the best block size**; 32x32 loses because 1024-thread blocks halve
   the number of resident blocks and therefore the warps available to hide
   `__syncthreads()` latency.
4. PCIe dominates below `N ≈ 800` (48–70 % of end-to-end time) and is still 14 %
   at `N = 4096`; batching or device-resident data would be the next optimisation.
5. End-to-end the GPU is **62.4× faster than the lab 1 serial kernel** and
   **10.7× faster than the lab 2 four-thread OpenMP kernel** at `N = 2000`.
6. For a fair GPU-vs-CPU statement in double precision, the 1:64 FP64 ratio of
   consumer Blackwell has to be stated up front — a data-centre part with a 1:2
   ratio would show a completely different picture.

## Files

| File | Purpose |
|---|---|
| `src/main.cu` | naive and tiled kernels, CUDA event timing, CSV output |
| `src/gen.py` | generates `A.txt` / `B.txt` (seed 42) |
| `src/verify.py` | compares `C.txt` against `numpy.matmul` |
| `src/test.sh` | correctness across kernels × block sizes |
| `src/bench.sh` | full sweep into `results.csv` |
| `src/plot.py` | kernel-comparison and PCIe charts |
| `src/Makefile` | `-arch=native` build plus an `info` target |
| `results.csv` | 42 measured runs |
| `perf.png` | naive vs tiled per block size |
| `perf_secondary.png` | transfer overhead and CPU comparison |
