# Audit hardening (branch: fix/audit-hardening)

Patches for defects found during the line-by-line audit of labs 0x01-0x04.
They are kept on this branch because at `main`/`HEAD` the `src/` tree holds
lab 5 (Stanford CS149), exactly as the course layout requires: folding these
files back into `src/` would resurrect the lab01-04 sources into the lab05 tree,
and amending the tagged commits would move `lab01`-`lab04`, breaking the
deadline audit. Neither is acceptable, so the fixes live here and `main` plus
all five tags stay byte-identical.

| Lab | File | Defect | Reproduction |
|-----|------|--------|--------------|
| 0x01 | `src/main.cpp` | `n * n` used as an element count without an overflow guard | a header of `70000` wraps the size computation and under-allocates |
| 0x02 | `src/main.cpp` | same overflow, same fix | as above |
| 0x03 | `src/main.cpp` | **rank 0 read failure hanged the job** | `mpirun -np 2 ./lab03 nope.txt nope.txt out` blocks in `MPI_Bcast` for ever; needed SIGKILL |
| 0x04 | `src/main.cu` | `gflops = flops / (kernel_ms * 1e6)` divides by zero when the event pair reads 0.0 | tiny `N` yields `inf` GFLOP/s |

## lab 0x03, the one that mattered

```cpp
if (rank == 0) {
    const MatrixData A = read_matrix(a_path);   // throws on a bad path
    ...
}
MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);   // rank 1 waits here for ever
```

Rank 0 caught the exception in `main`'s handler and went straight to
`MPI_Finalize()`, while every other rank sat in the collective. The fix reads
inside a local `try`, broadcasts an `int read_ok` first, and has every rank
return 1 together when it is false.

Verified: before, `timeout 20 mpirun -np 2 ./lab03 nope.txt ...` had to be
SIGKILLed; after, it exits 1 in under a second.

## Also tightened

The verifiers use `np.allclose(rtol=1e-5, atol=1e-5)`. The soak harness uses
`atol=1e-8` instead, since a double-precision product of N<=2000 has an absolute
rounding error many orders below that.
