```text
           *     .   +      .      *        .         .       *      .   +
         *       .    *     .     ___[|||]___     .     *    .          *
               +       .    .---==/  [0x00] \==---.     .        +
              .         .--'   .---=========---.   '--.    *
     *               .-'   .--'   .---------.   '--.   '-.        .
                   .'    .'      / [SERIAL]  \      '.    '.   +
         .        /     /       |  |=======|  |       \     \   *

                 |  ===[OpenMP==|==|==MPI==|==|==CUDA==]===  |
                  \     \       |  |=======|  |       /     /
         *         '.    '.      \  [CS149]  /      .'    .'      .
                     '-.   '--.   '---------'   .--'   .-'    *
              +         '--.__ '---=========---' __.--'
                              '---==\  |  /==---'       +
                *                    | | |                    *
                                  .--'-+-'--.
              .                  /   / | \   \                  .
             .------------------'---'--|--'---'------------------.
         ~~~~|  SPACE VALKYRIE 3  ::  PARALLEL COMPUTE ENGINE    |~~~~
     ~~~~~~~~|___________________________________________________|~~~~~~~~
   ~ ~ ~ ~ ~ ~ ~ ~ [ 0x05 LABS :: 338.64 GFLOP/s :: 0x07DB ] ~ ~ ~ ~ ~ ~ ~ ~
```

# Parallel Programming Labs

Five coursework labs on parallel matrix multiplication and image generation,
taken from a serial baseline through OpenMP, MPI and CUDA to a Stanford CS149
assignment, all verified against independent references and benchmarked on real
hardware.

Student: Daniel Bikmetov · Samara University, group 6214-100503D
Course: *Parallel Programming*

## Labs

Every lab writes the same canonical files — `REPORT.md`, `results.csv`,
`perf*.png` and `src/` — so the repository root always describes the *current*
lab and the earlier ones live in Git history. The links below are pinned to each
lab's final commit.

| # | Topic | Technology | Deadline | Artifacts |
|---|---|---|---|---|
| 1 | Serial matrix multiplication, automated verification | `i-k-j` CPU baseline | 2026-10-05 | [report](https://github.com/DanielWhy7/parallerlabs/blob/da1ad6baf61983ea982f3c1e06cdbbdc3e7feb917e671a622e1a2882b64abc29/REPORT.md) · [src](https://github.com/DanielWhy7/parallerlabs/tree/da1ad6baf61983ea982f3c1e06cdbbdc3e7feb917e671a622e1a2882b64abc29/src) · [data](https://github.com/DanielWhy7/parallerlabs/blob/da1ad6baf61983ea982f3c1e06cdbbdc3e7feb917e671a622e1a2882b64abc29/results.csv) |
| 2 | OpenMP parallelisation, thread and size sweep | OpenMP + cache tiling | 2026-10-15 | [report](https://github.com/DanielWhy7/parallerlabs/blob/999e60be5a296c78214abe3adff18a56c034659bbc6b747ca5787ae2b20106d8/REPORT.md) · [src](https://github.com/DanielWhy7/parallerlabs/tree/999e60be5a296c78214abe3adff18a56c034659bbc6b747ca5787ae2b20106d8/src) · [data](https://github.com/DanielWhy7/parallerlabs/blob/999e60be5a296c78214abe3adff18a56c034659bbc6b747ca5787ae2b20106d8/results.csv) |
| 3 | MPI parallelisation on Sergey Korolev | MPI, 1–32 ranks | 2026-11-10 | [report](https://github.com/DanielWhy7/parallerlabs/blob/b7376681a2b83803e654ab7a16e03c6bb11c3e132e51b142a569b9d65f30f4b4/REPORT.md) · [src](https://github.com/DanielWhy7/parallerlabs/tree/b7376681a2b83803e654ab7a16e03c6bb11c3e132e51b142a569b9d65f30f4b4/src) · [data](https://github.com/DanielWhy7/parallerlabs/blob/b7376681a2b83803e654ab7a16e03c6bb11c3e132e51b142a569b9d65f30f4b4/results.csv) |
| 4 | CUDA GPU parallelisation, grid/block sweep | CUDA, RTX 5060 | 2026-12-02 | [report](https://github.com/DanielWhy7/parallerlabs/blob/40aae18a3c81a1d09fc34224b067c7e460b85d041ea0feeee0bc3ddc8fae38b4/REPORT.md) · [src](https://github.com/DanielWhy7/parallerlabs/tree/40aae18a3c81a1d09fc34224b067c7e460b85d041ea0feeee0bc3ddc8fae38b4/src) · [data](https://github.com/DanielWhy7/parallerlabs/blob/40aae18a3c81a1d09fc34224b067c7e460b85d041ea0feeee0bc3ddc8fae38b4/results.csv) |
| 5 | Stanford CS149 `asst1` | `std::thread` K-Means + Mandelbrot | 2026-12-15 | [report](https://github.com/DanielWhy7/parallerlabs/blob/13dca3d4fd3e367984253aa000ceffc243b53635c9403fee1e46f4bb75619bd6/REPORT.md) · [src](https://github.com/DanielWhy7/parallerlabs/tree/13dca3d4fd3e367984253aa000ceffc243b53635c9403fee1e46f4bb75619bd6/src) · [data](https://github.com/DanielWhy7/parallerlabs/blob/13dca3d4fd3e367984253aa000ceffc243b53635c9403fee1e46f4bb75619bd6/results.csv) |

## Inspecting a past lab

Each lab is also tagged, so the whole tree of that lab can be checked out
directly:

```bash
git checkout lab01          # or lab02 … lab05
git show da1ad6baf619:REPORT.md     # a single report without switching
git show lab03:results.csv              # that lab's raw measurements
```

Tags point at the commit that finalised each lab, which is exactly the state the
links in the table above resolve to.

## Results at a glance

Matrix multiplication of `N x N` doubles, best configuration per platform:

| Lab | Platform | Peak | Best case |
|---|---|---|---|
| 1 | i5-4690, 1 thread | 7.62 GFLOP/s | N = 400 |
| 2 | i5-4690, 4 threads OpenMP | 25.12 GFLOP/s | N = 800 |
| 3 | Korolev, 32 MPI ranks | 34.08 GFLOP/s | N = 2000 |
| 4 | RTX 5060, CUDA | **338.64 GFLOP/s** | N = 4096 |

Progression at N = 2000: **3963.4 ms** serial → **679.9 ms** OpenMP (5.8×) →
**469.5 ms** MPI (8.4×) → **63.5 ms** CUDA end-to-end (62.4× over serial).

Lab 5 is a different problem shape: K-Means on 1M × 100D points reaches **2.23×**
on four threads (Amdahl-limited to ~2.24× because only one function may be
parallelised), and Mandelbrot hits **3.76× / 3.79×** at 4 threads on both views
with a lock-free interleaved row decomposition.

## Applied to AI agents (`soul.md` & procedural avatar)

The primitives from lab 0x05 are not only coursework — they run the agents this
repository is maintained with.

- [`soul.md`](soul.md) — the AETHERIUM / Space Valkyrie 3 (`0x00`) persona. Each of
  its five laws is a lesson a lab paid for in measured milliseconds: cache
  locality (0x01), lock-free interleaved scheduling (0x05), surface-to-volume
  awareness (0x03), Amdahl's ceiling (0x05) and the FP64 1:64 ratio (0x04).
- [`src/generate_avatar.py`](src/generate_avatar.py) — renders the agent avatar
  from the same two primitives: Mandelbrot escape-time iteration for structure,
  K-Means centroid quantisation for the eight-colour palette. Deterministic:
  same seed, same bytes.

![AETHERIUM agent avatar](agent_avatar.png)

## Repository layout

```
LAB.md        course assignment (translated)
README.md     this file
soul.md       AETHERIUM agent persona, derived from the five labs
agent_avatar.png  procedurally generated agent avatar (lab 0x05 primitives)
REPORT.md     report of the lab currently in src/  (lab 5 at HEAD)
results.csv   that lab's raw measurements
perf.png      primary chart of that lab
src/          that lab's implementation
```

`src/` holds only the current lab. Earlier implementations remain reachable
through Git history and the tags above, so the progression from serial to
OpenMP to MPI to CUDA to CS149 is visible in `git log --follow` on the same
paths.

## Conventions

- Every number in every report was produced by running the code in this
  repository; nothing is hand-written or estimated.
- Correctness is always checked against an independent reference — NumPy
  (`numpy.matmul` / `allclose`), the assignment's own serial implementation, or a
  bit-exact comparison against the serial Mandelbrot output.
- Generated inputs and build artefacts (`*.txt`, `*.dat`, `*.ppm`, `*.o`,
  binaries, `objs/`) are git-ignored, so a clone stays small — the lab 5 data set
  alone would be 767 MiB.
