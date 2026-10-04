"""Input matrix generator for lab 1.

File format: the first line is the dimension N, followed by N lines of N values.
main.cpp and verify.py read exactly this format.
"""

import argparse

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a pair of square matrices A and B")
    parser.add_argument("n", type=int, help="dimension of the square matrices (N)")
    parser.add_argument("--seed", type=int, default=42, help="random generator seed")
    parser.add_argument("--out", default=".", help="directory for A.txt and B.txt")
    args = parser.parse_args()

    n = args.n
    rng = np.random.default_rng(args.seed)

    a = rng.random((n, n))
    b = rng.random((n, n))

    for name, matrix in (("A.txt", a), ("B.txt", b)):
        path = f"{args.out.rstrip('/')}/{name}"
        # header=str(n) with comments="" produces exactly the dimension line C++ expects
        np.savetxt(path, matrix, header=str(n), comments="", fmt="%.17g")

    print(f"Generated A.txt and B.txt: N={n} (fixed seed {args.seed})")


if __name__ == "__main__":
    main()
