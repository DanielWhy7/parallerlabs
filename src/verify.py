"""Automated verification of the matrix product.

Compares C.txt produced by the C++ program against the NumPy reference
(numpy.matmul) and reports the error statistics.

Exit code 0 means the difference is within tolerance, 1 means verification failed.
"""

import argparse
import sys

import numpy as np


def load_matrix(path: str) -> np.ndarray:
    """Read a matrix in the "dimension on the first line, values after" format."""
    with open(path, "r") as f:
        n = int(f.readline())

    data = np.loadtxt(path, skiprows=1)

    if data.ndim == 0:
        data = data.reshape(1, 1)
    elif data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape != (n, n):
        raise ValueError(f"{path}: expected {(n, n)}, got {data.shape}")

    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify C against A @ B")
    parser.add_argument("a", nargs="?", default="A.txt")
    parser.add_argument("b", nargs="?", default="B.txt")
    parser.add_argument("c", nargs="?", default="C.txt")
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--label", default="", help="extra text for the output line")
    args = parser.parse_args()

    a = load_matrix(args.a)
    b = load_matrix(args.b)
    c = load_matrix(args.c)

    reference = np.matmul(a, b)

    abs_err = float(np.max(np.abs(c - reference)))
    scale = max(1.0, float(np.max(np.abs(reference))))
    rel_err = abs_err / scale

    tag = f" [{args.label}]" if args.label else ""
    print(f"n = {a.shape[0]}{tag}")
    print(f"max_abs_error = {abs_err:.6e}")
    print(f"max_rel_error = {rel_err:.6e}")

    if np.allclose(c, reference, rtol=args.rtol, atol=args.atol):
        print("VERIFICATION: OK")
        return 0

    print("VERIFICATION: FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
