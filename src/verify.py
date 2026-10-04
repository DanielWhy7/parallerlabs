"""Automated verification of the matrix product.

Compares C.txt produced by the C++ program against the NumPy reference (A @ B).
Exit code 0 means the difference is within tolerance, 1 means verification failed.
"""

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
    file_a = sys.argv[1] if len(sys.argv) > 1 else "A.txt"
    file_b = sys.argv[2] if len(sys.argv) > 2 else "B.txt"
    file_c = sys.argv[3] if len(sys.argv) > 3 else "C.txt"

    a = load_matrix(file_a)
    b = load_matrix(file_b)
    c = load_matrix(file_c)

    reference = a @ b

    abs_err = float(np.max(np.abs(c - reference)))
    scale = max(1.0, float(np.max(np.abs(reference))))
    rel_err = abs_err / scale

    print(f"n = {a.shape[0]}")
    print(f"max_abs_error = {abs_err:.6e}")
    print(f"max_rel_error = {rel_err:.6e}")

    if np.allclose(c, reference, rtol=1e-5, atol=1e-5):
        print("VERIFICATION: OK")
        return 0

    print("VERIFICATION: FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
