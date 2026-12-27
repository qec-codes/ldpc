#!/usr/bin/env python3
"""Linear algebra modulo 2: rank, kernel, row reduction and logical operators of the benchmark's codes.

    python benchmarks/mini/mod2.py [--quick]

The matrices are the X checks of the bivariate bicycle codes and the check matrices of whole circuits, whose columns are the
errors. A time is the median of several calls from Python, on a dense array of the codes and a sparse matrix of the circuits.
Logical operators need the X and the Z checks of a code.
"""
from pathlib import Path
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ldpc  # noqa: E402
from ldpc import mod2  # noqa: E402
import run  # noqa: E402

BICYCLE = {   # l, m and the exponents (of x, of y) of the terms of A and B
    "BB72": (6, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0))),
    "BB90": (15, 3, ((9, 0), (0, 1), (0, 2)), ((0, 0), (2, 0), (7, 0))),
    "BB144": (12, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0))),
}
CIRCUITS = (("superdense", 5), ("superdense", 9), ("bb", 6), ("bb", 12))


def bicycle(name: str) -> tuple[np.ndarray, np.ndarray]:
    """The X and the Z checks of a bivariate bicycle code."""
    l, m, *terms = BICYCLE[name]  # noqa: E741
    shift = lambda n, k: np.roll(np.eye(n, dtype=np.uint8), k, axis=1)  # noqa: E731
    a, b = (sum(np.kron(shift(l, x), shift(m, y)) for x, y in term) % 2 for term in terms)
    return np.hstack((a, b)), np.hstack((b.T, a.T))


def main() -> None:
    quick = "--quick" in sys.argv[1:]

    def milliseconds(function, *matrices) -> str:
        calls = []
        while len(calls) < 5 or (sum(calls) < (0.02 if quick else 0.5) and len(calls) < 1000):
            begin = time.perf_counter()
            function(*matrices)
            calls.append(time.perf_counter() - begin)
        return f"{statistics.median(calls) * 1e3:.3g}"

    lines = [("matrix", "rows x columns", "rank", "rank, ms", "kernel, ms", "row reduction, ms", "logicals, ms")]
    problems = [(f"{name}, X checks", code[0], code[0].shape, code) for name, code in zip(BICYCLE, map(bicycle, BICYCLE))]
    for family, d in CIRCUITS[::3] if quick else CIRCUITS:
        dem = ldpc.dem.compile_dem(run.packaged(run.FAMILIES[family][d])[1].detector_error_model())
        problems.append((f"{family} d{d}, circuit", dem.check_matrix, (dem.detector_count, dem.check_matrix.bit_count), None))
    for name, matrix, (rows, bits), code in problems:
        lines.append((name, f"{rows:,} x {bits:,}", f"{mod2.rank(matrix):,}", milliseconds(mod2.rank, matrix),
                      milliseconds(mod2.nullspace, matrix), milliseconds(mod2.row_echelon, matrix),
                      milliseconds(mod2.logicals, *code) if code else ""))
    print(f"ldpc {ldpc.__version__}, {run.hardware(False)}\n" + run.columns(lines))


if __name__ == "__main__":
    main()
