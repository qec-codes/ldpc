"""Build repetition, Hamming and random check matrices, compute parameters and cycles, and read or write alist files.

Each constructor returns a uint8 SciPy CSR matrix with one row per check and one column per bit.
"""

from __future__ import annotations

from math import inf as _inf
from operator import index as _index
from os import PathLike
from threading import local
from typing import Any

import numpy as np

__all__ = [
    "compute_avg_hamming_weights", "compute_code_dimension", "count_cycles", "girth", "hamming_code", "load_alist",
    "random_binary_code", "rep_code", "ring_code", "save_alist",
]


_LIMIT = np.iinfo(np.int32).max


def _matrix(columns: np.ndarray, offsets: np.ndarray, width: int) -> Any:
    from scipy.sparse import csr_matrix

    return csr_matrix((np.ones(columns.size, np.uint8), columns, offsets), shape=(len(offsets) - 1, width))


def _refuse_beyond_index(entries: int) -> None:
    """Raise ``OverflowError`` if ``entries`` exceeds 32-bit signed CSR offsets."""
    if entries > _LIMIT:
        raise OverflowError("too many entries for a check matrix")


def _chain(length: int, wrap: bool) -> Any:
    n = _index(length)
    if n < 2:
        raise ValueError("distance must be at least 2")
    count = n if wrap else n - 1
    _refuse_beyond_index(2 * count)
    endpoints = np.empty((count, 2), np.int32)
    points = np.arange(n, dtype=np.int32)
    endpoints[:n - 1, 0] = points[:-1]
    endpoints[:n - 1, 1] = points[1:]
    if wrap:
        endpoints[-1] = 0, n - 1
    return _matrix(endpoints.ravel(), np.arange(0, endpoints.size + 1, 2, dtype=np.int32), n)


def rep_code(distance: int) -> Any:
    """Return the check matrix of a repetition code of shape (distance - 1, distance).

    Row i checks bits i and i + 1. ``distance`` must be at least 2.
    """
    return _chain(distance, False)


def ring_code(distance: int) -> Any:
    """Return the check matrix of a cyclic repetition code of shape (distance, distance).

    It adds a check on both ends to ``rep_code``. ``distance`` must be at least 2.
    """
    return _chain(distance, True)


def hamming_code(rank: int) -> Any:
    """Return the (r, 2**r - 1) check matrix of the [2**r - 1, 2**r - 1 - r, 3] Hamming code for r = rank.

    Column j holds the binary digits of j + 1. Rank 0 gives an empty matrix and rank 1 gives [[1]].
    """
    r = _index(rank)
    if r < 0:
        raise ValueError("rank must be non-negative")
    if r == 0:
        return _matrix(np.empty(0, np.int32), np.zeros(1, np.int32), 0)
    _refuse_beyond_index(r << min(r - 1, 31))
    weight = 1 << (r - 1)
    # Removing a fixed one from a column label leaves an integer in [0, weight).
    # Insert that one in each position, then subtract one for zero-based columns.
    low = np.arange(weight, dtype=np.int32)
    columns = np.empty((r, weight), np.int32)
    for bit in range(r):
        mask = 1 << bit
        columns[-1 - bit] = low + (low & -mask) + (mask - 1)
    return _matrix(columns.ravel(), np.arange(r + 1, dtype=np.int32) * weight, 2 * weight - 1)


_generators = local()


def random_binary_code(rows: int, cols: int, row_weight: float, seed: int | None = None, variance: float = 0) -> Any:
    """Return a random check matrix of shape (rows, cols) using a private generator.

    Each row contains distinct columns. The count is drawn from a normal distribution with mean ``row_weight`` and the
    given variance, truncated to an integer and clipped to [1, cols], so no row is empty unless ``cols`` is 0. All
    columns are shuffled for each row, so runtime grows as ``rows * cols``.
    """
    m, n = _index(rows), _index(cols)
    if m < 0 or n < 0 or variance < 0:
        raise ValueError("rows, cols and variance must be non-negative")
    if not n or not m:
        return _matrix(np.empty(0, np.int32), np.zeros(m + 1, np.int32), n)
    # Initialising the generator allocates its state. Keep one per
    # thread and reset it on every call, including when seed is None.
    rng = getattr(_generators, "rng", None)
    if rng is None:
        rng = _generators.rng = np.random.RandomState(seed)
    else:
        rng.seed(seed)
    sigma = np.sqrt(variance)
    offsets = np.zeros(m + 1, np.int32 if m * n <= _LIMIT else np.int64)
    blocks = []
    for i in range(m):
        # Keep the normal draw even for fixed weights so the seed specifies
        # the same permutations across both cases.
        count = int(rng.normal(row_weight, sigma))
        chosen = rng.permutation(n)[:min(n, max(count, 1))]
        chosen.sort()
        blocks.append(chosen.copy())
        offsets[i + 1] = offsets[i] + chosen.size
    return _matrix(np.concatenate(blocks), offsets, n)


def compute_code_dimension(matrix: Any) -> int:
    """Return the number of information bits of a check matrix (columns minus binary rank)."""
    from .mod2 import _binary, _run

    a = _binary(matrix)
    return int(a.shape[1] - _run(a, "rank"))


def compute_avg_hamming_weights(matrix: Any) -> tuple[float, float]:
    """Return the mean column and row weights of a check matrix, with NaN for an empty axis."""
    from .mod2 import _binary

    a = _binary(matrix)
    m, n = a.shape
    count = np.count_nonzero(a) if isinstance(a, np.ndarray) else a.nnz
    return count / n if n else np.nan, count / m if m else np.nan


def _csr(matrix: Any, dtype: Any = np.uint8) -> Any:
    from scipy.sparse import csr_matrix

    from .mod2 import _binary

    return csr_matrix(_binary(matrix), dtype=dtype)


# The number of vertices whose walks are followed at a time, which bounds the memory of the two functions below.
_ROOTS = 1024


def _tanner(matrix: Any) -> tuple[Any, Any]:
    """Return ``matrix`` and its transpose as ``int64`` CSR, fewer rows first, giving the same Tanner graph."""
    h = _csr(matrix, np.int64)
    sides = h, h.T.tocsr()
    return sides if h.shape[0] <= h.shape[1] else sides[::-1]


def _shortest_cycle(steps: tuple[Any, Any]) -> float:
    from scipy.sparse import bmat, diags, eye
    from scipy.sparse.csgraph import connected_components

    h = steps[0]
    if h.nnz < sum(h.shape) and h.nnz + connected_components(bmat([[None, h], [steps[1], None]]))[0] == sum(h.shape):
        return _inf  # a forest

    # Entry (r, v) of ``walks`` counts the walks of ``depth`` steps from row r to vertex v that never turn back on the
    # edge they came by. Two of them close a cycle of at most 2 * depth steps, and every cycle passes a row.
    degrees = [np.diff(side.indptr).astype(np.int64) for side in steps]
    best = _inf
    for start in range(0, h.shape[0], _ROOTS):
        before, walks, depth = eye(h.shape[0], dtype=np.int64, format="csr")[start:start + _ROOTS], h[start:start + _ROOTS], 1
        while walks.nnz and 2 * (depth + 1) < best:
            # A walk turns back to where it was two steps ago in one way for each edge there but the one it arrived by.
            back = degrees[(depth - 1) % 2] - (depth > 1)
            before, walks = walks, (walks @ steps[depth % 2] - before @ diags(back, dtype=np.int64)).tocsr()
            walks.eliminate_zeros()
            depth += 1
            if walks.nnz and walks.data.max() > 1:
                best = 2 * depth
        if best == 4:
            break
    return best


def girth(matrix: Any) -> float:
    """Return the shortest cycle length in the Tanner graph (an even integer), or ``math.inf`` if there is no cycle.

    The graph has a vertex for each row and column and an edge for each 1, so a cycle of length 4 is two columns that
    share two rows. ``girth(matrix) >= 6`` means there is no cycle of length 4. Short cycles are found quickly. A large
    graph with only long cycles takes the longest.
    """
    return _shortest_cycle(_tanner(matrix))


def count_cycles(matrix: Any, length: int) -> int:
    """Return the exact number of cycles of a given length in the Tanner graph of a check matrix.

    Parameters
    ----------
    matrix : array_like, sparse matrix or PCM, shape (m, n)
        The check matrix.
    length : int
        Cycle length in edges, an even integer from 4 to ``2 * girth(matrix) - 2``. This limit is 6 when the girth is 4
        and 10 when the girth is 6.

    Returns
    -------
    int
        Each cycle is counted once, regardless of starting vertex or direction. No cycle visits a vertex twice.
        Time and memory grow with ``length``.

    Raises
    ------
    ValueError
        If ``length`` is odd, less than 4 or greater than ``2 * girth(matrix) - 2``.
    OverflowError
        If walk counts may exceed 64 bits.
    """
    from scipy.sparse import diags, eye

    steps = _index(length)
    if steps < 4 or steps % 2:
        raise ValueError("length must be an even number of at least 4")
    h, transposed = _tanner(matrix)
    shortest = _shortest_cycle((h, transposed))
    if steps > 2 * shortest - 2:
        raise ValueError(f"cannot count cycles of length {steps}: the shortest cycle has length {shortest}, and the count "
                         f"is exact up to length {2 * shortest - 2}")
    if steps < shortest or shortest == _inf:
        return 0

    # Below twice the girth, a closed walk that never turns back on its last edge is a cycle, and each cycle gives 2 *
    # length of them. Their number is the trace of B**length for the matrix B of directed edges. Bass's formula writes
    # det(1 - u * B) with a matrix of the size of the graph; eliminating the columns leaves one of the size of the rows,
    # 1 - W[1] * u**2 - W[2] * u**4 - ..., and 1 / that = R[0] + R[1] * u**2 + ... is a recurrence in integers.
    half = steps // 2
    rows = h.shape[0]
    checks, bits = (np.diff(side.indptr).astype(np.int64) - 1 for side in (h, transposed))
    weights = [h @ ((bits + 1.0) * abs(bits) ** (j - 1.0)) for j in range(1, half + 1)]
    weights[0] = weights[0] + abs(checks)
    norms = [0.0, *(float(w.max(initial=0)) for w in weights)]
    bounds = [1.0]
    for i in range(1, half + 1):
        bounds.append(sum(norms[j] * bounds[i - j] for j in range(1, i + 1)))
    if half * rows * bounds[half] >= 2.0 ** 62:
        raise OverflowError(f"too many walks of length {steps} for 64-bit counts")

    w = [(h @ diags((-bits) ** (j - 1), dtype=np.int64) @ transposed).tocsr() for j in range(1, half + 1)]
    w[0] = (w[0] - diags(checks, dtype=np.int64)).tocsr()
    total = h.nnz - rows - h.shape[1] + sum(int(q) ** half * int(k) for q, k in zip(*np.unique(-bits, return_counts=True)))
    for start in range(0, rows, _ROOTS):
        part = slice(start, start + _ROOTS)
        r = [eye(rows, dtype=np.int64, format="csc")[:, part].tocsr()]
        for i in range(1, half):
            r.append(sum(w[j - 1] @ r[i - j] for j in range(1, i + 1)))
        total += sum(j * int(w[j - 1][:, part].multiply(r[half - j]).sum()) for j in range(1, half + 1))
    return int(total) // steps


def save_alist(path: str | PathLike[str], matrix: Any) -> None:
    """Write a check matrix as an alist file, MacKay's text format for sparse matrices.

    The file lists the column and row counts, maximum column and row weights, column weights, row weights, 1-based row
    indices for each column and 1-based column indices for each row. Shorter lists are padded with trailing zeros.
    """
    rows = _csr(matrix)
    rows.sort_indices()
    columns = rows.T.tocsr()
    columns.sort_indices()
    lists = columns, rows
    weights = [np.diff(side.indptr) for side in lists]
    largest = [int(w.max(initial=0)) for w in weights]
    lines: list[Any] = [rows.shape[::-1], largest, *weights]
    for side, width in zip(lists, largest):
        entries, ends = (side.indices + 1).tolist(), side.indptr.tolist()
        lines += [entries[start:end] + [0] * (width - end + start) for start, end in zip(ends, ends[1:])]
    with open(path, "w", encoding="ascii", newline="\n") as file:
        file.writelines(" ".join(map(str, line)) + "\n" for line in lines)


def load_alist(path: str | PathLike[str]) -> Any:
    """Read an alist file as a uint8 CSR matrix, with or without trailing zeros on shorter lists.

    The file starts with the column count, matching :func:`save_alist`. Some programs, including ldpc version 2, put
    the row count first. Their files load transposed, so use ``load_alist(path).T``. Each index list must be on one
    line. Raise ValueError if the weights and lists disagree.
    """
    def fail(reason: str) -> ValueError:
        return ValueError(f"{path} is not a valid alist file: {reason}")

    parts, lengths = [np.empty(0, np.int64)], []
    try:
        with open(path, encoding="utf-8") as file:
            while lines := file.readlines(1 << 20):  # the words of a piece take many times its size
                parts.append(np.array("".join(lines).split(), dtype=np.int64))
                lengths += [len(line.split()) for line in lines]
        numbers = np.concatenate(parts)
    except (ValueError, OverflowError):
        raise fail("it holds something other than whole numbers") from None
    if numbers.size < 4:
        raise fail("the sizes and the largest weights are missing")
    if numbers.min() < 0:
        raise fail("it holds a negative number")
    n, m = map(int, numbers[:2])
    if max(m, n) > _LIMIT:
        raise fail("a size exceeds 32 bits")
    if numbers.size < 4 + n + m:
        raise fail(f"{n} columns and {m} rows need {n + m} weights, and it holds {numbers.size - 4}")
    weights = numbers[4:4 + n], numbers[4 + n:4 + n + m]
    for name, w, largest in zip(("column", "row"), weights, numbers[2:4]):
        if w.max(initial=0) > largest:
            raise fail(f"a {name} has weight {w.max()}, above the largest weight {largest}")
    # Zeros only fill the short lists, because the entries count from 1.
    entries = numbers[4 + n + m:]
    lines_of = np.repeat(np.arange(1, len(lengths) + 1), lengths)
    first = lines_of[3 + n + m] + 1  # the lists begin after the last weight's line
    lines_of = lines_of[4 + n + m:][entries > 0]
    entries = entries[entries > 0]
    ones = [sum(map(int, w)) for w in weights]
    if ones[0] != ones[1]:
        raise fail(f"the columns hold {ones[0]} ones by their weights, and the rows {ones[1]}")
    if entries.size != 2 * ones[0]:
        raise fail(f"the weights ask for {2 * ones[0]} entries, and the lists hold {entries.size}")
    expected = first + np.repeat(np.arange(n + m), np.concatenate(weights))
    if (wrong := np.flatnonzero(lines_of != expected)).size:
        line = min(lines_of[wrong[0]], expected[wrong[0]])
        raise fail(f"line {line} does not hold as many entries as the weight of its list")
    lists = entries[:ones[0]] - 1, entries[ones[0]:] - 1
    for name, other, size in zip(("row", "column"), lists, (m, n)):
        if other.max(initial=-1) >= size:
            raise fail(f"it names {name} {other.max() + 1} of {size}")
    by_column = lists[0] * n + np.repeat(np.arange(n), weights[0])
    by_row = np.repeat(np.arange(m), weights[1]) * n + lists[1]
    by_column.sort()
    by_row.sort()
    if (by_row[1:] == by_row[:-1]).any() or (by_column != by_row).any():
        raise fail("the lists of the columns and those of the rows describe different matrices, or repeat an entry")
    return _matrix((by_row % n if n else by_row).astype(np.int32), np.concatenate([[0], np.cumsum(weights[1])]), n)
