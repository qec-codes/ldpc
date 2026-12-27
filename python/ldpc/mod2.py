"""Linear algebra on binary check matrices.

Use a two-dimensional array of zeros and ones, a SciPy sparse matrix
or the check matrix of a compiled detector error model.
Duplicate sparse entries add modulo 2. The basis functions return SciPy CSR
matrices. Elimination uses one bit per entry, even for sparse inputs.

>>> from ldpc import mod2
>>> h = [[1, 1, 0], [0, 1, 1]]
>>> mod2.rank(h), mod2.nullspace(h).shape
(2, (1, 3))

For a Stim model, each column is a fault. The logical observables act
on fault combinations in the detector kernel. A detector matrix by itself
does not specify a CSS pair.

>>> import stim
>>> from ldpc.dem import compile_dem
>>> import numpy as np
>>> circuit = stim.Circuit('''
...     R 0 1
...     X_ERROR(0.01) 0 1
...     M 0 1
...     DETECTOR rec[-1] rec[-2]
...     OBSERVABLE_INCLUDE(0) rec[-1]
... ''')
>>> model = compile_dem(circuit.detector_error_model())
>>> h = model.check_matrix
>>> mod2.rank(h), mod2.matmul(model.logical_observables, mod2.nullspace(h).T).tolist()
(1, [[1]])

For example, treating the detectors as X checks and choosing no Z
checks defines a CSS code on the two fault columns.

>>> lx, lz = mod2.logicals(h, np.zeros((0, model.error_count)))
>>> mod2.matmul(lx, lz.T).tolist()
[[1]]
"""

from __future__ import annotations

from operator import index
from typing import Any, NamedTuple

import numpy as np

from . import _mod2
from ._core import PCM

__all__ = [
    "estimate_distance", "inverse", "logicals", "matmul", "nullspace", "pivot_rows",
    "RowEchelon", "rank", "row_basis", "row_complement_basis", "row_echelon", "row_span", "solve",
]


_LIMIT = np.iinfo(np.int32).max


_NOT_BINARY = "matrix entries must be 0 or 1"


def _refuse_beyond_index(matrix: Any) -> None:
    if max(matrix.shape) > _LIMIT:
        raise OverflowError("matrix dimension exceeds the 32-bit index range")


def _binary(matrix: Any, entries: bool = True) -> Any:
    # entries=False leaves the entries of a uint8 array to the caller's native code.
    if type(matrix) is np.ndarray and matrix.dtype == np.uint8 and matrix.ndim == 2:
        _refuse_beyond_index(matrix)
        if entries and matrix.max(initial=0) > 1:
            raise ValueError(_NOT_BINARY)
        return matrix
    if isinstance(matrix, PCM):
        from scipy.sparse import csr_matrix

        return csr_matrix((np.ones(matrix.edge_count, np.uint8), matrix.csr_ind, matrix.csr_ptr),
                          shape=(matrix.check_count, matrix.bit_count))
    if isinstance(matrix, np.ma.MaskedArray) and np.ma.is_masked(matrix):
        raise ValueError("matrix entries must not be masked")
    if hasattr(matrix, "tocsr"):
        from scipy import sparse

        if not sparse.issparse(matrix) or matrix.ndim != 2:
            raise ValueError("expected a two-dimensional matrix")
        if matrix.format not in ("csr", "csc", "coo"):
            matrix = matrix.tocoo()
        values = matrix.data
    else:
        matrix = values = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.dtype.kind not in "buif":
        raise ValueError("expected a binary matrix with two dimensions")
    _refuse_beyond_index(matrix)
    if (not isinstance(matrix, np.ndarray) and matrix.format == "csr" and values.dtype == np.uint8
            and matrix.has_canonical_format and _mod2.all_ones(values)):
        return matrix
    if values.dtype.kind == "u":
        valid = values.max(initial=0) <= 1
    else:
        valid = values.dtype.kind == "b" or np.all((values == 0) | (values == 1))
    if not valid:
        raise ValueError(_NOT_BINARY)
    if isinstance(matrix, np.ndarray):
        return matrix.astype(np.uint8, copy=False)

    # Cast before summing duplicates, including for boolean inputs. Even
    # a sum wrapping at 256 preserves parity. Keep the caller's storage intact.
    if matrix.format == "csr" and matrix.has_canonical_format and values.all():
        return matrix
    result = matrix.astype(np.uint8, copy=True).tocsr()
    result.sum_duplicates()
    result.data &= 1
    result.eliminate_zeros()
    return result


def _run(a: Any, operation: str, rhs: Any = None) -> Any:
    if isinstance(a, np.ndarray):
        return _mod2.dense(a, operation, rhs)
    if a.indices.size > _LIMIT:
        raise OverflowError("too many entries for a 32-bit index")
    return _mod2.csr(a.indptr, a.indices, a.shape[1], operation, rhs)


def rank(matrix: Any) -> int:
    """Return the number of independent rows over GF(2)."""
    return int(_run(_binary(matrix), "rank"))


def pivot_rows(matrix: Any) -> np.ndarray:
    """Return indices of the first independent rows in input order."""
    return np.asarray(_run(_binary(matrix), "pivots"), dtype=np.int64)


def row_basis(matrix: Any) -> Any:
    """Return the independent input rows selected by pivot_rows as a CSR matrix."""
    from scipy.sparse import csr_matrix

    a = _binary(matrix)
    rows = _run(a, "pivots")
    if rows.size == a.shape[0]:
        return csr_matrix(a, dtype=np.uint8, copy=True)
    selected = a[rows]
    if isinstance(selected, csr_matrix) and selected.dtype == np.uint8:
        return selected
    return csr_matrix(selected, dtype=np.uint8)


def row_complement_basis(matrix: Any) -> Any:
    """Return the first unit vectors that complete the row space, in CSR form."""
    from scipy.sparse import csr_matrix

    a = _binary(matrix)
    n = a.shape[1]
    cols = _run(a, "complement")
    return csr_matrix((np.ones(cols.size, np.uint8), cols, np.arange(cols.size + 1, dtype=np.int32)),
                      shape=(cols.size, n))


def row_span(matrix: Any) -> Any:
    """Return all 2**rank distinct row combinations as a CSR matrix, starting with the zero row.

    Row k is the sum of rows i of :func:`row_basis` where bit i of k is set, so rows 1, 2, 4 and so on are the basis.
    Each nonzero column has 2**(rank - 1) ones at five bytes per entry. Raise ValueError if the rank exceeds 20.
    """
    from scipy.sparse import csr_matrix

    basis = row_basis(matrix)
    r = basis.shape[0]
    if r > 20:
        raise ValueError(f"the rows have rank {r} and {1 << r:,} combinations; row_span lists them up to rank 20")
    # Every combination of the first ten rows makes a block, and each combination of the others flips it. A column in use
    # holds a one in half of all combinations, which gives the size of the result.
    used = np.unique(basis.indices)
    block, flips = (_combinations(basis[part, used]) for part in (slice(10), slice(10, None)))
    columns = np.broadcast_to(used, block.shape)
    indices, weights, start = np.empty(used.size << r >> 1, np.int32), [], 0
    for flip in flips:
        ones = block ^ flip
        weights.append(np.count_nonzero(ones, axis=1))
        end = start + int(weights[-1].sum())
        indices[start:end] = columns[ones]
        start = end
    offsets = np.concatenate([[0], np.cumsum(np.concatenate(weights))])
    return csr_matrix((np.ones(start, np.uint8), indices, offsets), shape=(1 << r, basis.shape[1]))


def _combinations(rows: Any) -> np.ndarray:
    """Return all Boolean combinations of ``rows``. Row ``k`` XORs the rows ``i`` where bit ``i`` of ``k`` is set."""
    result = np.zeros((1 << rows.shape[0], rows.shape[1]), bool)
    for i, row in enumerate(rows.toarray().astype(bool)):
        result[1 << i:2 << i] = result[:1 << i] ^ row
    return result


def nullspace(matrix: Any) -> Any:
    """Return a CSR basis of the right kernel, one row per free column in increasing order."""
    from scipy.sparse import csr_matrix

    a = _binary(matrix)
    offsets, cols = _run(a, "kernel")
    return csr_matrix((np.ones(cols.size, np.uint8), cols, offsets), shape=(offsets.size - 1, a.shape[1]))


class RowEchelon(NamedTuple):
    """The result of :func:`row_echelon`."""

    form: np.ndarray
    rank: int
    transform: np.ndarray
    pivots: list[int]


def row_echelon(matrix: Any, full: bool = False) -> RowEchelon:
    """Reduce a binary matrix to row echelon form.

    Parameters
    ----------
    matrix : array_like, sparse matrix or PCM, shape (m, n)
    full : bool, default=False
        If True, also clear entries above each pivot.

    Returns
    -------
    RowEchelon
        ``form`` (uint8, shape (m, n)) equals ``transform @ matrix % 2``, with (m, m) uint8 ``transform``. ``rank`` is
        the number of nonzero rows, and ``pivots`` lists the pivot column indices.
    """
    form, transform, pivots = _run(_binary(matrix), "reduced" if full else "echelon")
    return RowEchelon(form, len(pivots), transform, pivots)


def inverse(matrix: Any) -> np.ndarray:
    """Return a left inverse over GF(2) as an (n, m) uint8 array such that ``inverse @ matrix % 2`` is the identity.

    Raise ValueError if the n columns are not independent.
    """
    a = _binary(matrix)
    m, n = a.shape
    if m < n:
        raise ValueError("matrix must have full column rank")
    return _run(a, "inverse") if n else np.empty((0, m), np.uint8)


def solve(matrix: Any, rhs: Any) -> tuple[np.ndarray, bool | np.ndarray]:
    """Solve a binary system with one or more right-hand sides.

    Parameters
    ----------
    matrix : array_like, sparse matrix or PCM, shape (m, n)
        The coefficients.
    rhs : array_like of shape (m,) or (m, k), or sparse matrix or PCM of shape (m, k)
        Each column is a separate system.

    Returns
    -------
    x : ndarray
        Solutions of shape (n,) or (n, k), with free variables set to
        zero. A column with no solution contains zeros.
    solvable : bool or ndarray of bool
        True for each system with a solution. A vector input gives a bool.
    """
    a = _binary(matrix)
    vector = False
    if not hasattr(rhs, "tocsr") and not isinstance(rhs, PCM):
        rhs = np.asanyarray(rhs)
        vector = rhs.ndim == 1
        if vector:
            rhs = rhs[:, None]
    b = _binary(rhs)
    if b.shape[0] != a.shape[0]:
        raise ValueError("right-hand side must have one entry per matrix row")
    if not b.shape[1]:
        return np.empty((a.shape[1], 0), np.uint8), np.empty(0, bool)
    x, ok = _run(a, "solve", _dense(b))
    return (x[:, 0], bool(ok[0, 0])) if vector else (x, ok[0].astype(bool))


def matmul(left: Any, right: Any) -> np.ndarray:
    """Return the binary product of two matrices as a dense uint8 array."""
    a = _binary(left, entries=False)
    try:
        b = _binary(right, entries=False)
        if a.shape[1] != b.shape[0]:
            _binary(b)
            raise ValueError("matrix inner dimensions must agree")
    except Exception:
        _binary(a)  # an invalid left factor is reported first
        raise
    return _mod2.product(*_factor(a), *_factor(b))


def _factor(a: Any) -> tuple[Any, Any, Any, int]:
    return (a, None, None, a.shape[1]) if isinstance(a, np.ndarray) else (None, a.indptr, a.indices, a.shape[1])


def _dense(a: Any) -> np.ndarray:
    return a if isinstance(a, np.ndarray) else a.toarray().astype(np.uint8, copy=False)


def logicals(hx: Any, hz: Any) -> tuple[Any, Any]:
    """Return paired logical X and Z operators of a CSS code as CSR rows.

    The check matrices must have the same width and commute. Each logical
    commutes with the opposite checks and anticommutes only with its partner.
    The binary product of the X rows and transposed Z rows is the identity.
    """
    from scipy.sparse import csr_matrix

    x, z = (csr_matrix(_binary(h), dtype=np.uint8) for h in (hx, hz))
    if x.shape[1] != z.shape[1]:
        raise ValueError("CSS checks must have the same number of columns")
    if ((x @ z.T).data & 1).any():
        raise ValueError("CSS checks must commute")

    # A Z check lives in ker(X). Its entries on the free columns of X
    # determine all its pivot entries. Restricting Z to those columns
    # therefore preserves its rank. Choose the X logicals there, so their
    # pairing with the corresponding rows of ker(X) is the identity.
    def systematic(a: Any) -> tuple[Any, np.ndarray]:
        offsets, cols, free = _run(a, "systematic")
        rows = csr_matrix((np.ones(cols.size, np.uint8), cols, offsets),
                          shape=(free.size, a.shape[1]))
        return rows, free

    kernel, support = systematic(x)
    reduced, logical = systematic(z[:, support])
    lx = csr_matrix((reduced.data, support[reduced.indices], reduced.indptr),
                    shape=(logical.size, x.shape[1]))
    return lx, kernel[logical]


def estimate_distance(matrix: Any, trials: int = 32, *, seed: int = 0) -> int:
    """Return an upper bound on the distance of the code with check matrix ``matrix``.

    Each trial permutes the columns, drawn from ``seed``, to select an
    information set. The minimum generator-row weight found is the weight of a
    nonzero codeword, so the true distance can be smaller. Raise ValueError if
    there are no nonzero codewords or ``trials < 1``.
    """
    trials = index(trials)
    if trials < 1:
        raise ValueError("trials must be positive")
    a = _binary(matrix)
    rng = np.random.default_rng(index(seed))
    best = a.shape[1] + 1
    for _ in range(trials):
        basis = nullspace(a[:, rng.permutation(a.shape[1])])
        if not basis.shape[0]:
            raise ValueError("the code has no nonzero words")
        best = min(best, int(np.diff(basis.indptr).min()))
        if best == 1:
            break
    return best
