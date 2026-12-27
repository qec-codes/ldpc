"""Dense oracles, code parameters and detector checks for binary algebra."""

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
import pytest

from ldpc import codes, mod2
from ldpc.dem import compile_dem
from _circuits import circuit as packaged_circuit
from _subprocess import run_ldpc_python

sp = pytest.importorskip("scipy.sparse")
equal = np.testing.assert_array_equal


def reduce_dense(matrix, rhs=None):
    """Clear a column at a time with byte rows and carry any extra columns."""
    a = matrix.copy() if rhs is None else np.column_stack((matrix, rhs))
    pivots = []
    for j in range(matrix.shape[1]):
        r = len(pivots)
        if r == len(a):
            break
        candidates = np.flatnonzero(a[r:, j])
        if not candidates.size:
            continue
        k = r + candidates[0]
        a[[r, k]] = a[[k, r]]
        targets = a[:, j].astype(bool)
        targets[r] = False
        a[targets] ^= a[r]
        pivots.append(j)
    return a, pivots


def check_matrix(h):
    rng = np.random.default_rng(107)
    m, n = h.shape
    rhs = rng.integers(2, size=(m, 65), dtype=np.uint8)
    rhs[:, :3] = (h @ rng.integers(2, size=(n, 3), dtype=np.uint8)) % 2
    form, pivots = reduce_dense(h, rhs)
    r = len(pivots)
    free = np.delete(np.arange(n), pivots)
    kernel = np.zeros((free.size, n), np.uint8)
    kernel[np.arange(free.size), free] = 1
    kernel[:, pivots] = form[:r, free].T
    independent = reduce_dense(h.T)[1]
    reverse = reduce_dense(h[:, ::-1])[1]
    complement = np.delete(np.eye(n, dtype=np.uint8), n - 1 - np.array(reverse, dtype=int), axis=0)
    valid = ~form[r:, n:].any(axis=0)
    expected = np.zeros((n, rhs.shape[1]), np.uint8)
    expected[pivots] = form[:r, n:]
    expected[:, ~valid] = 0

    for a in (h, sp.csr_matrix(h)):
        assert mod2.rank(a) == r
        equal(mod2.pivot_rows(a), independent)
        equal(mod2.row_basis(a).toarray(), h[independent])
        equal(mod2.row_complement_basis(a).toarray(), complement)
        equal(mod2.nullspace(a).toarray(), kernel)
        for full in (False, True):
            y, rank, t, cols = mod2.row_echelon(a, full=full)
            assert rank == r and cols == pivots
            equal((t.astype(np.uint8) @ h) % 2, y)
            assert len(reduce_dense(t.astype(np.uint8))[1]) == m
            if full:
                equal(y, form[:, :n])
            else:
                assert not np.any(y[r:])
                assert [np.flatnonzero(row)[0] for row in y[:r]] == cols
        x, ok = mod2.solve(a, sp.csc_matrix(rhs))
        equal(x, expected)
        equal(ok, valid)
        equal(mod2.matmul(a, x), (h @ x) % 2)
        for i in (0, -1):
            vector, flag = mod2.solve(a, rhs[:, i])
            assert flag is bool(valid[i])
            equal(vector, expected[:, i])
        empty, mask = mod2.solve(a, rhs[:, :0])
        assert empty.shape == (n, 0) and mask.shape == (0,)


def check_boundaries():
    rng = np.random.default_rng(152)
    for m, n in ((0, 0), (0, 65), (5, 0), (88, 63), (96, 64), (96, 65),
                 (91, 511), (132, 512), (257, 513), (642, 131)):
        a = rng.integers(2, size=(m, n), dtype=np.uint8)
        if m:
            a[2::9] = a[0] ^ a[1]
            a[:, 3::13] = 0
        check_matrix(a)
    check_matrix(np.zeros((83, 132), dtype=np.uint8))
    check_matrix(np.ones((83, 132), dtype=np.uint8))
    check_matrix((rng.random((87, 513)) < 0.02).astype(np.uint8))
    h = np.triu(rng.integers(2, size=(129, 129), dtype=np.uint8), 1) + np.eye(129, dtype=np.uint8)
    for a in (h, np.vstack([h[::2], h])):
        equal((mod2.inverse(a) @ a) % 2, np.eye(129))


@pytest.mark.parametrize("cap", ["scalar", "avx2", "avx512"])
def test_caps(cap):
    proc = run_ldpc_python(
        "from test_mod2_codes import check_boundaries; check_boundaries()",
        env=dict(os.environ, LDPC_SIMD_BACKEND=cap, OMP_NUM_THREADS="1"),
    )
    assert proc.returncode == 0, proc.stderr


def bb(length):
    width = length // 12
    grid = np.eye(length // 2, dtype=np.uint8).reshape(length // 2, width, 6)

    def shift(i, axis):
        return np.roll(grid, i, axis=axis).reshape(length // 2, -1)

    a = shift(3, 1) ^ shift(1, 2) ^ shift(2, 2)
    b = shift(3, 2) ^ shift(1, 1) ^ shift(2, 1)
    return np.hstack([a, b]), np.hstack([b.T, a.T])


def surface(d):
    h = codes.rep_code(d).toarray()
    i, j = np.eye(d, dtype=np.uint8), np.eye(d - 1, dtype=np.uint8)
    return (np.hstack([np.kron(h, i), np.kron(j, h.T)]),
            np.hstack([np.kron(i, h), np.kron(h.T, j)]))


@pytest.mark.parametrize("name,k", [("BB72", 12), ("BB144", 12), ("Hamming", 1), ("ring", 1), ("surface", 1)])
def test_codes(name, k):
    if name.startswith("BB"):
        x, z = bb(int(name[2:]))
    elif name == "Hamming":
        x = z = codes.hamming_code(3).toarray()
    elif name == "ring":
        x, z = codes.ring_code(15).toarray(), np.empty((0, 15), np.uint8)
    else:
        x, z = surface(5)
    n = x.shape[1]
    assert n - mod2.rank(x) - mod2.rank(z) == k
    lx, lz = mod2.logicals(sp.csr_matrix(x), z)
    assert lx.shape == lz.shape == (k, n)
    equal((lx @ lz.T).toarray() % 2, np.eye(k))
    for h, logical in ((x, lz), (z, lx)):
        r = len(reduce_dense(h)[1])
        assert mod2.rank(h) == r
        basis = mod2.nullspace(h).toarray()
        assert basis.shape == (n - r, n) and len(reduce_dense(basis)[1]) == n - r
        assert not ((h @ basis.T) % 2).any()
        assert not ((h @ logical.toarray().T) % 2).any()


@pytest.mark.parametrize("name", [
    *(f"superdense_uniform_d{d}_p1e-3" for d in (3, 5, 7)), "bb72_uniform_d6_p1e-3_x"])
def test_detector_matrix(name):
    model = compile_dem(packaged_circuit(name).detector_error_model())
    h, l = model.dense()
    check = model.check_matrix
    r = len(reduce_dense(h)[1])
    kernel = mod2.nullspace(check)
    assert mod2.rank(check) == r == mod2.rank(h)
    assert kernel.shape == (h.shape[1] - r, h.shape[1])
    assert not ((sp.csr_matrix(h) @ kernel.T).data % 2).any()
    equal(mod2.matmul(model.logical_observables, kernel.T), (l @ kernel.T) % 2)
    solution, ok = mod2.solve(check, h[:, :3])
    assert ok.all()
    equal((h @ solution) % 2, h[:, :3])


def test_concurrent_calls():
    a = np.random.default_rng(0).integers(2, size=(192, 257), dtype=np.uint8)
    a.flags.writeable = False

    def compute(_):
        return (mod2.row_echelon(a, full=True)[0], mod2.solve(a, a)[0],
                codes.random_binary_code(5, 9, 3, 87).toarray(),
                mod2.estimate_distance(a, trials=3, seed=42))

    expected = compute(0)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(compute, range(16)):
            for got, want in zip(result, expected):
                equal(got, want)


def test_distance():
    assert mod2.estimate_distance(codes.ring_code(7)) == 7
    assert mod2.estimate_distance(codes.hamming_code(3)) == 3
    assert mod2.estimate_distance(np.zeros((0, 5))) == 1
    h = np.random.default_rng(91).integers(2, size=(9, 15), dtype=np.uint8)
    rng = np.random.default_rng(53)
    weights = []
    for _ in range(5):
        form, pivots = reduce_dense(h[:, rng.permutation(15)])
        weights.extend(1 + np.delete(form, pivots, axis=1).sum(axis=0))
    assert mod2.estimate_distance(h, 5, seed=53) == min(weights)


def test_wide_sparse_pivots():
    rng = np.random.default_rng(373)
    # Append zero columns so the packed check would exceed one MiB.
    h = rng.integers(2, size=(420, 197), dtype=np.uint8)
    h[::3] = h[1::3]
    h[4::9] = h[0] ^ h[1]
    wide = sp.hstack([sp.csr_matrix(h), sp.csr_matrix((420, 21000), dtype=np.uint8)], format="csr")
    pivots = reduce_dense(h.T)[1]
    equal(mod2.pivot_rows(wide), pivots)
    assert mod2.rank(wide) == len(pivots)
    equal(mod2.row_basis(wide)[:, :197].toarray(), h[pivots])


def test_logical_edge_cases():
    for n in (0, 17):
        z = np.zeros((0, n), dtype=np.uint8)
        for x in (z, np.eye(n, dtype=np.uint8)):
            lx, lz = mod2.logicals(x, z)
            k = n - x.shape[0]
            assert lx.shape == lz.shape == (k, n)
            equal(mod2.matmul(lx, lz.T), np.eye(k))


def test_refusals():
    with pytest.raises(ValueError, match="commute"):
        mod2.logicals([[1]], [[1]])
    with pytest.raises(ValueError, match="columns"):
        mod2.logicals([[0]], [[0, 0]])
    with pytest.raises(ValueError, match="dimensions"):
        mod2.matmul([[1, 0]], [[1]])
    with pytest.raises(ValueError, match="right-hand"):
        mod2.solve([[1]], [1, 1])
    with pytest.raises(ValueError, match="trials"):
        mod2.estimate_distance([[0]], 0)
    with pytest.raises(ValueError, match="nonzero"):
        mod2.estimate_distance(np.eye(12))
    for fn in (mod2.solve, mod2.matmul, mod2.logicals):
        with pytest.raises(ValueError):
            fn([[1]], [[2]])


def test_row_span():
    rng = np.random.default_rng(2)
    for m, n in ((0, 0), (0, 4), (3, 0), (4, 3), (3, 6), (7, 9)):
        h = (rng.random((m, n)) < 0.4).astype(np.uint8)
        span, basis = mod2.row_span(h), mod2.row_basis(h).toarray()
        assert sp.isspmatrix_csr(span) and span.dtype == np.uint8 and span.has_canonical_format
        k = np.arange(2 ** len(basis))
        equal(span.toarray(), sum(((k >> i & 1)[:, None] * row for i, row in enumerate(basis)), np.zeros((k.size, n), int)) % 2)
        assert len({row.tobytes() for row in span.toarray()}) == 2 ** mod2.rank(h)
        assert {row.tobytes() for row in h} <= {row.tobytes() for row in span.toarray()}
    h = np.hstack([np.eye(12, dtype=np.uint8), rng.integers(0, 2, (12, 9), np.uint8), np.zeros((12, 2), np.uint8)])
    k = np.arange(2 ** 12)
    equal(mod2.row_span(h).toarray(), (k[:, None] >> np.arange(12) & 1) @ h % 2)
    assert mod2.row_span(np.eye(20)).shape == (2 ** 20, 20)
    with pytest.raises(ValueError, match="the rows have rank 21 and 2,097,152 combinations; row_span lists them up to rank 20"):
        mod2.row_span(np.eye(21))
