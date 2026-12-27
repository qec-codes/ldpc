"""Exhaustive small spaces and packed-word boundaries for the matrix utilities."""

import os
from itertools import product

import numpy as np
import pytest

from ldpc import mod2

from _subprocess import run_ldpc_python


def words(n):
    return np.array(list(product((0, 1), repeat=n)), dtype=np.uint8)


@pytest.mark.parametrize("m,n", [(0, 0), (3, 0), (0, 4), (2, 3), (3, 2), (3, 3)])
def test_exhaustive(m, n):
    sp = pytest.importorskip("scipy.sparse")
    candidates = words(n)
    combinations = words(m)
    for a in words(m * n):
        h = a.reshape(m, n)
        expected = candidates[~((candidates @ h.T) % 2).any(axis=1)]
        generators = mod2.nullspace(h)
        assert sp.isspmatrix_csr(generators)
        assert generators.dtype == np.uint8
        obtained = (words(generators.shape[0]) @ generators.toarray()) % 2
        assert sorted(map(tuple, obtained)) == list(map(tuple, expected))
        # Each new row either doubles the span or leaves it unchanged.
        independent = []
        size = 1
        for i in range(m):
            span = (combinations[:, :i + 1] @ h[:i + 1]) % 2
            if len(set(map(tuple, span))) > size:
                independent.append(i)
                size *= 2
        assert mod2.rank(h) == len(independent) == n - generators.shape[0]
        np.testing.assert_array_equal(mod2.pivot_rows(h), independent)
        np.testing.assert_array_equal(mod2.row_basis(h).toarray(), h[independent])
        complement = mod2.row_complement_basis(h)
        assert complement.shape == generators.shape
        assert np.all(complement.toarray().sum(axis=1) == 1)
        assert mod2.rank(sp.vstack([sp.csr_matrix(h), complement])) == n


@pytest.mark.parametrize("cols", [1, 63, 64, 65, 127, 128, 129, 2049])
def test_sparse_and_dense_agree(cols):
    sp = pytest.importorskip("scipy.sparse")
    h = np.random.default_rng(cols).integers(2, size=(19, cols), dtype=np.uint8)
    h[0] = h[4] ^ h[-1]
    h.flags.writeable = False
    for a in (h.astype(bool), h.astype(float), sp.csc_matrix(h), sp.csr_array(h), sp.coo_matrix(h)):
        assert mod2.rank(a) == mod2.rank(h)
        np.testing.assert_array_equal(mod2.pivot_rows(a), mod2.pivot_rows(h))
        for fn in (mod2.row_basis, mod2.row_complement_basis, mod2.nullspace):
            assert (fn(h) != fn(a)).nnz == 0
        k = mod2.nullspace(a)
        assert k.has_canonical_format
        assert k.shape == (cols - mod2.rank(a), cols)
        assert not ((sp.csr_matrix(h) @ k.T).data % 2).any()
        assert mod2.rank(k) == k.shape[0]


@pytest.mark.parametrize("bad", [1, [0, 1], [[-1]], [[2]], [[256]], [[0.5]], [[np.nan]], [["1"]]])
def test_invalid_dense(bad):
    with pytest.raises(ValueError):
        mod2.rank(bad)


def test_sparse_validation():
    sp = pytest.importorskip("scipy.sparse")
    for bad in (-1, 2, 256, 0.5, np.nan):
        with pytest.raises(ValueError):
            mod2.rank(sp.csr_matrix([[bad]]))
    h = sp.csr_matrix(([0, 1], [0, 1], [0, 2]), shape=(1, 3))
    h.data.flags.writeable = False
    assert mod2.rank(h) == 1
    np.testing.assert_array_equal(h.data, [0, 1])
    np.testing.assert_array_equal(mod2.nullspace(h).toarray(), [[1, 0, 0], [0, 0, 1]])


def test_numpy_rank():
    assert mod2.rank([[1, 1, 0], [0, 1, 1], [1, 0, 1]]) == 2


@pytest.mark.parametrize("shape", [(0, 0), (4, 0), (0, 4), (3, 2), (40, 65), (66, 64), (129, 130)])
def test_echelon_transforms(shape):
    h = np.random.default_rng(23).integers(2, size=shape, dtype=np.uint8)
    if shape[0]:
        h[-1] = h[0]
    for full in (False, True):
        y, rank, transform, pivots = mod2.row_echelon(h, full=full)
        assert rank == len(pivots) == mod2.rank(h)
        assert mod2.rank(transform) == shape[0]
        np.testing.assert_array_equal((transform @ h) % 2, y)
        assert pivots == sorted(set(pivots))
        assert not y[rank:].any()
        for r, c in enumerate(pivots):
            assert y[r, c] == 1 and not y[r, :c].any() and not y[r + 1:, c].any()
            if full:
                assert not y[:r, c].any()


def test_left_inverse():
    for n in (0, 1, 127):
        h = np.eye(n, dtype=np.uint8)
        h[1:] ^= h[:-1].copy()
        for a in (h, np.vstack([h, h])):
            np.testing.assert_array_equal((mod2.inverse(a) @ a) % 2, np.eye(n))
    with pytest.raises(ValueError):
        mod2.inverse([[1, 1], [1, 1]])
    with pytest.raises(ValueError):
        mod2.inverse([[1, 0]])


def test_duplicate_sparse_entries():
    sp = pytest.importorskip("scipy.sparse")
    for dtype in (bool, np.uint8, np.float64):
        a = sp.coo_matrix((np.ones(3, dtype), ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
        assert mod2.rank(a) == 1
        np.testing.assert_array_equal(mod2.nullspace(a).toarray(), [[1, 0]])
        assert a.nnz == 3


def test_tall_inverse():
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(10)
    h = np.vstack((rng.integers(2, size=(16, 65)), np.eye(65)))
    rng.shuffle(h)
    left = mod2.inverse(sp.csr_matrix(h))
    assert left.dtype == np.uint8
    np.testing.assert_array_equal((left @ h) % 2, np.eye(65))
    assert mod2.inverse(np.zeros((5, 0))).shape == (0, 5)


def test_first_complementary_vectors():
    pytest.importorskip("scipy.sparse")
    h = [[1, 1, 0, 1], [0, 0, 1, 1]]
    result = mod2.row_complement_basis(h)
    np.testing.assert_array_equal(result.toarray(), np.eye(4)[:2])
    with pytest.raises(ValueError, match="masked"):
        mod2.rank(np.ma.array([[1, 0]], mask=[[True, False]]))


# Empty, and around the edges of a byte, one word and four words.
WIDTHS = (0, 1, 7, 8, 9, 63, 64, 65, 255, 256, 257)

PRODUCTS = """
import numpy as np
from ldpc import _mod2, mod2

def check_products(widths, seed, wrap=lambda a: a):
    rng = np.random.default_rng(seed)
    for m in widths:
        for k in widths:
            n = int(rng.choice(widths))
            for density in (0.01, 0.1, 0.5, 1.0):
                a = (rng.random((m, k)) < density).astype(np.uint8)
                b = (rng.random((k, n)) < rng.choice((0.02, 0.5))).astype(np.uint8)
                a.flags.writeable = b.flags.writeable = False
                # A uint8 product would wrap; the sums are exact in a wider type.
                expected = (a.astype(np.int64) @ b.astype(np.int64)) % 2
                for left in (a, wrap(a)):
                    for right in (b, wrap(b)):
                        c = mod2.matmul(left, right)
                        assert type(c) is np.ndarray and c.dtype == np.uint8 and c.shape == (m, n)
                        np.testing.assert_array_equal(c, expected)
"""
exec(PRODUCTS)


@pytest.mark.parametrize("form", ["csr_matrix", "csc_matrix", "coo_matrix", "csr_array"])
def test_products(form):
    sp = pytest.importorskip("scipy.sparse")
    check_products(WIDTHS, 5, getattr(sp, form))  # noqa: F821


@pytest.mark.parametrize("cap", ["scalar", "avx2", "avx512"])
def test_products_by_backend_cap(cap):
    """Each cap runs its own kernels, over the block and tile boundaries."""
    result = run_ldpc_python(
        PRODUCTS + "check_products((0, 1, 8, 63, 64, 65, 257, 1100), 7)\nprint(_mod2.kernels())",
        env=dict(os.environ, LDPC_SIMD_BACKEND=cap),
    )
    assert result.returncode == 0, result.stderr
    ran = result.stdout.strip()
    if cap == "scalar":
        assert ran == "scalar"
    elif ran != "neon" and ran != cap:
        pytest.skip(f"{cap} kernels are not available here")


def test_product_inputs():
    sp = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(3)
    a = rng.integers(2, size=(70, 70), dtype=np.uint8)
    expected = (a.astype(int) @ a) % 2
    kept = a.copy()
    h = sp.csr_matrix(a)
    wide = sp.csr_matrix((h.data, h.indices.astype(np.int64), h.indptr.astype(np.int64)), shape=h.shape)
    for x in (a, np.asfortranarray(a), a.astype(bool), a.astype(float), a.tolist(), h, wide):
        np.testing.assert_array_equal(mod2.matmul(x, x), expected)
    np.testing.assert_array_equal(mod2.matmul(a[::2, ::-1], a[::-1, 1::3]), (a[::2, ::-1].astype(int) @ a[::-1, 1::3]) % 2)
    np.testing.assert_array_equal(a, kept)
    assert h.has_canonical_format and (h != sp.csr_matrix(kept)).nnz == 0
    # Two equal entries cancel in a sparse factor.
    twice = sp.coo_matrix((np.ones(3, np.uint8), ([0, 0, 1], [0, 0, 1])), shape=(2, 2))
    np.testing.assert_array_equal(mod2.matmul(twice, np.eye(2)), [[0, 0], [0, 1]])


@pytest.mark.parametrize("cols", [1, 8, 63, 64, 65, 200])
def test_product_refusals(cols):
    good = np.zeros((cols, cols), np.uint8)
    for at in {0, cols // 2, cols - 1}:
        for value in (2, 3, 128, 255):
            bad = good.copy()
            bad[at, cols - 1 - at] = value
            for pair in ((bad, good), (good, bad), (bad, bad), (bad, good[:0]), (good[:, :0], bad)):
                with pytest.raises(ValueError, match="matrix entries must be 0 or 1"):
                    mod2.matmul(*pair)
    with pytest.raises(ValueError, match="matrix inner dimensions must agree"):
        mod2.matmul(good, good[1:])
