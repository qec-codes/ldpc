"""Check the parity equations returned by the code constructors."""

import math

import numpy as np
import pytest

from ldpc import codes, mod2

sp = pytest.importorskip("scipy.sparse")


@pytest.mark.parametrize("distance", [2, 3, 72, 1025])
def test_chains(distance):
    for fn, rows in ((codes.rep_code, distance - 1), (codes.ring_code, distance)):
        h = fn(distance)
        assert sp.isspmatrix_csr(h) and h.has_canonical_format
        assert h.dtype == np.uint8
        assert h.shape == (rows, distance)
        for i, edge in enumerate(h.indices.reshape(-1, 2)):
            assert set(edge) == {i, (i + 1) % distance}
        assert mod2.rank(h) == distance - 1


@pytest.mark.parametrize("rank", [0, 1, 2, 3, 7, 12])
def test_hamming(rank):
    h = codes.hamming_code(rank)
    assert h.shape == (rank, (1 << rank) - 1)
    assert h.has_canonical_format
    labels = np.zeros(h.shape[1], dtype=int)
    for row in h.toarray():
        labels = 2 * labels + row
    np.testing.assert_array_equal(labels, np.arange(1, 1 << rank))


def test_seeded_code():
    before = np.random.get_state()
    h = codes.random_binary_code(20, 11, 5, seed=38)
    assert (h != codes.random_binary_code(20, 11, 5, seed=38)).nnz == 0
    assert h.has_canonical_format
    assert np.all(h.toarray().sum(axis=1) == 5)
    varied = codes.random_binary_code(20, 11, 5, seed=38, variance=16)
    assert np.unique(varied.toarray().sum(axis=1)).size > 1
    for x, y in zip(before, np.random.get_state()):
        np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("fn", [codes.rep_code, codes.ring_code, codes.hamming_code])
def test_invalid_size(fn):
    with pytest.raises(ValueError):
        fn(-1)
    with pytest.raises(TypeError):
        fn(2.5)


def test_weights_and_dimension():
    h = [[0, 1, 1], [0, 1, 1]]
    assert codes.compute_code_dimension(h) == 2
    assert codes.compute_avg_hamming_weights(h) == (4 / 3, 2)
    assert codes.compute_code_dimension(np.empty((0, 6), np.uint8)) == 6
    with pytest.raises(ValueError):
        codes.compute_code_dimension([[256]])


def test_generator():
    sp = pytest.importorskip("scipy.sparse")
    h = sp.csr_matrix([[1, 1, 0], [0, 1, 1]])
    assert codes.compute_code_dimension(h) == 1
    assert codes.compute_avg_hamming_weights(h) == (4 / 3, 2)
    g = mod2.nullspace(h)
    np.testing.assert_array_equal(g.toarray(), [[1, 1, 1]])


def test_empty_axis():
    columns, rows = codes.compute_avg_hamming_weights(np.zeros((3, 0)))
    assert np.isnan(columns) and rows == 0


def simple_cycles(h, length):
    """Walk every simple path from its smallest vertex; each cycle is met in both directions."""
    m, n = h.shape
    near = [list(np.flatnonzero(row) + m) for row in h] + [list(np.flatnonzero(column)) for column in h.T]

    def paths(start, at, seen, left):
        if not left:
            return int(start in near[at])
        return sum(paths(start, to, seen | {to}, left - 1) for to in near[at] if to > start and to not in seen)

    return sum(paths(v, v, {v}, length - 1) for v in range(m + n)) // 2


def check_cycles(h, longest):
    h = np.asarray(h, np.uint8)
    counts = {length: simple_cycles(h, length) for length in range(4, longest + 1, 2)}
    shortest = min((length for length, count in counts.items() if count), default=math.inf)
    assert codes.girth(h) == codes.girth(h.T) == shortest
    for length, count in counts.items():
        if length <= 2 * shortest - 2:
            assert codes.count_cycles(h, length) == codes.count_cycles(sp.csc_matrix(h).T, length) == count
    return counts


def test_cycle_counts_against_enumeration():
    rng = np.random.default_rng(5)
    found = set()
    for density in (0.2, 0.3, 0.5, 0.8) * 20:
        m, n = rng.integers(1, 7, 2)
        counts = check_cycles(rng.random((m, n)) < density, 2 * min(m, n))
        found |= {length for length, count in counts.items() if count}
    assert {4, 6, 8} <= found


def test_cycle_counts_by_hand():
    assert [codes.count_cycles(np.ones((3, 3)), length) for length in (4, 6)] == [9, 6]
    assert [codes.count_cycles(codes.hamming_code(3), length) for length in (4, 6)] == [3, 4]
    assert [codes.count_cycles(np.ones((2, 3)), length) for length in (4, 6)] == [3, 0]  # equal columns
    # Cycles of 6, 8 and 10 in one graph; isolated rows and columns; a repeated entry cancels.
    shifts = np.block([[np.roll(np.eye(13, dtype=int), s, axis=1) for s in row] for row in ([0, 0, 0, 0], [0, 1, 3, 9], [0, 4, 5, 2])])
    counts = check_cycles(np.pad(shifts, 1), 10)
    assert counts[4] == 0 and counts[6] and counts[8] and counts[10]
    twice = sp.coo_matrix((np.ones(6, np.uint8), ([0, 0, 1, 1, 1, 1], [0, 1, 0, 1, 1, 1])), shape=(2, 2))
    assert codes.girth(twice) == 4
    twice = sp.coo_matrix((np.ones(5, np.uint8), ([0, 0, 1, 1, 1], [0, 1, 0, 1, 1])), shape=(2, 2))
    assert codes.girth(twice) == math.inf


@pytest.mark.parametrize("size", [2, 3, 700, 1100])
def test_one_long_cycle_and_none(size):
    # 1,100 rows take more than one block of roots.
    ring, chain = codes.ring_code(size), codes.rep_code(size)
    if size > 2:
        assert codes.girth(ring) == 2 * size
    assert codes.girth(chain) == codes.girth(sp.block_diag([chain, chain])) == math.inf
    assert codes.girth(sp.block_diag([codes.hamming_code(3), sp.csr_matrix((9, 0)), chain])) == 4
    assert codes.count_cycles(chain, 4) == codes.count_cycles(chain, 1000) == 0
    if size == 3:
        assert [codes.count_cycles(ring, length) for length in (4, 6, 8, 10)] == [0, 1, 0, 0]


def test_cycles_across_blocks(monkeypatch):
    h = codes.random_binary_code(9, 14, 4, seed=3).toarray()
    expected = [codes.girth(h), codes.count_cycles(h, 4), codes.count_cycles(h, 6)]
    monkeypatch.setattr(codes, "_ROOTS", 2)
    assert [codes.girth(h), codes.count_cycles(h, 4), codes.count_cycles(h, 6)] == expected


def test_cycle_refusals():
    for length in (-4, 0, 2, 5):
        with pytest.raises(ValueError, match="length must be an even number of at least 4"):
            codes.count_cycles(np.ones((2, 2)), length)
    with pytest.raises(ValueError, match=r"length 8: the shortest cycle has length 4, and the count is exact up to length 6"):
        codes.count_cycles(np.ones((3, 3)), 8)
    with pytest.raises(OverflowError, match="too many walks"):
        codes.count_cycles(sp.csr_matrix(np.ones((3, 2_000_000), np.uint8)), 6)
    for empty in (np.zeros((0, 0)), np.zeros((0, 4)), np.zeros((4, 0)), np.zeros((3, 4))):
        assert codes.girth(empty) == math.inf and codes.count_cycles(empty, 4) == 0


#: What ``ldpc.alist.save_alist`` of version 2.4.1 writes for ``IRREGULAR``.
VERSION_2 = "3 5\n3 2\n3 2 2 \n1 2 2 0 2 \n1 2 5 \n2 3 \n3 5 \n1 \n1 2 \n2 3 \n\n1 3 \n"
IRREGULAR = np.array([[1, 1, 0, 0, 1], [0, 1, 1, 0, 0], [0, 0, 1, 0, 1]], np.uint8)
STANDARD = ("5 3\n2 3\n1 2 2 0 2\n3 2 2\n1 0\n1 2\n2 3\n0 0\n1 3\n1 2 5\n2 3 0\n3 5 0\n")


def test_alist_text(tmp_path):
    path = tmp_path / "a.alist"
    codes.save_alist(path, IRREGULAR)
    assert path.read_bytes().decode() == STANDARD
    loaded = codes.load_alist(str(path))
    assert sp.isspmatrix_csr(loaded) and loaded.dtype == np.uint8 and loaded.has_canonical_format
    np.testing.assert_array_equal(loaded.toarray(), IRREGULAR)
    path.write_text("5 3\n2 3\n1 2 2 0 2\n3 2 2\n1\n1 2\n2 3\n\n1 3\n1 2 5\n2 3\n3 5\n")  # no zeros
    np.testing.assert_array_equal(codes.load_alist(path).toarray(), IRREGULAR)
    path.write_text(VERSION_2)
    np.testing.assert_array_equal(codes.load_alist(path).T.toarray(), IRREGULAR)


@pytest.mark.parametrize("h", [codes.hamming_code(5), codes.rep_code(40), codes.random_binary_code(30, 50, 4, seed=1, variance=2),
                               np.zeros((0, 0)), np.zeros((2, 0)), np.zeros((0, 3)), np.zeros((2, 3))])
def test_alist_round_trip(h, tmp_path):
    codes.save_alist(tmp_path / "h.alist", h)
    loaded = codes.load_alist(tmp_path / "h.alist")
    assert loaded.shape == h.shape and loaded.has_canonical_format
    np.testing.assert_array_equal(loaded.toarray(), h if isinstance(h, np.ndarray) else h.toarray())


@pytest.mark.parametrize("old, new, reason", [
    (STANDARD, "", "are missing"),
    (STANDARD, "5 3 2", "are missing"),
    ("5 3", "5 x", "something other than whole numbers"),
    ("5 3", "5 3.0", "something other than whole numbers"),
    ("5 3", "5 99999999999999999999", "something other than whole numbers"),
    ("5 3", "5 -3", "negative"),
    ("5 3", "5 3000000000", "32 bits"),
    ("5 3", "5 300", "need 305 weights"),
    ("2 3\n1 2", "1 3\n1 2", "a column has weight 2, above the largest weight 1"),
    ("2 3\n1 2", "2 2\n1 2", "a row has weight 3, above the largest weight 2"),
    ("3 2 2\n", "3 2 1\n", "the columns hold 7 ones by their weights, and the rows 6"),
    ("3 5 0", "3 0 0", "ask for 14 entries, and the lists hold 13"),
    ("3 5 0", "3 5 5", "ask for 14 entries, and the lists hold 15"),
    ("1 0\n1 2\n", "1 1\n2 0\n", "line 5 does not hold as many entries as the weight of its list"),
    ("1 0\n1 2\n", "0 0\n1 1 2\n", "line 5 does not hold as many"),
    ("2 3 0\n3 5 0\n", "2 3 3\n5 0 0\n", "line 11 does not hold as many"),
    ("0 0\n1 3\n", "1 3\n", "line 8 does not hold as many"),
    ("3 2 2\n1 0\n", "3 2 2 1 0\n", "line 4 does not hold as many"),
    ("3 5 0", "3 6 0", "it names column 6 of 5"),
    ("\n1 3\n", "\n1 4\n", "it names row 4 of 3"),
    ("3 5 0", "3 4 0", "describe different matrices"),
    ("\n1 2\n2 3\n0", "\n1 1\n2 3\n0", "describe different matrices"),
])
def test_alist_refusals(old, new, reason, tmp_path):
    path = tmp_path / "bad.alist"
    assert STANDARD.count(old) == 1
    path.write_text(STANDARD.replace(old, new))
    with pytest.raises(ValueError, match="bad.alist is not a valid alist file: .*" + reason):
        codes.load_alist(path)


def test_alist_checks_each_list_against_its_own_weight(tmp_path):
    (tmp_path / "w").write_text("2 2\n1 1\n1 1\n1 1\n1 2\n0\n1\n2\n")
    with pytest.raises(ValueError, match="line 5 does not hold as many entries as the weight of its list"):
        codes.load_alist(tmp_path / "w")


def test_alist_refuses_an_entry_that_both_lists_repeat(tmp_path):
    (tmp_path / "r").write_text("1 1\n2 2\n2\n2\n1 1\n1 1\n")
    with pytest.raises(ValueError, match="repeat an entry"):
        codes.load_alist(tmp_path / "r")
