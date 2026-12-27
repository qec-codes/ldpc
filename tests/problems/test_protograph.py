"""Check the shifts, the arithmetic and the lifting of protographs."""

import numpy as np
import pytest

from ldpc import protograph as pt

equal = np.testing.assert_array_equal
Ring = pt.RingOfCirculantsF2
ROWS = [[(0, 1), (2,), ()], [(3, 3), (1, 4, 6), 5]]


def test_permutation_matrix():
    equal(pt.permutation_matrix(3, 1), [[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    equal(pt.permutation_matrix(3, -1), pt.permutation_matrix(3, 1).T)


def test_shifts():
    a, b = Ring((1, 2, 2)), Ring([0, 1])
    assert str(a) == "\u03bb(1)" and repr(b) == "(0,1)" and repr(Ring(())) == "()"
    assert a == Ring(1) and a == [1] and a != b and not a == None  # noqa: E711
    assert a != 1 and a != "1" and a != [[1]] and Ring(()) == [] and b == (0, 1) and b == np.array([0, 1])
    assert a + b == Ring(0) and a * b == Ring((1, 2)) and b * b == Ring((0, 2))
    assert b * 2 == 2 * b == Ring(()) and 3 * b == b and b.T == Ring((0, -1))
    assert len(b) == b.len() == 2
    assert b * np.int64(3) == np.uint8(1) * b == 1.0 * b == b and b * np.float32(2) == Ring(())
    assert b * np.uint64(2**53 + 1) == b and b * np.uint64(2**53 + 2) == Ring(())  # NumPy 1 takes the remainder as a float
    assert (np.eye(2) @ pt.array(ROWS) == pt.array(ROWS)).all()
    for wrong in (lambda: Ring([[1, 2]]), lambda: a * "b", lambda: "b" * a, lambda: a * 0.5, lambda: 1.5 * a):
        with pytest.raises(TypeError):
            wrong()


@pytest.mark.parametrize("size", [1, 4, 7])
def test_the_arithmetic_lifts(size):
    a, b = pt.array(ROWS), pt.array([[(1,), (0, 2), (5,)], [(), (0,), (3, 4)]])
    lift = a.to_binary(size)
    assert lift.shape == (2 * size, 3 * size) and lift.dtype == int
    equal(lift[:size, :size], (np.eye(size, dtype=int) + pt.permutation_matrix(size, 1)) % 2)
    equal(a.T.to_binary(size), lift.T)
    equal((a + b).to_binary(size), (lift + b.to_binary(size)) % 2)
    equal((a @ b.T).to_binary(size), lift @ b.to_binary(size).T % 2)
    equal(pt.hstack([a, b]).to_binary(size), np.hstack([lift, b.to_binary(size)]))
    equal(pt.vstack([a, b]).to_binary(size), np.vstack([lift, b.to_binary(size)]))
    equal(pt.identity(2).to_binary(size), np.eye(2 * size))
    equal(np.kron(pt.identity(2), a).to_binary(size), np.kron(np.eye(2), np.ones((2, 3)))
          .repeat(size, 0).repeat(size, 1) * np.block([[lift, lift], [lift, lift]]))


def test_a_hypergraph_product_commutes():
    a = pt.array(ROWS)
    m, n = a.shape
    hx = pt.hstack([np.kron(a, pt.identity(n)), np.kron(pt.identity(m), a.T)]).to_binary(7)
    hz = pt.hstack([np.kron(pt.identity(n), a), np.kron(a.T, pt.identity(m))]).to_binary(7)
    assert not (hx @ hz.T % 2).any()


def test_inputs_and_printing():
    a = pt.array(ROWS)
    assert str(a) == "[[\u03bb(0,1) \u03bb(2) \u03bb()]\n [\u03bb() \u03bb(1,4,6) \u03bb(5)]]"
    assert a.__compact_str__() == "[[(0,1) (2) ()]\n [() (1,4,6) (5)]]"
    assert str(a[0]) and type(a[:, :1]) is pt.array and a[0, 0] == Ring((0, 1))
    pairs = [[(0, 1), (2, 3), (4, 5)], [(6, 7), (8, 9), (10, 11)]]
    equal(pt.array(np.arange(12).reshape(2, 3, 2)).to_binary(12), pt.array(pairs).to_binary(12))
    equal(pt.array([[0, 1]]).to_binary(3), pt.array([[(0,), (1,)]]).to_binary(3))
    copy = a.copy
    copy[0, 0] = Ring(9)
    assert a[0, 0] == Ring((0, 1)) and copy[0, 0] == Ring(9)
    assert pt.zeros(2).shape == (2, 2) and pt.zeros((0, 3)).shape == (0, 3) and not pt.zeros((2, 3)).to_binary(2).any()
    for wrong in ([], 5, [1, 2], [[(0,), (1,)], [(1,)]], np.arange(3), np.zeros((1, 1, 1, 1)), [[[(0, 1)]]]):
        with pytest.raises(TypeError):
            pt.array(wrong)
