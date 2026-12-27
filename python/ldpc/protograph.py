"""Build check matrices for quasi-cyclic codes from cyclic shifts.

Each protograph entry is a sum of shifts modulo 2, written as a tuple. ``(0, 1)`` is the identity plus a shift by 1,
and ``()`` is zero. ``to_binary(L)`` replaces each entry with an L x L binary matrix.

>>> from ldpc import protograph as pt
>>> h = pt.array([[(0, 1), (0,), ()], [(), (1,), (0, 2)]])
>>> h.to_binary(3).shape
(6, 9)
"""

from __future__ import annotations

import copy as cp
from numbers import Real
from typing import Any

import numpy as np

__all__ = ["RingOfCirculantsF2", "array", "hstack", "identity", "permutation_matrix", "vstack", "zeros"]


def permutation_matrix(n: int, shift: int) -> np.ndarray:
    """Return the n x n integer permutation matrix with 1 at column (i + shift) modulo n in row i."""
    return np.roll(np.identity(n, dtype=int), shift, axis=1)


class RingOfCirculantsF2:
    """A protograph entry representing a sum of cyclic shifts modulo 2.

    Supports ``+`` and ``*``, ``T`` for the transpose and ``len`` for the number of shifts.

    Parameters
    ----------
    non_zero_coefficients : int or iterable of int
        The shifts. A shift given an even number of times cancels.
    """

    def __init__(self, non_zero_coefficients: Any) -> None:
        try:
            shifts = list(non_zero_coefficients)
        except TypeError:
            shifts = [non_zero_coefficients]
        values = np.array(shifts).astype(int)
        if values.ndim != 1:
            raise TypeError("The input to RingOfCirculantsF2 must be a one-dimensional list")
        values, counts = np.unique(values, return_counts=True)
        self.coefficients: np.ndarray = values[counts % 2 == 1]

    def __add__(self, other: Any) -> RingOfCirculantsF2:
        return RingOfCirculantsF2(np.concatenate([self.coefficients, other.coefficients]))

    def __str__(self) -> str:
        return f"\u03bb{self.__repr__()}"

    def __repr__(self) -> str:
        return "(" + ",".join(str(value) for value in self.coefficients) + ")"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, RingOfCirculantsF2):
            return np.array_equal(self.coefficients, other.coefficients)
        return np.ndim(other) == 1 and np.array_equal(self.coefficients, other)  # type: ignore[arg-type]

    @property
    def T(self) -> RingOfCirculantsF2:
        """Return the transpose, negating every shift."""
        return RingOfCirculantsF2(-1 * self.coefficients)

    def __mul__(self, other: Any) -> RingOfCirculantsF2:
        if type(self) is type(other):
            return RingOfCirculantsF2(np.add.outer(self.coefficients, other.coefficients).ravel())
        product = self.__rmul__(other)
        if product is NotImplemented:
            raise TypeError(f"Ring elements can only be multiplied by integers and ring elements. Not by {type(other)}")
        return product

    def __rmul__(self, other: Any) -> RingOfCirculantsF2:
        if not isinstance(other, Real) or other % 1 != 0:  # np.eye holds whole numbers as floats
            return NotImplemented
        return self if int(other) % 2 else RingOfCirculantsF2(())

    def len(self) -> int:
        """Return the number of shifts."""
        return len(self.coefficients)

    def __len__(self) -> int:
        return len(self.coefficients)

    def to_binary(self, lift_parameter: int) -> np.ndarray:
        """Return the sum of the shifts modulo 2 as a ``lift_parameter`` x ``lift_parameter`` integer matrix."""
        mat: np.ndarray = np.zeros((lift_parameter, lift_parameter), dtype=int)
        rows = np.arange(lift_parameter)
        for shift in self.coefficients:
            mat[rows, (rows + shift) % lift_parameter] ^= 1
        return mat


class array(np.ndarray):
    """Represent a protograph as a 2D NumPy array of :class:`RingOfCirculantsF2` entries.

    Slices, ``@``, ``+`` and ``np.kron`` work as on other arrays. ``copy`` is a property instead of a method.

    Parameters
    ----------
    proto_array : array_like
        The rows, such as ``[[(0, 1), (), (1,)]]``. An entry is an integer, a tuple of integers of any length or a
        :class:`RingOfCirculantsF2`.
    """

    def __new__(cls, proto_array: Any) -> array:
        refusal = ("The input protograph must be a three-dimensional array-like object or a two-dimensional array with "
                   "elements that are tuples")
        if isinstance(proto_array, np.ndarray):
            if proto_array.ndim not in (2, 3):
                raise TypeError(refusal)
            shape = proto_array.shape[:2]
            rows: Any = proto_array
        else:
            try:
                rows = [list(row) for row in proto_array]
            except TypeError:
                raise TypeError(refusal) from None
            shape = len(rows), len(rows[0]) if rows else 0
            if not rows or any(len(row) != shape[1] for row in rows):
                raise TypeError(refusal)
        proto = np.empty(shape, dtype=object)
        for i, row in enumerate(rows):
            for j, entry in enumerate(row):
                proto[i, j] = entry if isinstance(entry, RingOfCirculantsF2) else RingOfCirculantsF2(entry)
        return proto.view(cls)

    @property
    def T(self) -> array:  # type: ignore[override]
        """Return the transpose, transposing each entry as well."""
        m, n = self.shape
        temp = np.copy(self)
        for i in range(m):
            for j in range(n):
                temp[i, j] = temp[i, j].T
        transposed: array = temp.T.view(type(self))
        return transposed

    def to_binary(self, lift_parameter: int) -> np.ndarray:
        """Return the integer check matrix, with a ``lift_parameter`` x ``lift_parameter`` block per entry.

        The result is a dense array at eight bytes per element. Use ``scipy.sparse.csr_matrix`` for large matrices.
        """
        L = lift_parameter
        m, n = self.shape
        mat = np.zeros((m * L, n * L), dtype=int)
        for i in range(m):
            for j in range(n):
                mat[i * L:(i + 1) * L, j * L:(j + 1) * L] = self[i, j].to_binary(L)
        return mat

    @property
    def copy(self) -> array:  # type: ignore[override]
        """Return a deep copy of the protograph and its entries."""
        copy: array = cp.deepcopy(self)
        return copy

    def _rows(self, entry: Any) -> str:
        return "[[" + "]\n [".join(" ".join(map(entry, row)) for row in self) + "]]"

    def __str__(self) -> str:
        return self._rows(str) if self.ndim == 2 else super().__str__()

    def __compact_str__(self) -> str:
        return self._rows(repr)


def identity(size: int) -> array:
    """Return the ``size`` x ``size`` identity protograph."""
    proto = zeros(size)
    for j in range(size):
        proto[j, j] = RingOfCirculantsF2([0])
    return proto


def zeros(size: int | tuple[int, int]) -> array:
    """Return a protograph of zeros with shape (size, size) for an integer or (rows, columns)."""
    m, n = (size, size) if isinstance(size, int) else (size[0], size[1])
    proto = np.empty((m, n), dtype=object)
    for i in range(m):
        for j in range(n):
            proto[i, j] = RingOfCirculantsF2([])
    return proto.view(array)


def hstack(proto_list: Any) -> array:
    """Stack protographs horizontally."""
    return np.hstack(proto_list).view(array)


def vstack(proto_list: Any) -> array:
    """Stack protographs vertically."""
    return np.vstack(proto_list).view(array)
