"""Decoder helpers. :func:`colouring` partitions a matrix into layers."""

from __future__ import annotations

from typing import Any

from . import PCM, _core
from ._decoders.resolve import _colouring_spec, _horizontal

__all__ = ["colouring"]


def colouring(problem: PCM | Any, *, axis: str = "horizontal", balance: str = "none",
              strategy: str = "Auto") -> tuple[tuple[int, ...], ...]:
    """Return conflict-free classes of checks or columns on the CPU.

    Parameters
    ----------
    problem : PCM or array_like, shape (checks, columns)
        A :class:`PCM` or any dense or SciPy sparse matrix a decoder accepts,
        with duplicate sparse entries added modulo 2.
    axis : {'horizontal', 'vertical'}, default 'horizontal'
        ``'horizontal'`` colours checks, which conflict if they share a column.
        ``'vertical'`` colours columns, which conflict if they share a check.
    balance : {'none', 'nodes', 'degree'}, default 'none'
        ``'none'`` keeps the initial classes, ``'nodes'`` balances class sizes
        and ``'degree'`` balances sums of max(1, node degree). Balancing runs at
        most eight deterministic improvement passes without adding a colour.
        Only ``'none'`` is allowed with WeightAscending.
    strategy : str, default 'Auto'
        Auto (uses DSATUR), Dsatur or WeightAscending. DSATUR visits the node
        with the most distinct neighbour colours, and WeightAscending visits
        nodes by ascending incidence weight. Each node gets the first available
        colour.

    Returns
    -------
    tuple of tuple of int
        The classes. Within each class, DSATUR orders nodes by node ID and
        WeightAscending orders them by incidence weight, breaking ties by node
        ID.

    Notes
    -----
    Fewest colours, equal class sizes and faster execution are not guaranteed.
    Concatenating classes gives a layered order and can change the corrections.
    Two orders of balanced classes can run the same updates in the same
    sequence.

    On a matrix, ``Vibe`` orders these classes separately for each path. Sector
    passing builds path orders from classes of each sector's local matrix. It
    uses DSATUR classes, except for checks on the whole model when a bounded
    search finds at most as many classes using at least a quarter fewer groups
    of sixteen checks (the CPU kernel row lanes). Windows that cut the model
    keep the DSATUR classes. Path 0 puts the class with the most edges first
    and the class sharing the fewest nodes with it last, chaining the rest
    inward from both ends. Later even paths permute the classes, and each odd
    path reverses the preceding path's class order while keeping the node order
    in each class. ``AxisScheduleSpec.from_sector`` reads the prepared order on
    the whole model or a window. ``AxisScheduleSpec.coloured`` returns these
    classes as a schedule that you can inspect and save.
    """
    if balance not in ("none", "nodes", "degree"):
        raise ValueError("balance must be 'none', 'nodes' or 'degree'")
    strategy = _colouring_spec(strategy)
    if not isinstance(problem, PCM):
        problem = _core._window_pcm(problem)
    return tuple(map(tuple, _core._axis_colouring(problem, _horizontal(axis), balance, strategy)))
