"""An independent NumPy reference of the sector family's flooding visit (``axes='flooding'``).

Pure NumPy, with no import from the package, so that a test can hold the engine to it. The arithmetic is the
family's float64 local min-sum on a sector's matrix, over a batch of shots at once:

* every check of an iteration reads the posteriors as they stood at the iteration's start;
* an edge's magnitude is the minimum of ``|q|`` over the row's other edges (exclusive prefix and suffix minima, so
  no tie rule is involved), times ``normalization`` when it is not 1, capped at ``cap``; a row with one edge sends
  ``cap``;
* its sign is the row's target parity with the other edges' strict signs (``q <= 0`` counts as negative);
* each new message's change ``new - old`` enters the posterior column by column, a column's edges in increasing
  edge (row-major) order, as ``posterior + (new - old)``;
* with ``check_interval`` set, a shot whose hard decisions (``posterior <= 0``) satisfy the target after a checked
  iteration retires from the visit's later iterations.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LocalGraph:
    """A sector's local matrix in CSR form, with the layouts the iteration reads."""

    rows: int
    columns: int
    indptr: np.ndarray
    indices: np.ndarray
    pad: np.ndarray = field(init=False)
    column_slots: list[tuple[np.ndarray, np.ndarray]] = field(init=False)

    def __post_init__(self) -> None:
        self.indptr = np.asarray(self.indptr, dtype=np.int64)
        self.indices = np.asarray(self.indices, dtype=np.int64)
        degree = np.diff(self.indptr)
        width = max(1, int(degree.max(initial=0)))
        # Each row's edges, padded with -1 to the largest row degree.
        self.pad = np.full((self.rows, width), -1, dtype=np.int64)
        for r in range(self.rows):
            self.pad[r, : degree[r]] = np.arange(self.indptr[r], self.indptr[r + 1])
        # The k-th edge of every column that has one, in increasing edge order: the posterior's addition order.
        order = np.argsort(self.indices, kind="stable")
        column_degree = np.bincount(self.indices, minlength=self.columns)
        start = np.concatenate(([0], np.cumsum(column_degree)))
        self.column_slots = []
        for k in range(int(column_degree.max(initial=0))):
            cols = np.flatnonzero(column_degree > k)
            self.column_slots.append((cols, order[start[cols] + k]))

    def parity(self, bits: np.ndarray) -> np.ndarray:
        """Row parities of ``bits`` (shots by columns, 0 or 1), shots by rows."""
        valid = self.pad >= 0
        gathered = np.where(valid, bits[:, self.indices[np.maximum(self.pad, 0)]], 0)
        return (gathered.sum(axis=2) & 1).astype(np.uint8)

    def evidence(self, messages: np.ndarray) -> np.ndarray:
        """Each column's sum of its stored messages, in edge order from +0.0 (shots by columns)."""
        total = np.zeros((messages.shape[0], self.columns))
        for cols, edges in self.column_slots:
            total[:, cols] = total[:, cols] + messages[:, edges]
        return total


def flooding_iteration(g: LocalGraph, posterior: np.ndarray, messages: np.ndarray, target: np.ndarray, cap: float,
                   active: np.ndarray, normalization: float = 1.0) -> None:
    """One flooding iteration of the ``active`` shots, in place (posterior: shots by columns; messages: shots by edges)."""
    if not active.any() or g.indices.size == 0:
        return
    start = posterior.copy()
    q = start[:, g.indices] - messages
    magnitude = np.abs(q)
    negative = q <= 0
    valid = g.pad >= 0
    slot = np.maximum(g.pad, 0)
    pad_magnitude = np.where(valid, magnitude[:, slot], np.inf)
    pad_negative = np.where(valid, negative[:, slot], False)
    inf = np.full(pad_magnitude.shape[:2] + (1,), np.inf)
    prefix = np.concatenate((inf, np.minimum.accumulate(pad_magnitude, axis=2)[:, :, :-1]), axis=2)
    suffix = np.concatenate((np.minimum.accumulate(pad_magnitude[:, :, ::-1], axis=2)[:, :, ::-1][:, :, 1:], inf),
                            axis=2)
    others = np.minimum(prefix, suffix)
    row_parity = (target.astype(bool) ^ (pad_negative.sum(axis=2) & 1).astype(bool))[:, :, None]
    out_negative = row_parity ^ pad_negative
    out_magnitude = np.minimum(others if normalization == 1.0 else others * normalization, cap)
    pad_message = np.where(out_negative, -out_magnitude, out_magnitude)
    new = np.empty_like(messages)
    new[:, g.pad[valid]] = pad_message[:, valid]
    keep = ~active
    updated = posterior.copy()
    for cols, edges in g.column_slots:
        updated[:, cols] = updated[:, cols] + (new[:, edges] - messages[:, edges])
    posterior[active] = updated[active]
    new[keep] = messages[keep]
    messages[:] = new


def flooding_visit(g: LocalGraph, posterior: np.ndarray, messages: np.ndarray, target: np.ndarray, cap: float,
                   iterations: int, check_interval: int = 1, active: np.ndarray | None = None,
                   normalization: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """``iterations`` flooding iterations with the local check every ``check_interval`` iterations (0: none), in place.

    Returns each shot's executed iterations and whether a check found it locally satisfied.
    """
    shots = posterior.shape[0]
    active = np.ones(shots, dtype=bool) if active is None else active.copy()
    executed = np.zeros(shots, dtype=np.int64)
    satisfied = np.zeros(shots, dtype=bool)
    for iteration in range(1, iterations + 1):
        if not active.any():
            break
        flooding_iteration(g, posterior, messages, target, cap, active, normalization)
        executed[active] = iteration
        if check_interval > 0 and iteration % check_interval == 0:
            ok = active & (g.parity((posterior <= 0).astype(np.uint8)) == target).all(axis=1)
            satisfied |= ok
            active &= ~ok
    return executed, satisfied
