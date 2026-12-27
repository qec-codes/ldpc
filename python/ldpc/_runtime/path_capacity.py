"""Warn when a shot needs more paths than the CPU or device can run at once.

The native ``path_capacity`` record describes one shot at construction.
The record under ``counters`` describes the last call. Windows and plans
collect their inner decoders' records and report the worst one. The warning is
suppressed for internal probes, rebuilt decoders, Sinter workers, CPU builds
without OpenMP, and ``Vibe`` when no path count is specified.
"""
from __future__ import annotations

import contextlib
import threading
from typing import Any, Iterable, Iterator, Mapping

from .._decoders import quantization as _quantization

__all__ = ["PathOversubscriptionWarning"]


class PathOversubscriptionWarning(UserWarning):
    """A single shot's paths need several rounds of execution.

    This warning is emitted once per configuration per process when a path
    count such as ``ensemble_size=`` is given. The decoder
    keeps all paths and produces the same output. To silence the warning,
    use a Python warnings filter.

    ``record`` holds the decoder's ``path_capacity``. For one shot, ``paths``
    counts the paths and ``rounds`` gives the number of rounds they need.
    Compare ``requested`` with ``available`` in the reported ``unit``, either
    ``'threads'`` on the CPU or ``'device tasks'`` on CUDA. ``task_threads``
    gives the thread count per device task, or zero on the CPU.
    """

    def __init__(self, message: str, record: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.record = record


PathOversubscriptionWarning.__init__.__doc__ = PathOversubscriptionWarning.__doc__

_GIVEN = _quantization.Once()
_reset_registry = _GIVEN.reset
_STATE = threading.local()


def _state() -> threading.local:
    if not hasattr(_STATE, "collectors"):
        _STATE.collectors = []
        _STATE.quiet = 0
    return _STATE


@contextlib.contextmanager
def collecting() -> Iterator[list[tuple[dict[str, Any], str]]]:
    """Collect this thread's records instead of warning per decoder.

    Windows and plans pass this bucket to :func:`emit_collected` once
    all their inner decoders are built.
    """
    bucket: list[tuple[dict[str, Any], str]] = []
    state = _state()
    state.collectors.append(bucket)
    try:
        yield bucket
    finally:
        state.collectors.pop()


@contextlib.contextmanager
def quiet() -> Iterator[None]:
    """Suppress oversubscription warnings on this thread for an unnamed path count or a rebuilt decoder."""
    state = _state()
    state.quiet += 1
    try:
        yield
    finally:
        state.quiet -= 1


def record_of(owner: Any) -> dict[str, Any] | None:
    """Return a decoder's ``path_capacity`` record, or ``None`` if absent."""
    for holder in (owner, getattr(owner, "_native", None)):
        for name in ("_path_capacity", "path_capacity"):
            record = getattr(holder, name, None) if holder is not None else None
            if isinstance(record, Mapping) and "rounds" in record:
                return dict(record)
    return None


def call_record_of(owner: Any) -> dict[str, Any] | None:
    """Return a decoder's last-call record from ``counters``, or ``None``."""
    counters = getattr(owner, "counters", None)
    if isinstance(counters, Mapping):
        record = counters.get("path_capacity")
        if record is None and isinstance(counters.get("execution"), Mapping):
            record = counters["execution"].get("path_capacity")  # a CUDA owner's execution record
    else:
        record = getattr(counters, "path_capacity", None)
    return dict(record) if isinstance(record, Mapping) and "rounds" in record else None


def _capacity_key(record: Mapping[str, Any]) -> tuple[int, int]:
    return int(record["rounds"]), int(record["requested"])


def worst(records: Iterable[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """Return the record with the most rounds, then the most requested units."""
    best = max((r for r in records if r is not None), key=_capacity_key, default=None)
    return dict(best) if best is not None else None


def _affinity() -> str:
    """Format the process's CPU core counts for the warning message."""
    from .. import _core
    logical, physical = (int(value) for value in _core._runtime_cpu_budget()[:2])
    if physical <= 0:
        return f" ({logical} logical CPUs in the process affinity)"
    return f" ({physical} physical cores, {logical} logical CPUs in the process affinity)"


def message(record: Mapping[str, Any], owner: str, noun: str = "paths") -> str:
    """Format the warning message for ``record``."""
    threads = record["unit"] == "threads"
    return (
        f"{owner}: decode() is slower here, because the {record['paths']} {noun} of a shot ask for "
        f"{record['requested']} {record['unit']} at once and {'the process' if threads else 'the device'} can run "
        f"{record['available']}{_affinity() if threads else ''}: they take {record['rounds']} rounds, so one shot "
        f"takes up to {record['rounds']} times as long. The predictions do not change. For single shots use more "
        f"{'cores' if threads else 'device capacity'} or a smaller ensemble_size=; for batches ignore this warning."
    )


def emit(record: Mapping[str, Any] | None, *, owner: str, noun: str = "paths") -> None:
    """Warn once per configuration when a shot's paths exceed capacity.

    Parameters
    ----------
    record : mapping or None
        Configuration ``path_capacity`` record. ``None`` (when the decoder has
        none) emits nothing.
    owner : str
        Public decoder name for the warning message.
    noun : {'paths', 'members'}, default 'paths'
        Term the decoder uses for its paths.
    """
    if record is None or int(record.get("rounds", 0)) <= 1:
        return
    state = _state()
    quantization = _quantization._state()
    if state.quiet or quantization.suppressed or quantization.worker:
        return
    from .. import _core
    if record.get("unit") == "threads" and not _core._HAS_OPENMP:
        return  # no thread count or core count changes the rounds: the record alone states them
    if state.collectors:
        state.collectors[-1].append((dict(record), noun))
        return
    key = (owner, noun, int(record["paths"]), int(record["requested"]), int(record["available"]),
           str(record["unit"]))
    if not _GIVEN.claim([key]):
        return
    # At the first caller frame outside the package, as the quantisation warning is.
    warn: Any = _quantization._warn
    try:
        warn(PathOversubscriptionWarning(message(record, owner, noun), dict(record)))
    except BaseException:  # a warning that raised was not delivered, so the next equal construction warns again
        _GIVEN.release([key])
        raise


def emit_collected(bucket: Iterable[tuple[Mapping[str, Any], str]], *, owner: str) -> None:
    """Emit one warning under ``owner`` for the worst record in a :func:`collecting` bucket."""
    items = (item for item in bucket if int(item[0]["rounds"]) > 1)
    best = max(items, key=lambda item: _capacity_key(item[0]), default=None)
    if best is not None:
        emit(best[0], owner=owner, noun=best[1])


PathOversubscriptionWarning.__module__ = "ldpc"
