"""Capture CPU affinity before loading the OpenMP-linked extension.

With binding enabled, libgomp can restrict the calling thread to one OpenMP
place during import. On Linux the native topology service tries once to
restore the process leader's original mask if it shrank during that load.
It then uses the live mask, including any later pinning by a Sinter worker.
If restoration fails the smaller mask remains in force.
"""
from __future__ import annotations

import os

#: Values of ``OMP_PROC_BIND`` that turn binding off.
_BINDING_OFF = frozenset({"", "false", "disabled"})


def _live() -> frozenset[int] | None:
    """Return the process leader's CPU set, or ``None`` if unavailable. The native service restores this mask."""
    getter = getattr(os, "sched_getaffinity", None)
    if getter is None:  # pragma: no cover - platform dependent
        return None
    try:
        return frozenset(getter(os.getpid()))
    except OSError:  # pragma: no cover - platform dependent
        return None


#: The affinity set at package import, before ``._core`` loaded OpenMP.
STARTUP_CPUS: frozenset[int] | None = _live()
STARTUP_PID: int = os.getpid()


def openmp_binding_requested() -> bool:
    """Check ``OMP_PROC_BIND`` first. If unset, ``OMP_PLACES`` implies binding."""
    bind = os.environ.get("OMP_PROC_BIND")
    if bind is not None:
        return bind.strip().lower() not in _BINDING_OFF
    return bool(os.environ.get("OMP_PLACES", "").strip())
