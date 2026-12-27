"""Validate keywords shared across ``Vibe``'s decoding methods, with one error message each.

``ensemble_size``, ``repair`` (for unsolved shots) and ``refinement`` use the same rules everywhere. Matrix ensembles
also resolve an omitted ``correction_limit`` here. Each helper validates one keyword for ``owner`` and returns the
resolved value. Method-specific keywords are checked by the decoder that runs them. ``sector_budget`` resolves the two
BP iteration keywords for sector passing.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .integer_formats import whole_number

#: The witnesses a cluster keeps when ``refinement`` is omitted beside ``repair='lsd'``.
LSD_REFINEMENT = 32

#: The largest witness count either refinement takes (``checked_lsd_refine`` and ``validate_osd_options`` natively).
REFINEMENT_MAX = 1024
#: The CPU sector-passing decoder's own bound: its sector clusters keep fixing shots past 1024 witnesses.
SECTOR_REFINEMENT_MAX = 4096

#: The two forms of a sector path's BP iterations, in the order a refusal names them; a call names one at most.
SECTOR_BUDGETS = ("max_iterations", "iterations_per_pass")


def sector_budget(owner: str, max_iterations: Any, options: dict[str, Any], where: str, zero: str = "") -> None:
    """Resolve sector-passing BP iteration options in ``options`` in place. ``max_iterations=T`` limits each pass to
    ``T`` (``iterations_per_pass=[T] * passes``, using the recipe's pass count when ``passes`` is omitted).
    ``iterations_per_pass`` is left for the sector-passing decoder to check. Passing both raises ``ValueError``.
    ``None`` counts as omitted and keeps the recipe defaults. ``where`` names the context in errors, and ``zero``
    explains why 0 is rejected there."""
    if options.get("iterations_per_pass") is None:
        options.pop("iterations_per_pass", None)
    if max_iterations is None:
        return
    if "iterations_per_pass" in options:
        raise ValueError(f"{owner}: max_iterations= and iterations_per_pass= each name the BP iterations of a "
                         f"sector pass {where}: pass one (max_iterations=T is iterations_per_pass=[T] * passes)")
    budget = int(max_iterations)
    if budget < 1:
        raise ValueError(f"{owner}: max_iterations={budget} {where} gives each pass no iteration: the sector route "
                         f"needs at least 1{zero}")
    if "passes" not in options:
        # The joint recipe and each half choose their own number of visits.
        options["max_iterations"] = budget
        return
    passes = whole_number(options["passes"]) or 0
    # Check the native range before multiplying a list. An invalid count reaches
    # the shared passes check with three placeholder entries.
    options["iterations_per_pass"] = [budget] * (passes if 2 <= passes <= np.iinfo(np.int32).max else 3)


def ensemble_size(owner: str, value: Any) -> int | None:
    """Return ``ensemble_size`` as an ``int`` of at least 1, or ``None`` for the decoder's default."""
    if value is None:
        return None
    if value < 1:
        raise ValueError(f"{owner}: ensemble_size must be at least 1; got {value}")
    return int(value)


def distinct_schedules(owner: str, size: int, axes: Any, checks: int, bits: int) -> None:
    """Raise ``ValueError`` if an ensemble requests more members on an axis than its ``n!`` distinct serial schedules.
    ``n`` is ``checks`` on the horizontal axis (including when ``axes`` is omitted) or ``bits`` on the vertical axis.
    ``axes`` holds one axis for all members or one entry per member. When the native generator rejects the cohort, this
    reports both counts. A decoder never lowers a member count to fit."""
    entries = [None] if axes is None else list(axes)
    if len(entries) not in (1, size):
        return
    vertical = [getattr(axis, "name", axis) == "VerticalBits" for axis in entries]
    asked = {True: sum(vertical), False: len(vertical) - sum(vertical)} if len(entries) == size else {vertical[0]: size}
    for on_bits, count in asked.items():
        n = bits if on_bits else checks
        admitted, factor = 1, 2
        while admitted < count and factor <= n:  # n! stops growing once it holds the count
            admitted, factor = admitted * factor, factor + 1
        if admitted < count:
            noun = ("bit" if on_bits else "check") + ("" if n == 1 else "s")
            raise ValueError(f"{owner}: ensemble_size {size} asks for {count} distinct serial schedules on the "
                             f"{'vertical' if on_bits else 'horizontal'} axis; the model's {n} {noun} "
                             f"{'admits' if n == 1 else 'admit'} {admitted} ({n}!)")


def correction_limit(value: Any, members: Any, size: Any, axes: Any) -> Any:
    """Resolve the converged-member limit K that stops a matrix ensemble's shot on the CPU and on CUDA. Return an
    explicit value unchanged for the decoder to check. When omitted, K is the member count above two members and 1 at
    one or two. The member count is ``len(members)``, else ``ensemble_size``, else ``len(axes)`` when longer than one,
    else 2. If the count cannot be read, return ``None`` so the decoder uses its default of 1."""
    if value is not None:
        return value
    try:
        if members is not None:
            count = len(members)
        elif size is not None:
            count = whole_number(size)
        elif axes is not None and not isinstance(axes, str) and len(axes) > 1:
            count = len(axes)
        else:
            count = 2
    except TypeError:
        return None
    if count is None:
        return None
    return count if count > 2 else 1


def repair(owner: str, value: Any) -> str | None:
    """Return ``repair`` (``None``, ``'lsd'`` or ``'osd'``)."""
    if value is None:
        return None
    if isinstance(value, str) and value in ("lsd", "osd"):
        return value
    raise ValueError(f"{owner}: repair must be None, 'lsd' or 'osd'; got {value!r}")


def refinement(owner: str, repair: str | None, value: Any, limit: int = REFINEMENT_MAX,
               where: str | None = None) -> int:
    """Validate and return the refinement witness count for ``repair``. When omitted, return ``LSD_REFINEMENT`` with
    ``'lsd'`` and 0 otherwise, which is the sector-passing default (the matrix ensemble receives ``None`` and keeps its
    default). ``limit`` is ``REFINEMENT_MAX``, or ``SECTOR_REFINEMENT_MAX`` when the call may reach the CPU
    sector-passing decoder. Counts above ``REFINEMENT_MAX`` are rejected on every other decoder by
    ``refuse_wide_refinement``, and immediately here when ``where`` is set."""
    if value is None:
        return LSD_REFINEMENT if repair == "lsd" else 0
    count = int(value)
    if not 0 <= count <= limit:
        if where is not None:
            refuse_wide_refinement(owner, count, where)
        raise ValueError(f"{owner}: refinement must be in [0, {limit}]; got {value}")
    if count and repair is None:
        raise ValueError(f"{owner}: refinement={value!r} with repair=None: there is no repair to refine")
    return count


def refuse_wide_refinement(owner: str, count: int, where: str) -> None:
    """Raise ``ValueError`` for ``count > REFINEMENT_MAX`` outside the CPU sector-passing decoder, noting that
    decoder's higher limit."""
    if count > REFINEMENT_MAX:
        raise ValueError(f"{owner}: refinement={count} {where}: it takes at most {REFINEMENT_MAX} witnesses; the CPU "
                         f"sector-passing decoder takes up to {SECTOR_REFINEMENT_MAX}")
