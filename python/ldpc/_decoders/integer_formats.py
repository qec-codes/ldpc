"""Query and validate integer fraction widths (``fractional_bits``) across native decoders.

:func:`bands` reads the native ranges, :func:`checked_count` rejects counts outside them, and
:func:`cuda_formats` reads the formats of a CUDA decoder. ``fractional_bits`` is the public keyword.
Constructors map it to ``frac_bits`` on direct decoders and ``message_frac_bits`` on ensembles and the
sector decoder. :func:`owner_kind` and :data:`LOWERING` map each integer decoder to its range.
"""

from __future__ import annotations

import functools
import operator
from types import MappingProxyType
from typing import Any, Mapping, NamedTuple, cast

import numpy as np

#: The precisions that carry fixed-point messages.
INTEGER_PRECISIONS = ("i16", "i8")


class Band(NamedTuple):
    """Hold one native band for a decoder kind and precision."""

    lo: int
    hi: int
    default: int
    default_vertical: int
    keyword: str
    source: str


@functools.lru_cache(maxsize=1)
def bands() -> Mapping[tuple[str, str], Band]:
    """Return the native ``fractional_bits`` bands keyed by ``(decoder_kind, precision)``.

    ``_core._fractional_bits_bands()`` lists one row per bound class. Classes
    with the same key share the same band, so this keeps the first row for each
    key.
    """
    from .. import _core
    rows: dict[tuple[str, str], Band] = {}
    for row in _core._fractional_bits_bands():
        lo, hi = row["band"]
        rows.setdefault((row["owner"], row["precision"]), Band(
            int(lo), int(hi), int(row["default"]), int(row["default_vertical"]),
            str(row["keyword"]), str(row["source"])))
    return MappingProxyType(rows)


#: Owner kind -> band owner per precision.
LOWERING: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "direct_lane": MappingProxyType({"i16": "direct_lane", "i8": "direct_lane"}),
    "ensemble_store": MappingProxyType({"i16": "ensemble_int16_store", "i8": "ensemble_int8_store"}),
    "sector": MappingProxyType({"i16": "sector", "i8": "sector"}),
    # The CUDA BP owner validates its count per message width: 8-bit messages
    # take the lane band, 16-bit messages the CUDA band
    # gpu::capability::maximum_fraction (bp_decoder.cu).
    "cuda": MappingProxyType({"i16": "cuda_int16", "i8": "direct_lane"}),
})


def repair_lane_owner(name: str) -> bool:
    """Return whether *name* is BP+LSD-0 or BP+OSD-0, which uses ``'repair_lane'`` at int8."""
    return name.lstrip("_").startswith(("BpLsd", "BpOsd"))


def owner_kind(family: str, backend: str) -> str | None:
    """Return the decoder kind for a plan's first stage, or ``None``.

    Parameters
    ----------
    family : str
        The plan family after alias rewriting (``bp``, ``ensemble_bp``,
        ``sector``, ...).
    backend : str
        The execution backend request.

    Returns
    -------
    str or None
        A key of :data:`LOWERING`, or ``None`` for families without
        fixed-point messages (the stand-alone solvers).
    """
    if family == "sector":
        return "sector"
    if family not in ("bp", "ensemble_bp"):
        return None
    if backend == "cuda":
        return "cuda"
    return "direct_lane" if family == "bp" else "ensemble_store"


def band_of(kind: str, precision: str) -> Band | None:
    """Return the native band for *kind* at *precision*, or ``None`` if none."""
    row_owner = LOWERING[kind].get(precision)
    return None if row_owner is None else bands().get((row_owner, precision))


def whole_number(value: Any) -> int | None:
    """Return *value* as a Python ``int`` for Python or NumPy integers, or ``None`` for booleans and other types."""
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        return operator.index(value)
    except TypeError:
        return None


def checked_option(owner: str, value: Any) -> Any:
    """Reject a ``fractional_bits`` value that is invalid at every precision, using the shared error message.

    ``None`` uses the decoder default, and ``'auto'`` is resolved per decoder (:func:`resolve_auto`). Valid values are
    returned unchanged so recipes stay byte-identical.
    """
    count = whole_number(value)
    if value is None or (isinstance(value, str) and value == "auto") or (count is not None and count >= 0):
        return value
    raise ValueError(f"{owner}: fractional_bits must be a whole number of at least 0, or 'auto'; got {value!r}")


def checked_count(owner: str, value: Any, precision: Any, kind: str, limits: tuple[int, int] | None = None) -> Any:
    """Validate ``fractional_bits`` for *kind* at *precision*, using the shared error messages. ``'auto'`` passes
    through so each decoder resolves it within its range. *limits* overrides the native range."""
    checked_option(owner, value)
    if precision not in INTEGER_PRECISIONS:
        raise ValueError(f"{owner}: fractional_bits={value!r} needs an integer precision: pass precision='i16' or 'i8' "
                         f"(precision={precision!r} is a floating format)")
    if isinstance(value, str):
        return value
    count, band = operator.index(cast(Any, value)), band_of(kind, precision)
    least, most = limits or ((0, count) if band is None else (band.lo, band.hi))
    if not least <= count <= most:
        raise ValueError(f"{owner}: fractional_bits must be from {least} to {most} with precision={precision!r}; "
                         f"got {count}")
    return count


_TOTAL_BITS = {"i16": 16, "i8": 8}


def cuda_formats(owner: Any) -> list[tuple[str, int, int, int, tuple[int, ...]]] | None:
    """Return the integer formats of a CUDA decoder from its configuration readback.

    Return one ``(precision, F, I, J, members)`` per distinct integer format in
    member order. ``I`` and ``J`` are the message and posterior integer bits,
    and ``members`` lists the member indices (empty when one format covers all
    members). Every member uses the decoder's ``precision`` width, reading
    per-member fraction and integer lists when present and the scalar format
    otherwise. An omitted ``posterior_integer_bits`` (or one equal to scalar
    ``I``) reads back as scalar ``I`` and uses each member's ``I``. Return
    ``None`` for non-CUDA decoders or decoders with a native record, and an
    empty list when every member is floating-point.
    """
    if getattr(owner, "backend", None) != "cuda" or getattr(owner, "quantization", None) is not None:
        return None
    count = int(getattr(owner, "ensemble_size", None) or 1)

    def each(name: str, scalar: Any) -> list[int]:
        values = getattr(owner, name, None)
        return [int(v) for v in values] if values is not None and len(values) else [int(scalar)] * count

    # The scalar widths read None at a floating owner precision.
    posterior, scalar = int(owner.posterior_integer_bits or 0), int(owner.integer_bits or 0)
    formats: dict[tuple[str, int, int, int], list[int]] = {}
    for index, (bits, fraction, integer) in enumerate(zip(
            [_TOTAL_BITS.get(owner.precision, 0)] * count,
            each("member_fractional_bits", owner.fractional_bits or 0),
            each("member_integer_bits", scalar))):
        if bits:
            key = (f"i{bits}", fraction, integer, posterior if posterior != scalar else integer)
            formats.setdefault(key, []).append(index)
    return [(*key, () if len(members) == count else tuple(members))
            for key, members in formats.items()]
