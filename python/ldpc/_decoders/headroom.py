"""Choose a fraction width from message headroom (``fractional_bits='auto'``) and grade fraction widths.

:func:`resolve_count` and :func:`resolve_auto` pick the finest feasible width that leaves enough headroom
(:data:`HEADROOM_FRACTION`). :func:`cell` computes the calibrated headroom.
:func:`classify` grades a record as info, elevated or high.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import math
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, NamedTuple, cast

import numpy as np

from .integer_formats import _TOTAL_BITS, bands

# ---------------------------------------------------------------------------
# fractional_bits='auto': the headroom scale and the count it admits
# ---------------------------------------------------------------------------
#
# The ceiling at count f is P 2^-f LLR (P the posterior ceiling in codes).
# Every conversion and integer update saturates at the ceiling: that keeps
# every value in range, and the rule only places the ceiling. It scales
# the headroom with X (LLR), a scale of the owner's posterior magnitudes:
#   * S1, the native ``first_iteration_bound``: the largest |L_v| + sum over the
#     checks of v of the smallest other |L_u|, the posterior one flooding
#     round builds from the priors. Later rounds, and the later rows of a
#     serial iteration, reach beyond it;
#   * the int8 freeze (BpFrozen) and the flooding recurrences (BpRecomputed)
#     carry no clipped value into the next round: X = S1;
#   * the in-place store (BpInPlace) carries its clipped posterior through
#     every round of its budget T: X = T x S1;
#   * a cap m on every check-to-bit message (the sector's llr_cap and
#     min_sum_clamp, a lane's min_sum_clamp) gives X = Lmax + d x m where
#     smaller. The sector's local state holds its warm messages across
#     visits, so its X is that capped scale.
# H = max(Lmax, HEADROOM_FRACTION x X), so the priors never clip, and the
# fraction is calibrated against the calibrator's measured counts. 'auto'
# runs the finest count whose ceiling holds H: a coarser count gives up
# resolution the calibration does not ask for.

#: The fraction of X the ceiling holds, calibrated by running float32 and every
#: count of the band on the same shots (50 failures or 1,000,000 shots per
#: arm, exact McNemar). Below 0.404 the count of this rule has more failures
#: than the calibrator's suggestion (its least-bad count where every count is
#: worse than float32) on bb72 BP SHC i16 at 20 iterations; up to 0.498 it is
#: never separably worse in the BP, ensemble and sector i16 calibrations
#: (superdense d5/d7/d9, surface si1000 d5, surface d7 and bb72). On
#: the sector i8 code interface (the ``sector_i8_class_*`` rows below) 'auto'
#: resolves 1 on superdense d5 and d9, 2 on surface si1000 d5 and 0 on bb72 and bb90.
#: At 0 bb90 fails 2.4 times as often as float32 on one path and 1.5 times on
#: eight, bb72 1.3 times on one; the outcome is elevated.
#: The upper edge, 0.498, is where superdense d5 sector i8 moves from f1 to
#: f0, which fails 1.09 times as often as float32 with one path and with eight.
HEADROOM_FRACTION = 0.45
#: The calibration behind ``HEADROOM_FRACTION`` and the calibrated evidence rows.
CALIBRATION_EVIDENCE = ("calibration: float32 and every count on the same shots, 50 "
                        "failures or 1,000,000 shots per arm, exact McNemar")
#: A comparison on two sets of shots, each alone and both together.
PLANNING_EVIDENCE = "float32 and the count on the same shots, two seeds, exact McNemar"

SECTOR_LOCAL, BP_FROZEN, BP_RECOMPUTED, BP_IN_PLACE, UNMODELLED = (
    "SectorLocal", "BpFrozen", "BpRecomputed", "BpInPlace", "Unmodelled")
#: Warning levels, in increasing severity (``QuantizationWarning.severity``).
LEVELS = ("info", "elevated", "high")
#: The resolution floor: the smallest message keeps at least this many codes,
#: a rounding error of at most an eighth of it. Between 3.9 and 17.9 codes a
#: calibrated count coarser than the rule's is separably worse than float32 or
#: the calibrator's count on 16 calibrations and indistinguishable on 38.
RESOLUTION_CODES = 4
#: A posterior ceiling below this fraction of H, two or more counts finer than
#: the count of the rule, is elevated. One count finer is separably worse than
#: float32 or the calibrator's count on 8 calibrations and indistinguishable on
#: 17, so it stays info.
HEADROOM_WARNING = 0.5
#: The measured parent column degrees of the BP kinds (surface 4 to bb72 9).
MEASURED_PARENT_DEGREES = (4, 9)
#: The measured iteration budgets of the in-place store (5 to 30).
MEASURED_BUDGETS = (5, 30)
#: The sector-local column degrees with a measured headroom cell: a degree
#: outside them is ``degree_extrapolated``, and an ``auto`` resolution that finds
#: no count holding the headroom there is not high. The i8 code interface (exact
#: interface, the same calibration) measures degree 2 (surface si1000 d5), 4 (superdense
#: d5/d9) and 6 (bb72/bb90).
MEASURED_LOCAL_DEGREES = (2, 6)


class EvidenceRow(NamedTuple):
    """Hold a measured collapse case that grades a decoder high."""

    id: str
    risk: str
    evidence: str
    sources: tuple[str, ...]


#: The evidence rows of the high level, quoted in the warning.
EVIDENCE_ROWS: Mapping[str, EvidenceRow] = MappingProxyType({row.id: row for row in (
    EvidenceRow("sector_i8_class_c",
                "sector passing i8 at fractional_bits >= 2 on local column degree 5-6",
                "local degree 6 (docs/quantization.md, Saturation in 8-bit sector passing): one path, bb72 f2 "
                "5,613 and f3 59,058 against 88 failures of float32 on 160,000 shots, bb90 f2 588 and f3 18,159 "
                "against 129 on 20,000; eight paths, bb72 f3 197 against 53 on 200,000, bb90 f3 1,256 against 60 "
                "on 40,000, f2 not separably worse (56 and 67)",
                (CALIBRATION_EVIDENCE,)),
    EvidenceRow("sector_i8_class_b",
                "sector passing i8 at fractional_bits >= 2 on local column degree 3-4",
                "local degree 4 (docs/quantization.md, Saturation in 8-bit sector passing): superdense d9, one "
                "path f2 4,897 and f3 46,492 against 53 failures of float32 on 360,000 shots, eight paths f2 71 "
                "and f3 193 against 51 on 1,360,000; superdense d5, one path f3 2,709 against 498 on 200,000, f2 "
                "not separably worse (519), eight paths neither",
                (CALIBRATION_EVIDENCE,)),
    EvidenceRow("bp_serial_lane_degree_9",
                "a serial integer BP lane (int8 frozen, int16 in place) on parent column degree >= 9",
                "bare BP on bb72, SerialHorizontalCheckwise at 8 and 20 iterations: every i8 and i16 "
                "count has more failures than float32 (at 20 iterations the least-bad i8 f3 242 and "
                "i16 f4 231 against 187 failures of 8,192)",
                (CALIBRATION_EVIDENCE,)),
    EvidenceRow("bp_int16_store_degree_9",
                "the Int16 store at fractional_bits 8 on parent column degree >= 9",
                "bb72: f8 135x the float failures at 8 iterations (two seeds); at 30 "
                "iterations (layered, M = 2) f8 71 against 50 failures of float32, f5 to f7 not "
                "separably worse",
                (PLANNING_EVIDENCE, CALIBRATION_EVIDENCE)),
    EvidenceRow("bp_recomputed_i8_coarse",
                "flooding int8 BP whose posterior ceiling holds twice its headroom H or more",
                "surface si1000 d5 SingleScanFlooding at 20 iterations: f0 122, f1 103 and f2 103 against "
                "81 failures of float32; f3, the 'auto' count, 87",
                (CALIBRATION_EVIDENCE,)),
    EvidenceRow("bp_recomputed_clipped",
                "recomputed (flooding) BP with clipped priors",
                "bb72 SingleScanFlooding i16 at 20 iterations: f12 5,104 against 2,391 failures of "
                "float32 on 8,192 shots",
                (CALIBRATION_EVIDENCE,)),
)})


def sector_class(degree: int) -> str:
    """Return a sector-local graph's structure class from its max column degree."""
    return "A" if degree <= 2 else "B" if degree <= 4 else "C" if degree <= 6 else "D"


class Cell(NamedTuple):
    """Hold a decoder's scale X and headroom H (``None`` when unmodelled)."""

    kind: str
    label: str
    structure_class: str
    degree: int
    scale: str | None
    headroom: float | None
    extrapolated: tuple[str, ...]
    unmodelled: tuple[str, ...]


def cell(kind: str, *, precision: str, degree: int, lmax: float,
         iterations: int | None, first_iteration_bound: float = 0.0, cap: float = 0.0,
         interface: str | None = None, forced: str | None = None) -> Cell:
    """Compute a decoder's headroom model and the headroom H its posterior ceiling needs.

    ``H = max(Lmax, HEADROOM_FRACTION x X)``, where X is the posterior scale for
    ``kind``. X is ``first_iteration_bound`` for ``BpFrozen`` and ``BpRecomputed``,
    ``iterations x first_iteration_bound`` for ``BpInPlace``, and
    ``lmax + degree x cap`` for ``SectorLocal`` or whenever a positive ``cap`` gives
    a smaller BP scale.

    Parameters
    ----------
    kind : str
        The native route kind (``quantization['route_kind']``): one of
        ``SectorLocal``, ``BpFrozen``, ``BpRecomputed``, ``BpInPlace`` and
        ``Unmodelled``.
    precision : {'i16', 'i8'}
        The public precision.
    degree : int
        The max column degree of the graph the integer state runs on.
    lmax : float
        The largest prior magnitude (LLR) after the decoder's float clip.
    iterations : int or None
        The BP iteration budget T (the in-place scale grows with it).
    first_iteration_bound : float, optional
        S1 (LLR; the native ``first_iteration_bound``).
    cap : float, optional
        The message cap m (LLR; 0: none).
    interface : str, optional
        The sector interface rule (recorded in the label).
    forced : str, optional
        Reason the decoder is unmodelled regardless of ``kind`` (``'cuda'``,
        ``'cuda_mixed_axes'``, ``'product_sum'``).

    Returns
    -------
    Cell
        For an unmodelled case, ``scale`` (the formula for X) and ``headroom``
        are ``None``, and ``unmodelled`` gives the reason. ``extrapolated``
        lists any degree or budget outside the measured range
        (``degree_extrapolated``, ``budget_extrapolated``).
    """
    label = kind if interface is None else f"{kind}/{interface}"
    structure = sector_class(degree) if kind == SECTOR_LOCAL else "parent"
    unmodelled: tuple[str, ...] = ()
    if forced is not None:
        unmodelled = ("unmodelled_kind", forced)
    elif kind not in (SECTOR_LOCAL, BP_FROZEN, BP_RECOMPUTED, BP_IN_PLACE) or (
            kind == BP_FROZEN and precision != "i8") or (kind == BP_IN_PLACE and precision == "i8"):
        # The freeze runs at int8 only; an unfrozen int8 store has no measured cell.
        unmodelled = ("unmodelled_kind",)
    elif kind == BP_IN_PLACE and iterations is None:
        unmodelled = ("unmodelled_kind", "budget_unknown")
    elif kind == SECTOR_LOCAL and cap <= 0.0:
        unmodelled = ("unmodelled_kind",)
    if unmodelled:
        return Cell(kind, label, structure, degree, None, None, (), unmodelled)
    measured, extrapolated = MEASURED_PARENT_DEGREES, []
    if kind == SECTOR_LOCAL:
        measured, scale = MEASURED_LOCAL_DEGREES, f"{lmax:.3g} + {degree} x cap {cap:g}"
        value = lmax + degree * cap
    else:
        rounds = 1 if kind != BP_IN_PLACE else cast(int, iterations)
        scale, value = (f"S1 {first_iteration_bound:.3g}" if rounds == 1 else f"T {rounds} x S1 {first_iteration_bound:.3g}"), rounds * first_iteration_bound
        if cap > 0.0 and lmax + degree * cap < value:
            scale, value = f"{lmax:.3g} + {degree} x clamp {cap:g}", lmax + degree * cap
        if kind == BP_IN_PLACE and not MEASURED_BUDGETS[0] <= rounds <= MEASURED_BUDGETS[1]:
            extrapolated.append("budget_extrapolated")
    if not measured[0] <= degree <= measured[1]:
        extrapolated.insert(0, "degree_extrapolated")
    headroom = max(lmax, HEADROOM_FRACTION * value)
    return Cell(kind, label, structure, degree, f"{HEADROOM_FRACTION:g} x ({scale})", headroom,
                tuple(extrapolated), ())


def _feasible(record: Mapping[str, Any]) -> bool:
    """Return whether *record* has no clipped or sign-flipped priors.

    No nonzero prior is stored as zero (a sub-step prior keeps its sign as code
    +-1 in every integer decoder), so zeroing is not a constraint.
    """
    priors = record["priors"]
    return int(priors["clipped"]) == 0 and int(priors["sign_flipped"]) == 0


def resolution_count(band: tuple[int, int], *, lmin: float, offset: float,
                     normalization: float) -> float:
    """Return ``f_res = min{f in band : m_min 2^f >= RESOLUTION_CODES}``, or ``inf`` if unreachable.

    ``m_min = normalization x max(Lmin - offset, 0)`` is the smallest message
    magnitude after the min-sum transform. When ``m_min = 0`` (an offset at or
    above the smallest prior), the floor is unreachable. When there is no
    nonzero prior, return ``band[0]``.
    """
    if lmin <= 0.0:
        return band[0]
    smallest = normalization * max(lmin - offset, 0.0)
    if smallest <= 0.0:
        return math.inf
    return next((f for f in range(band[0], band[1] + 1)
                 if smallest * 2.0 ** f >= RESOLUTION_CODES), math.inf)


class AutoResolution(NamedTuple):
    """Hold what :func:`resolve_auto` chose and why."""

    count: int  # type: ignore[assignment]  # the field shadows tuple.count
    interval: tuple[int, int] | None
    reasons: tuple[str, ...]
    any_feasible: bool


def resolve_auto(*, band: tuple[int, int], default: int, cell: Cell, lmin: float,
                 posterior_codes: int, offset: float, normalization: float,
                 report_at: Callable[[int], Mapping[str, Any]]) -> AutoResolution:
    """Choose ``fractional_bits='auto'`` deterministically for one decoder problem without sampling.

    Pick the finest feasible count whose posterior ceiling is at least the
    required headroom H, stepping to coarser counts if the quantised priors
    clip or flip sign. Also report whether the resolution floor is met.

    Parameters
    ----------
    band : (int, int)
        The decoder's inclusive native range.
    default : int
        The decoder's default count, used as the target when unmodelled and as the fallback.
    cell : Cell
        The decoder's headroom model (:func:`cell`).
    lmin : float
        The smallest nonzero prior magnitude (LLR).
    posterior_codes : int
        The posterior ceiling P in codes; the ceiling at count f is ``P 2^-f``.
    offset, normalization : float
        The min-sum transform (``m_min = normalization x max(Lmin - offset, 0)``).
    report_at : callable
        Return the native quantisation report for count ``f``
        (``_core._quantization_report`` or ``_core._sector_quantization_report``).
        Raising ``ValueError`` marks ``f`` as infeasible.

    Returns
    -------
    AutoResolution
        ``count`` is the chosen width. ``interval`` is
        ``[max(lo, f_res), min(hi, f_head)]`` where both H and the floor hold
        (``None`` when empty). ``reasons`` lists any of
        ``resolution_unreachable``, ``resolution_sacrificed`` (count below the
        floor), ``headroom`` (no count reaches H, so the coarsest is tried),
        ``no_feasible_count`` (default kept) and ``unmodelled_kind`` (no
        headroom model).

    Notes
    -----
    A modelled case picks the largest feasible count with ``f <= f_head``, or
    the coarsest count when none reaches H. An unmodelled case has no headroom
    target. It picks the feasible count in ``interval`` closest to ``default``
    (breaking ties towards the larger count), or else the feasible count in
    ``band`` closest to ``default`` (breaking ties towards the smaller count
    to keep more headroom).
    """
    lo, hi = band
    reasons: list[str] = []
    f_res = resolution_count(band, lmin=lmin, offset=offset, normalization=normalization)
    if lmin > 0.0 and normalization * max(lmin - offset, 0.0) <= 0.0:
        reasons.append("resolution_unreachable")
    if cell.headroom is None:
        reasons.extend(cell.unmodelled)
        f_head: int | None = hi
    else:
        f_head = max((f for f in range(lo, hi + 1)
                      if posterior_codes * 2.0 ** -f >= cell.headroom), default=None)
    verdicts: dict[int, bool] = {}

    def feasible(f: int) -> bool:
        if f not in verdicts:
            try:
                verdicts[f] = _feasible(report_at(f))
            except ValueError:
                verdicts[f] = False
        return verdicts[f]

    interval = None
    if f_head is not None and f_res != math.inf and max(lo, int(f_res)) <= f_head:
        interval = (max(lo, int(f_res)), f_head)
    # Candidates in order of preference, so the first feasible one is the
    # answer and usually the only report read.
    candidates: Iterable[int]
    if cell.headroom is not None:
        if f_head is None:
            reasons.append("headroom")
        candidates = (lo,) if f_head is None else range(f_head, lo - 1, -1)
    else:
        candidates = [*([] if interval is None else sorted(
            range(interval[0], interval[1] + 1), key=lambda f: (abs(f - default), -f))),
            *sorted(range(lo, hi + 1), key=lambda f: (abs(f - default), f))]
    count = next((f for f in candidates if feasible(f)), None)
    if count is None:
        count = default
        reasons.append("no_feasible_count")
    elif count < f_res:
        reasons.append("resolution_sacrificed")
    any_feasible = any(feasible(f) for f in range(lo, hi + 1)) if "no_feasible_count" in reasons else True
    return AutoResolution(int(count), interval, tuple(dict.fromkeys(reasons)), any_feasible)


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------

class Classification(NamedTuple):
    """Store a decoder record's warning level and the facts behind it."""

    level: str
    reasons: tuple[str, ...]
    evidence: tuple[EvidenceRow, ...]
    cell: Cell
    ratio: float | None
    details: tuple[str, ...]


#: Reasons that make a record high, and those that make it elevated
#: (``no_feasible_count``, and ``headroom`` from 'auto', are high in a measured cell).
_HIGH_REASONS = frozenset({"clipped", "sign_flipped", "zeroed_prior", "known_risky"})
_ELEVATED_REASONS = frozenset({"headroom", "resolution_floor", "resolution_unreachable",
                               "resolution_sacrificed", "zeroed_below_step", "unmodelled_kind"})


def transform_llr(record: Mapping[str, Any]) -> tuple[float, float]:
    """Convert a record's transform codes to ``(offset, normalization)``."""
    transform = record["transform"]
    q15 = int(transform.get("normalization_q15", 0))
    return float(transform.get("offset", 0)) * float(record["step"]), (q15 / 32768.0 if q15 else 1.0)


def message_bound(record: Mapping[str, Any]) -> float:
    """Return a record's message cap m (LLR), the smaller of its clamp and family cap, or 0 if none.

    The codes saturate at the record's ceiling, which then caps the messages.
    """
    transform = record["transform"]
    codes = [int(transform.get(name, 0)) for name in ("clamp", "cap")]
    return min((code for code in codes if code > 0), default=0) * float(record["step"])


def record_cell(record: Mapping[str, Any], *, precision: str, iterations: int | None,
                forced: str | None = None, cap: float | None = None) -> Cell:
    """Evaluate :func:`cell` from *record* (``cap`` overrides :func:`message_bound`)."""
    priors, structure = record["priors"], record["structure"]
    return cell(record["route_kind"], precision=precision,
                degree=int(structure["max_col_degree"]), lmax=float(priors["max_abs"]),
                iterations=iterations, first_iteration_bound=float(structure["first_iteration_bound"]),
                cap=message_bound(record) if cap is None else cap,
                interface=record.get("interface"), forced=forced)


def classify(record: Mapping[str, Any], *, precision: str, group: str, iterations: int | None,
             offset: float | None = None, normalization: float | None = None,
             forced: str | None = None, auto: AutoResolution | None = None,
             cap: float = 0.0) -> Classification:
    """Grade one native ``quantization`` record as ``'info'``, ``'elevated'`` or ``'high'``.

    A record is ``'high'`` for clipped priors, sign flips, a zeroed prior of at
    least one step, no feasible ``'auto'`` count in a measured case (or no
    feasible count in the band at all), no ``'auto'`` count meeting the headroom
    in a measured case, or a match in :data:`EVIDENCE_ROWS`.
    A record is ``'elevated'`` when ``ratio = ceiling / H`` is below
    ``HEADROOM_WARNING`` (at least two counts finer than the rule's count, where
    ``ratio >= 1``), when the resolution floor is missed (including
    ``resolution_sacrificed``), for a zeroed prior below one step, or when the
    case is unmodelled.

    Parameters
    ----------
    record : mapping
        The decoder's native record, or one from ``_core._quantization_report``.
    precision : {'i16', 'i8'}
        The public precision.
    group : {'lane', 'repair', 'store', 'sector'}
        The decoder group.
    iterations : int or None
        The BP iteration budget.
    offset, normalization : float, optional
        The min-sum transform in LLR, read from the record when omitted.
    forced : str, optional
        Reason the decoder is unmodelled regardless of ``route_kind`` (``'cuda'``,
        ``'cuda_mixed_axes'``, ``'product_sum'``).
    auto : AutoResolution, optional
        The ``'auto'`` resolution that produced this count, whose reasons are included.
    cap : float, optional
        The decoder's message cap m in LLR (0 uses :func:`message_bound`,
        which saturates at the record's ceiling).

    Returns
    -------
    Classification
    """
    priors = record["priors"]
    count = int(record["fractional_bits"])
    lmax, lmin = float(priors["max_abs"]), float(priors["min_abs_nonzero"])
    if offset is None or normalization is None:
        offset, normalization = transform_llr(record)
    here = record_cell(record, precision=precision, iterations=iterations, forced=forced,
                       cap=cap or None)
    reasons: list[str] = []
    details: list[str] = []
    high = False
    if int(priors["clipped"]):
        reasons.append("clipped")
        details.append(f"{priors['clipped']} priors clipped at the ceiling")
    if int(priors["sign_flipped"]):
        reasons.append("sign_flipped")
        details.append(f"{priors['sign_flipped']} nonzero priors stored with the opposite sign")
    if int(priors["zeroed"]):
        deep = float(priors["zeroed_max_steps"]) >= 1.0
        reasons.append("zeroed_prior" if deep else "zeroed_below_step")
        details.append(f"{priors['zeroed']} nonzero priors stored as zero (up to "
                       f"{float(priors['zeroed_max_steps']):.2f} steps)")
    ceiling = float(record["posterior_ceiling"])
    ratio = None
    if here.headroom is None:
        reasons.extend(here.unmodelled)
        details.append(f"route {here.label} at {precision} has no calibrated headroom")
    else:
        # No nonzero prior needs no headroom (a window inner without one).
        ratio = ceiling / here.headroom if here.headroom > 0.0 else math.inf
        reasons.extend(here.extrapolated)
        if ratio < HEADROOM_WARNING:
            need = f"H = max(Lmax {lmax:.3g}, {here.scale}) = {here.headroom:.1f} LLR"
            reasons.append("headroom")
            details.append(f"posterior headroom {ratio:.2f} (ceiling {ceiling:g} LLR < "
                           f"{HEADROOM_WARNING:g} x {need}, route {here.label}"
                           f"{', extrapolated' if here.extrapolated else ''})")
    smallest = normalization * max(lmin - offset, 0.0)
    if lmin <= 0.0:
        pass  # no nonzero prior: nothing for the floor to keep
    elif smallest <= 0.0:
        reasons.append("resolution_unreachable")
        details.append(f"the min-sum offset {offset:g} LLR reaches the smallest prior {lmin:.3g} LLR")
    elif smallest * 2.0 ** count < RESOLUTION_CODES:
        reasons.append("resolution_floor")
        details.append(f"the smallest message holds {smallest * 2.0 ** count:.1f} codes "
                       f"(< {RESOLUTION_CODES})")
    if auto is not None:
        for reason in auto.reasons:
            if reason not in reasons:
                reasons.append(reason)
        if "resolution_sacrificed" in auto.reasons:
            details.append("fractional_bits='auto' kept the headroom and gave up the resolution floor")
        if "headroom" in auto.reasons:
            high = high or not here.extrapolated
            details.append("fractional_bits='auto' found no count that holds the headroom and runs the coarsest")
        if "no_feasible_count" in auto.reasons:
            high = high or here.headroom is not None and not here.extrapolated or not auto.any_feasible
            details.append("fractional_bits='auto' found no feasible count and kept the default")
    evidence = _evidence(here, precision=precision, group=group, count=count, ratio=ratio,
                         clipped=int(priors["clipped"]))
    if evidence:
        reasons.append("known_risky")
    high = high or bool(_HIGH_REASONS.intersection(reasons))
    level = "high" if high else "elevated" if (
        _ELEVATED_REASONS.intersection(reasons) or "no_feasible_count" in reasons) else "info"
    return Classification(level, tuple(sorted(dict.fromkeys(reasons))), evidence, here, ratio,
                          tuple(details))


def _evidence(here: Cell, *, precision: str, group: str, count: int,
              ratio: float | None, clipped: int) -> tuple[EvidenceRow, ...]:
    """Return the evidence rows a decoder matches."""
    ids = []
    if here.kind == SECTOR_LOCAL and precision == "i8":
        if here.structure_class == "C" and count >= 2:
            ids.append("sector_i8_class_c")
        elif here.structure_class == "B" and count >= 2:
            ids.append("sector_i8_class_b")
    serial = here.kind == BP_FROZEN if precision == "i8" else here.kind == BP_IN_PLACE
    if serial and group == "lane" and here.degree >= 9:  # measured on BP alone
        ids.append("bp_serial_lane_degree_9")
    if here.kind == BP_IN_PLACE and group == "store" and precision == "i16" and count >= 8 and here.degree >= 9:
        ids.append("bp_int16_store_degree_9")
    if here.kind == BP_RECOMPUTED and precision == "i8" and ratio is not None and ratio >= 2.0:
        ids.append("bp_recomputed_i8_coarse")
    if here.kind == BP_RECOMPUTED and clipped:
        ids.append("bp_recomputed_clipped")
    return tuple(EVIDENCE_ROWS[i] for i in ids)


# ---------------------------------------------------------------------------
# owner problems and cases
# ---------------------------------------------------------------------------

def _digest(*arrays: Any) -> str:
    """Compute a SHA-256 problem fingerprint over the bytes of *arrays*."""
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


#: The smallest channel probability every native conversion clamps to
#: (``FloatTraits<T>::p_min()`` in ``src_cpp/ldpc/decoders/core/channel_llr.hpp``).
_P_MIN = 1e-12


def float32_llrs(name: str, values: Any) -> np.ndarray:
    """Compute the priors of an ensemble message store as float64 values.

    Ensemble stores keep float32 channel LLRs. Given LLRs are rounded to
    float32. Probabilities are rounded to float32, clamped into ``[p_min, U]``
    and converted as ``log((1 - p) / p)`` with the ratio in float32 arithmetic
    (``bsc_prob_to_llr_prevalidated<float>``). ``U`` is
    ``bsc_prob_upper_bound<float>``, the largest float32 below 0.5 (17 ulps
    below) whose prior clears the flooding decision band. This computes the
    correctly rounded float32 logarithm, matching libm's ``logf`` on every
    measured fixture (any difference would be a ``logf`` value one ulp away).
    """
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    result: np.ndarray
    if name == "channel_llrs":
        result = values.astype(np.float32).astype(np.float64)
        return result
    low = np.float32(_P_MIN)
    high = np.float32(0.5) - low
    if not high < np.float32(0.5):
        high = np.nextafter(np.float32(0.5), np.float32(0.0))
    # Stepped down until the prior clears ``bp::llr_zero_tolerance<float>``.
    tolerance = np.float32(16.0) * np.finfo(np.float32).eps
    while not np.log((np.float32(1.0) - high) / high) > tolerance:
        high = np.nextafter(high, np.float32(0.0))
    with np.errstate(all="ignore"):
        probabilities = np.minimum(np.maximum(values.astype(np.float32), low), high)
        ratio = (np.float32(1.0) - probabilities) / probabilities
        result = np.log(ratio.astype(np.float64)).astype(np.float32).astype(np.float64)
        return result


class _Reported:
    """Cache a decoder's quantisation reports by fraction width and fingerprint its arrays."""

    _reports: dict[Any, dict[str, Any]]

    def _arrays(self) -> tuple[Any, ...]:
        """Return the arrays for the digest."""
        raise NotImplementedError

    def seed(self, count: int, record: Mapping[str, Any]) -> None:
        """Cache a built decoder's native record as the report for *count*."""
        self._reports.setdefault(count, dict(record))

    @functools.cached_property
    def _fingerprint(self) -> str:
        return _digest(*self._arrays())

    def fingerprint(self) -> str:
        return self._fingerprint


class LaneProblem(_Reported):
    """Hold the parity-check matrix and priors for a BP decoder's quantisation reports.

    ``report_at(f)`` calls ``_core._quantization_report`` with the decoder's
    precision, route kind and min-sum transform to compute the codes at fraction
    width ``f``. Once built, the decoder's record is cached at its width
    (:meth:`seed`), avoiding another report for count-independent inputs or for
    the default width. ``float32=True`` selects float32 priors for ensemble
    message stores (:func:`float32_llrs`). Single-path decoders use float64
    priors.
    """

    def __init__(self, pcm: Any, priors: tuple[str, Any], *, precision: str, kind: str,
                 offset: float = 0.0, normalization: float = 1.0, clamp: float = 0.0,
                 float32: bool = False):
        name, values = priors
        # Snapshots of the caller's mutable arrays: a deferred report reads the problem the owner was built on.
        values = np.array(values, dtype=np.float64)
        if isinstance(pcm, (np.ndarray, list, tuple)):
            pcm = np.array(pcm)
        elif hasattr(pcm, "tocsr"):
            pcm = pcm.copy()
        self.pcm, self._given, self._float32 = pcm, (name, values), float32
        self.precision = precision
        self.kind, self.offset, self.normalization, self.clamp = kind, offset, normalization, clamp
        self._reports: dict[Any, dict[str, Any]] = {}

    @functools.cached_property
    def _priors(self) -> tuple[str, np.ndarray]:
        """Return the priors in the decoder's arithmetic, converted on first use."""
        name, values = self._given
        if self._float32:
            return "channel_llrs", float32_llrs(name, values)
        return name, np.asarray(values, dtype=np.float64).reshape(-1)

    @property
    def name(self) -> str:
        return self._priors[0]

    @property
    def values(self) -> np.ndarray:
        return self._priors[1]

    @functools.cached_property
    def matrix(self) -> Any:
        """Return the graph as a ``PCM``, converting a dense input only once."""
        from .. import _core
        return _core._window_pcm(self.pcm)

    def report_at(self, count: int, ceilings: tuple[str, int, int] | None = None) -> dict[str, Any]:
        """Return the report at ``count``, with optional CUDA ``ceilings`` ``(precision, I, J)``.

        With ``ceilings``, messages saturate at ``2^(I + F) - 1`` codes and the
        posterior at ``2^(J + F) - 1``. The format keeps its full-width label,
        matching how CUDA decoders label narrowed formats.
        """
        key = count if ceilings is None else (count, *ceilings)
        if key not in self._reports:
            self._reports[key] = self._report(count, ceilings)
        return self._reports[key]

    def _report(self, count: int, ceilings: tuple[str, int, int] | None = None) -> dict[str, Any]:
        from .. import _core
        precision, magnitude, posterior = self.precision, 0, 0
        if ceilings is not None:
            precision, integer, posterior_integer = ceilings
            magnitude, posterior = 1 + integer + count, (1 << (posterior_integer + count)) - 1
        priors: dict[str, Any] = {self.name: self.values}
        record = _core._quantization_report(
            self.matrix, **priors, precision=precision,
            fractional_bits=count, quant_magnitude_bits=magnitude, route_kind=self.kind,
            posterior_ceiling=posterior, min_sum_offset=self.offset,
            min_sum_normalization=self.normalization,
            min_sum_clamp=self.clamp if precision == "i16" else 0.0)
        if ceilings is not None:
            total = _TOTAL_BITS[precision]
            record.update(total_bits=total, magnitude_bits=total - 1 - count,
                          q_format=f"Q{total - 1 - count}.{count}", token=f"{precision}f{count}")
        return record

    def _arrays(self) -> tuple[Any, ...]:
        return (np.asarray(self.matrix.csr_ptr), np.asarray(self.matrix.csr_ind),
                np.frombuffer(self.name.encode(), dtype=np.uint8), self.values)


class _SectorProblem(_Reported):
    """Hold a sector decoder's local model and lowered native numerical keywords.

    Construction and ``'auto'`` resolution keep ``proof`` and
    ``window_proof_model``. After construction, :meth:`_reporting_copy` omits
    them so later reports validate the local model under the syndrome proof.
    ``report_at(f)`` calls ``_core._sector_quantization_report`` at
    ``message_frac_bits=f`` with the same interface rule, cap, wide-interface
    mode and quantiser. The decoder's record is cached at its count
    (:meth:`seed`).
    """

    def __init__(self, model: Any, keywords: Mapping[str, Any], *, dtype: str = "float32"):
        self.model, self.keywords, self.dtype = model, dict(keywords), dtype
        self._reports: dict[int, dict[str, Any]] = {}

    def _reporting_copy(self) -> _SectorProblem:
        """Return a copy without ``proof`` and ``window_proof_model`` after construction."""
        result = _SectorProblem(self.model, {key: value for key, value in self.keywords.items()
                                           if key not in ("proof", "window_proof_model")}, dtype=self.dtype)
        result._reports.update(self._reports)
        if "_fingerprint" in self.__dict__:
            result.__dict__["_fingerprint"] = self.__dict__["_fingerprint"]
        return result

    def report_at(self, count: int) -> dict[str, Any]:
        from .. import _core
        if count not in self._reports:
            report = _core._sector_quantization_report(
                self.model.native, dtype=self.dtype, **{**self.keywords, "message_frac_bits": count})
            if report is None:  # every path overrides the integer store with floating state
                raise ValueError("no integer local store runs")
            self._reports[count] = report
        return self._reports[count]

    def _arrays(self) -> tuple[Any, ...]:
        native = self.model.native
        matrix = native.parent_pcm
        return (np.asarray(matrix.csr_ptr), np.asarray(matrix.csr_ind),
                np.asarray(native.llr, dtype=np.float64))


@dataclasses.dataclass(frozen=True)
class Case:
    """Hold the decoder context needed to classify a quantisation record.

    ``band`` and ``default`` are the decoder's native range and default count.
    ``iterations`` is the BP budget. ``offset``, ``normalization`` and ``clamp``
    give the min-sum transform in LLR. ``cap`` is the message cap in LLR
    (``llr_cap`` or a smaller positive ``min_sum_clamp`` for sector passing,
    ``min_sum_clamp`` on a CUDA serial int8 decoder, or 0 to read from the
    record). ``forced`` marks an unmodelled decoder (``'cuda'`` when derived
    from a CUDA decoder, ``'cuda_mixed_axes'`` for a mixed-axis CUDA ensemble,
    or ``'product_sum'``). ``kind`` is the route kind predicted before
    construction. The native record states the kind that runs.
    """

    owner: str
    group: str
    precision: str
    kind: str
    band: tuple[int, int]
    default: int
    iterations: int | None = None
    offset: float = 0.0
    normalization: float = 1.0
    clamp: float = 0.0
    forced: str | None = None
    cap: float = 0.0


def auto_resolution(case: Case, problem: Any) -> AutoResolution:
    """Resolve ``'auto'`` for one decoder problem (:func:`resolve_auto`).

    Read the count-independent inputs (Lmax, Lmin, S1, column degree, message
    cap and posterior ceiling in codes) from the report at ``case.default``, or
    at the finest count in ``case.band`` that the quantiser accepts (a small
    offset can round to zero at coarse counts). If the family cap saturates
    there, read it at the lowest count in ``case.band``. Check each candidate
    count against its report. If the quantiser rejects every count in the band,
    keep ``case.default`` (``no_feasible_count``).
    """
    lo, hi = case.band
    record = None
    for count in (case.default, *range(hi, lo - 1, -1)):
        with contextlib.suppress(ValueError):
            record = problem.report_at(count)
            break
    if record is None:
        return AutoResolution(case.default, None, ("no_feasible_count",), False)
    priors, cap = record["priors"], case.cap or None
    if cap is None and int(record["transform"].get("cap", 0)) >= int(record["magnitude_codes"]):
        with contextlib.suppress(ValueError):
            cap = message_bound(problem.report_at(case.band[0]))
    here = record_cell(dict(record, route_kind=case.kind), precision=case.precision,
                       iterations=case.iterations, forced=case.forced, cap=cap)
    return resolve_auto(band=case.band, default=case.default, cell=here,
                        lmin=float(priors["min_abs_nonzero"]),
                        posterior_codes=int(record["posterior_codes"]), offset=case.offset,
                        normalization=case.normalization, report_at=problem.report_at)


def band_case(owner: str, band_owner: str, precision: str, *, kind: str, vertical: bool = False,
              **fields: Any) -> Case:
    """Build a :class:`Case` from the native band row's range and default."""
    row = bands()[(band_owner, precision)]
    group = {"direct_lane": "lane", "repair_lane": "repair", "sector": "sector"}.get(band_owner, "store")
    return Case(owner, group, precision, kind, (row.lo, row.hi),
                row.default_vertical if vertical else row.default, **fields)


def resolve_count(requested: Any, case: Case, problem: Any) -> tuple[Any, AutoResolution | None]:
    """Replace ``'auto'`` with its resolved count. Any other value is returned as given."""
    if not (isinstance(requested, str) and requested == "auto"):
        return requested, None
    resolution = auto_resolution(case, problem)
    return resolution.count, resolution
