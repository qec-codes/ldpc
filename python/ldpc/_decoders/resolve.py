"""Map central decoder options to the arguments each native class accepts."""
from __future__ import annotations

import numbers
import re
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Mapping, NoReturn

from .._core import SerialEnsembleColouring
from .integer_formats import checked_count, whole_number
from .keywords import _ENSEMBLE_SCHEDULE_AXES, _PRECISIONS


def _normalise_enum_name(value: Any) -> str | None:
    if value is None:
        return None
    return getattr(value, "name", str(value).split(".")[-1])


@dataclass(frozen=True)
class CentralDecoderSpec:
    """Record a central class and its native classes by ``precision``."""

    name: str
    kind: str
    pipeline: str | None
    is_ensemble: bool
    has_bp: bool
    lanes: Mapping[str, type]
    native_core: ModuleType
    ensemble_precision_rules: Mapping[str, Mapping[str, Any]]

    @property
    def precisions(self) -> tuple[str, ...]:
        return tuple(name for name in _PRECISIONS if _lane_name_for(self, name) in self.lanes)


def _reject(spec: CentralDecoderSpec, message: str) -> NoReturn:
    """Raise ``ValueError`` prefixed with ``spec.name``."""
    raise ValueError(f"{spec.name}: {message}")


def checked_precision(owner: str, precision: Any) -> str:
    """Validate *precision* against the supported names and return it."""
    if not isinstance(precision, str) or precision not in _PRECISIONS:
        raise ValueError(f"{owner}: precision must be one of {list(_PRECISIONS)}; got {precision!r}")
    return precision


def _resolved_ensemble_i8(
    spec: CentralDecoderSpec,
    fractional_bits: Any,
) -> tuple[type, dict[str, Any]]:
    """Resolve the int8 member store on the float32 ensemble decoder.

    Members dequantise their posteriors before aggregation. The default
    fractional width depends on the schedule and cohort size, which the
    native constructor knows once it has the members. An omitted width
    therefore passes through as the library's sentinel.
    """
    native = spec.lanes.get("f32")
    if native is None:
        _reject(
            spec,
            "precision='i8' names the int8 member store, which this build does "
            f"not have; supported precisions are {list(spec.precisions)}",
        )
    return native, {
        "message_precision": spec.native_core.SerialEnsembleMessagePrecision.Int8,
        "message_frac_bits": (_ENSEMBLE_I8_FRAC_BITS_FROM_SCHEDULE if fractional_bits is None
                              else checked_count(spec.name, fractional_bits, "i8", "ensemble_store")),
    }


def refuse_non_probability(owner: str, keyword: str, value: Any, llrs: str | None = "as channel_llrs",
                           values: Any = None) -> None:
    """Raise ``ValueError`` if *value* contains NaN or any entry outside 0 to 1.

    *llrs* names where to pass log-likelihood ratios in the error message, and
    *values* is a pre-converted float64 array if available. ``None`` entries are
    left for the native reader to reject as non-numeric."""
    import numpy as np

    if values is None:
        values = np.asarray(value, dtype=float)
    if values.size and not (values.min() >= 0 and values.max() <= 1):  # NaN fails both
        wrong = values[~((values >= 0) & (values <= 1))].flat[0]
        if np.isnan(wrong) and None in np.asarray(value, dtype=object).ravel().tolist():
            return
        raise ValueError(f"{owner}: {keyword} must be probabilities from 0 to 1; got {wrong:g}"
                         + (f". Pass log-likelihood ratios {llrs}" if llrs else ""))


def per_bit_prior(owner: str, keyword: str, value: Any, pcm: Any, llrs: str | None = "as channel_llrs") -> Any:
    """Validate *value* for *keyword* and expand a scalar prior across *pcm*'s columns.

    A scalar prior becomes one probability per bit. A 1D sequence is passed
    through for the native length check. Booleans, strings, matrices, NaNs and
    entries outside 0 to 1 raise ``ValueError`` naming *keyword* (using *llrs*
    via :func:`refuse_non_probability`).
    """
    import numpy as np

    if (isinstance(value, numbers.Real) or getattr(value, "ndim", None) == 0) and not isinstance(value, bool):
        refuse_non_probability(owner, keyword, value, llrs)
        shape = np.shape(pcm) if getattr(pcm, "bit_count", None) is None else (0, pcm.bit_count)
        return [float(value)] * int(shape[1]) if len(shape) == 2 else value
    try:
        values = None if isinstance(value, (bool, str, bytes)) else np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        values = None
    if values is None or values.ndim != 1:
        try:
            shape = np.shape(value)
        except ValueError:
            shape = ()
        got = f"shape {shape}" if shape and not isinstance(value, (str, bytes)) else repr(value)
        raise ValueError(f"{owner}: {keyword} must be a probability or one per bit; got {got}")
    refuse_non_probability(owner, keyword, value, llrs, values)
    return value


#: The native sentinel for "the int8 store's per-schedule default width";
#: see SerialEnsembleOptions::kMessageFracBitsFromSchedule.
_ENSEMBLE_I8_FRAC_BITS_FROM_SCHEDULE = -1


def _resolved_precision(
    spec: CentralDecoderSpec,
    precision: str,
    fractional_bits: Any,
) -> tuple[type, dict[str, Any]]:
    """Resolve ``precision`` to a native class and its store keywords."""
    if precision == "i8" and spec.is_ensemble:
        return _resolved_ensemble_i8(spec, fractional_bits)
    if not spec.is_ensemble and precision in ("i16", "i8") and precision in spec.lanes:
        # A direct integer lane owns its arithmetic and validates the width.
        kwargs = {} if fractional_bits is None else {
            "frac_bits": checked_count(spec.name, fractional_bits, precision, "direct_lane")}
        return spec.lanes[precision], kwargs

    # Without a direct int16 lane, i16 requests an ensemble store. A
    # standalone solver with a float32 lane refuses that store below.
    native = spec.lanes.get("f32" if precision == "i16" else precision)
    if native is None:
        _reject(spec, f"precision={precision!r} is not supported; supported precisions are {list(spec.precisions)}")
    if not spec.is_ensemble:
        if fractional_bits is not None:
            if spec.has_bp:
                checked_count(spec.name, fractional_bits, precision, "direct_lane")
            _reject(spec, f"fractional_bits={fractional_bits!r}: a standalone solver has no fixed-point message store; "
                          "omit it")
        if precision == "i16":
            _reject(
                spec,
                f"precision={precision!r} needs a fixed-point message store, which a standalone solver does not "
                f"have; supported precisions are {list(spec.precisions)}",
            )
        return native, {}

    store_kwargs: dict[str, Any] = {}
    if fractional_bits is not None:
        store_kwargs["message_frac_bits"] = checked_count(spec.name, fractional_bits, precision, "ensemble_store")
    if precision == "i16":
        store = getattr(spec.native_core.SerialEnsembleMessagePrecision, "Int16", None)
        if store is None:
            _reject(
                spec,
                f"precision={precision!r} (Q10.5) has no message "
                "store in this build; supported precisions are "
                f"{list(spec.precisions)}",
            )
        store_kwargs["message_precision"] = store
        store_kwargs.setdefault("message_frac_bits", 5)
    return native, store_kwargs


def layer_groups(owner: str, layers: Any) -> list[list[int]]:
    """Read ``layers`` (an iterable of iterables of integers) once into lists. ``int(value)`` would convert ``1.7``,
    ``'1'`` and ``True`` to 1, letting an invalid partition pass."""
    if isinstance(layers, (str, bytes)) or not hasattr(layers, "__iter__"):
        raise ValueError(f"{owner}: layers must be a sequence of layers, each a sequence of axis indices; got {layers!r}")
    groups: list[list[int]] = []
    for position, group in enumerate(layers):
        if isinstance(group, (str, bytes)) or not hasattr(group, "__iter__"):
            raise ValueError(f"{owner}: layers[{position}] must be a sequence of axis indices; got {group!r}")
        groups.append([])
        for slot, value in enumerate(group):
            index = whole_number(value)
            if index is None:
                raise ValueError(f"{owner}: layers[{position}][{slot}] must be an integer axis index; got {value!r}")
            groups[-1].append(index)
    return groups


#: The ``layered`` a plan compiled on CUDA hands an owner in place of an omitted
#: answer: layered wherever the owner can run it, as its constructors do. A lane
#: without a layered order keeps its own: a flooding schedule and a code with too
#: few layer orders for the cohort.
class _Inferred(str):
    """String sentinel for option freezing, matched by identity so callers cannot pass it."""


LAYERED_INFERRED = _Inferred("inferred")


def omitted_cuda_layered(*, has_bp: bool, is_ensemble: bool, schedule: Any, check_update: Any,
                         explicit_order: bool) -> bool:
    """Return whether a CUDA decoder runs layered when ``layered`` is omitted."""
    update = _normalise_enum_name(check_update if check_update is not None else "MinSum")
    serial_update = update == "MinSum" or (not is_ensemble and update == "ProductSum")
    return (has_bp and not explicit_order and serial_update
            and (schedule is None or getattr(schedule, "name", schedule) in _ENSEMBLE_SCHEDULE_AXES))


def _resolved_layered(
    spec: CentralDecoderSpec,
    layered: Any,
    layers: Any,
) -> tuple[bool, list[list[int]] | None, bool]:
    """Resolve ``layered`` / ``layers`` into (layered, layers, was_named).

    When ``layered`` is ``None``, it is ``False``. ``True`` and ``False`` set it
    directly. ``layers`` supplies a custom partition and
    implies ``layered=True``, so passing it with ``layered=False`` raises
    ``ValueError``.

    Wherever ``layers`` is accepted, each group holds indices along the
    scheduled axis (**check rows on the horizontal axis, bit columns on the
    vertical one**). That is the axis a serial iteration visits and the space
    the DSATUR colouring partitions, so a supplied partition and a
    colouring-derived one are interchangeable.

    Only the shape of ``layers``, a sequence of sequences of integers, is
    checked here, so a type error names the option a caller wrote. The shared
    layer plan checks at construction that the groups cover the axis exactly
    once.

    ``was_named`` is ``True`` when the caller passed ``layered`` or ``layers``.
    An explicit ``members`` list defines its own schedules and rejects an
    explicit ``layered`` family, whereas an inferred default must be allowed.
    """
    if layered is LAYERED_INFERRED:
        return True, None, False
    if layered is not None and not isinstance(layered, bool):
        _reject(spec, f"layered must be True, False or None (auto); got {layered!r}")
    if layers is not None:
        groups = layer_groups(spec.name, layers)
        if layered is False:
            _reject(spec, "layers= is a layer partition and only a layered decoder uses one; layered=False refuses it")
        return True, groups, True
    if layered is not None:
        return layered, None, True
    return False, None, False


def checked_backend(owner: str, native_core: ModuleType, backend: Any) -> str:
    """Validate ``backend`` through the native backend registry."""
    if not isinstance(backend, str):
        raise ValueError(f"{owner}: backend must be text; got {backend!r}")
    try:
        return str(native_core._resolve_backend_request("auto" if backend == "cpu" else backend))
    except RuntimeError as error:  # the registry's own diagnostic, which lists the CPU's words
        words = str(error).replace("'avx512'; got", "'avx512', 'cuda'; got", 1)
        raise ValueError(f"{owner}: {words}") from None


def _resolved_schedule(spec: CentralDecoderSpec, schedule: Any) -> Any:
    if schedule is None:
        return None
    schedules = spec.native_core.BpSchedule
    if isinstance(schedule, str):
        try:
            return enum_member(schedules, schedule, "schedule")
        except ValueError as error:
            _reject(spec, str(error))
    if isinstance(schedule, schedules):
        return schedule
    _reject(spec, f"schedule must be a BpSchedule; got {schedule!r}")


def lexical_key(text: str) -> str:
    """Return the normalised comparison key for an enum name.

    Case and underscores are ignored, so ``'RoundBoundary'``,
    ``'round_boundary'`` and ``'ROUNDBOUNDARY'`` match. No two values of one
    enumeration share a key (``tests/interface/test_keyword_refusals.py``).
    """
    return text.replace("_", "").lower()


#: ldpc2's schedule words and the schedule that runs each.
_LDPC2_SCHEDULES = {"parallel": "SingleScanFlooding", "serial": "SerialVerticalBitwise"}


def enum_member(enum_type: Any, value: Any, keyword: str) -> Any:
    """Resolve *value* to a member of *enum_type* by its lexical key.

    An enum member passes through unchanged. A string is matched via
    :func:`lexical_key`, or raises ``ValueError`` listing the valid names. Any
    other type is returned for the native validator to check.
    """
    if not isinstance(value, str):
        return value
    for name, member in enum_type.__members__.items():
        if lexical_key(name) == lexical_key(value):
            return member
    old = _LDPC2_SCHEDULES.get(value) if enum_type.__name__ == "BpSchedule" else None
    raise ValueError(f"{keyword} must name a {enum_type.__name__} "
                     f"{list(enum_type.__members__)}; got {value!r}" + (f", which is {old!r} now" if old else ""))


#: The two axis words, canonical on every surface, and the SerialEnsembleAxis
#: member each names: 'horizontal' updates check rows, 'vertical' bit columns.
AXIS_WORDS = {"horizontal": "HorizontalChecks", "vertical": "VerticalBits"}


def axis_word(value: Any, keyword: str = "axis") -> Any:
    """Normalise *value* to ``'horizontal'`` or ``'vertical'``.

    Strings match via :func:`lexical_key`. A ``SerialEnsembleAxis`` member name
    given as a string raises ``ValueError`` naming the axis string. Any other
    value is returned unchanged for the caller to check.
    """
    if not isinstance(value, str):
        return value
    for word, member in AXIS_WORDS.items():
        if lexical_key(value) == word:
            return word
        if lexical_key(value) == lexical_key(member):
            raise ValueError(f"{keyword}: {value!r} is a SerialEnsembleAxis member name; "
                             f"the axis string is {word!r}")
    return value


#: Each native lane's constructor keywords and their annotations, read once.
_LANE_KEYWORDS: dict[Any, Mapping[str, str]] = {}


def _horizontal(axis: str) -> bool:
    axis = axis_word(axis)
    if axis not in ("horizontal", "vertical"):
        raise ValueError("axis must be 'horizontal' or 'vertical'")
    return axis == "horizontal"


def _colouring_spec(strategy: str) -> SerialEnsembleColouring:
    if not isinstance(strategy, str):
        raise TypeError("colouring strategy must be a name")
    return enum_member(SerialEnsembleColouring, strategy, "colouring strategy")


def _lane_keywords(native: Any) -> Mapping[str, str] | None:
    """Return a native class's keywords from its ``__nb_signature__``.

    Return ``None`` when there is no signature (a non-nanobind callable), so
    it is not checked here.
    """
    if native not in _LANE_KEYWORDS:
        signatures = getattr(getattr(native, "__init__", None), "__nb_signature__", None)
        if signatures is None:
            return None
        _LANE_KEYWORDS[native] = {
            name: annotation for signature in signatures
            for name, annotation in re.findall(r"[(,]\s*(\w+)\s*:\s*([\w.]+)", signature[0])}
    return _LANE_KEYWORDS[native]


def _lane_name_for(spec: CentralDecoderSpec, precision: str) -> str:
    """Return ``'f32'`` for integer member stores on an ensemble, or ``precision`` otherwise."""
    return "f32" if spec.is_ensemble and precision in ("i16", "i8") else precision


def history_plane(precision: Any, check_update: Any) -> bool:
    """Return whether BP+OSD-0 and BP+LSD-0 default to ``llr_history='round_minimum'``.

    Decoders that track the round-minimum plane pass it to the repair by
    default, while all others pass the final posteriors. Floating-point
    decoders track it under ``MinSum`` and ``ProductSum`` on CPU and CUDA (the
    ratio-domain update does not), and integer decoders (``'i16'``, ``'i8'``)
    track the minimum code under ``MinSum`` on CPU and CUDA. Central classes,
    plans, windows and Sinter adapters all resolve an omitted ``llr_history``
    here.
    """
    update = lexical_key(str(_normalise_enum_name(check_update if check_update is not None else "MinSum")))
    precision = str(precision).lower()
    if precision in ("i8", "i16"):
        return update == lexical_key("MinSum")
    return precision in ("f32", "f64") and update != lexical_key("ProductSumProbabilityRatios")


def ensemble_history_plane(ensemble_size: int, failure_aggregate: Any) -> bool:
    """Return whether ensemble BP+OSD-0 and BP+LSD-0 default to ``'round_minimum'``.

    Restates ``serial_ensemble_round_minimum_inapplicable`` for plans that
    resolve ``llr_history`` before construction. CPU stores keep the planes
    whenever members 0 and 1 feed the first-two row (every setting except
    ``'combined'`` above two members). CUDA stores follow the same rule
    (``SerialScheduleEnsembleGpu::prepare_history``), using integer codes in
    integer stores. ``tests/bp/test_llr_history.py`` pins this to the native
    readback.
    """
    if int(ensemble_size) <= 2:
        return True
    aggregate = lexical_key(str(getattr(failure_aggregate, "name", failure_aggregate or "both")))
    return aggregate != "combined"
