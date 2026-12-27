"""Report the fractional-bit width of integer messages and warn when it is risky.

- :func:`readback` reads a built decoder's format from its native ``quantization`` record.
- :func:`emit` and :func:`collecting` emit :class:`QuantizationWarning` once per outcome per process. A plan collects
  the outcomes of all its decoders.

- C++ computes the quantisation data and never prints. Python chooses the bit count (``headroom``) and emits warnings.
- An integer decoder is never reported as float. One without a native record gets a ``python_fallback`` record from
  ``_core._quantization_report`` for its bit count.
"""

from __future__ import annotations

import contextlib
import math
import os
import sys
import threading
import warnings
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping, Sequence, cast

from .headroom import (LEVELS, UNMODELLED, AutoResolution, Case, Classification, LaneProblem, auto_resolution,
                       classify)
from .integer_formats import INTEGER_PRECISIONS, _TOTAL_BITS, cuda_formats, whole_number

if TYPE_CHECKING:
    from types import FrameType

# ---------------------------------------------------------------------------
# readback
# ---------------------------------------------------------------------------

#: Owner attributes that hold the count a native owner runs, in the order the
#: fallback reads them (the Int8 store's resolved count, the stores, the lanes).
_COUNT_ATTRIBUTES = ("_int8_frac_bits", "fractional_bits")


def _owners(obj: Any) -> list[Any]:
    """Return the native decoders of a compiled object, in call order."""
    from .plan_decoder import ComposedDecoder
    if isinstance(obj, ComposedDecoder):
        return _owners(obj._decoder)
    inner = getattr(obj, "_decoder", None)
    if isinstance(inner, ComposedDecoder):  # a Sinter compiled decoder
        return _owners(inner)
    inners = getattr(obj, "_inners", None)
    if inners is not None:  # SlidingWindowDecoder
        return [owner for item in inners for owner in _owners(item)]
    return list(getattr(obj, "_halves", (obj,)))  # the two halves of a problem with observables on both sectors


def _fallback(owner: Any, precision: str, problem: Any = None,
              fmt: tuple[str, int, int, int, tuple[int, ...]] | None = None) -> dict[str, Any]:
    """Build a record for an integer decoder without a native ``quantization`` record.

    Use the decoder's ``pcm`` and priors if present, otherwise ``problem``
    (:class:`LaneProblem`). A CUDA decoder reports ``fmt`` (defaulting to
    :func:`cuda_formats` for ``precision``) with its own ceilings.
    """
    if fmt is None:
        fmt = next((item for item in cuda_formats(owner) or () if item[0] == precision), None)
    count = None if fmt is None else fmt[1]
    for name in () if fmt is not None else _COUNT_ATTRIBUTES:
        value = whole_number(getattr(owner, name, None))
        if value is not None and value >= 0:
            count = value
            break
    result: dict[str, Any] = {"owner": type(owner).__name__, "source": "python_fallback",
              "fractional_bits": count, "token": None, "q_format": None, "record": None}
    if count is None:
        result["reason"] = "unreadable_count"
        return result
    result["token"] = f"{precision}f{count}"
    result["q_format"] = f"Q{_TOTAL_BITS[precision] - 1 - count}.{count}"
    if fmt is not None and fmt[4]:
        result["members"] = fmt[4]
    # The owner's problem: its matrix and its priors, as LLRs or probabilities.
    pcm = getattr(owner, "pcm", None)
    priors = next(((name, getattr(owner, name)) for name in ("channel_llrs", "channel_probs")
                   if getattr(owner, name, None) is not None), None)
    if pcm is not None and priors is not None:
        problem = LaneProblem(pcm, priors, precision=precision, kind=UNMODELLED)
    if problem is None:
        result["reason"] = "unreadable_problem"
        return result
    result["record"] = dict(problem.report_at(count, None if fmt is None else (
        precision, fmt[2], fmt[3])), route_kind=UNMODELLED)
    return result


def owner_record(owner: Any, precision: str, *, requested: Any = None, problem: Any = None,
                 fmt: tuple[str, int, int, int, tuple[int, ...]] | None = None) -> dict[str, Any]:
    """Return one decoder's readback ``{owner, source, fractional_bits, token, q_format, record}``.

    ``source`` is ``'explicit'`` for a requested count, ``'auto'`` for
    ``'auto'``, and ``'default'`` otherwise. If the decoder has no native
    record (see :func:`readback`), ``source`` is ``'python_fallback'`` and
    :func:`_fallback` computes the record on ``problem`` for ``fmt``.
    """
    record = getattr(owner, "quantization", None)
    if record is None:
        return _fallback(owner, precision, problem, fmt)
    return {"owner": type(owner).__name__,
            "source": _request_source(requested),
            "fractional_bits": record["fractional_bits"], "token": record["token"],
            "q_format": record["q_format"], "record": record}


def readback(obj: Any, *, precision: str, requested: Any = None) -> dict[str, Any] | None:
    """Return the fractional-bit readback of a compiled decoder.

    Parameters
    ----------
    obj : ComposedDecoder, SlidingWindowDecoder, SectorDecoder or native decoder
        For windows, each inner decoder is read in order.
    precision : str
        Requested precision. Float returns ``None`` from the request itself,
        never from a missing attribute.
    requested : int, 'auto' or None
        The requested count (``DecodingPlan.options['fractional_bits']``).

    Returns
    -------
    dict or None
        Dictionary of ``requested``, ``owners``, ``counts`` and ``tokens``, or
        ``None``. ``owners`` holds one :func:`owner_record` per native decoder
        (or per integer format if a CUDA decoder uses several). ``counts`` and
        ``tokens`` hold sorted distinct values, skipping unreadable fallbacks.
    """
    if precision not in INTEGER_PRECISIONS:
        return None
    # A CUDA owner reads back each integer format its members run, on the problem its compile held.
    mirror = getattr(obj, "_quantization_warning", None)
    records: list[dict[str, Any]] = []
    for owner in _owners(obj):
        formats = cuda_formats(owner)
        problem = mirror.problem_for(owner) if formats and mirror is not None else None
        records.extend(owner_record(owner, precision if fmt is None else fmt[0], requested=requested,
                                    problem=problem, fmt=fmt) for fmt in formats or (None,))
    owners = tuple(records)
    return {"requested": requested, "owners": owners,
            "counts": tuple(sorted({o["fractional_bits"] for o in owners
                                    if o["fractional_bits"] is not None})),
            "tokens": tuple(sorted({o["token"] for o in owners if o["token"] is not None}))}


def describe_line(readback_record: Mapping[str, Any] | None) -> str | None:
    """Format the quantisation line of ``explain()['description']``, or return ``None`` for float.

    For example, ``quantisation: i8 Q5.2 (fractional_bits=2, default), ceiling
    +-31.75 LLR, 0 of 96 priors clipped, level info``. Prior counts are summed
    across decoders, and mixed formats list every token. When a warning mirror
    is attached, the level is the highest across all outcomes of the compile,
    including outcomes already warned about earlier in the process.
    """
    if readback_record is None:
        return None
    warning = readback_record.get("warning")
    level = "" if not warning else f", level {warning.get('level', warning['severity'])}"
    owners = readback_record["owners"]
    records = [owner["record"] for owner in owners if owner["record"] is not None]
    sources = ", ".join(sorted({owner["source"] for owner in owners}))
    formats = sorted({(owner["token"], owner["q_format"], owner["fractional_bits"])
                      for owner in owners if owner["token"] is not None})
    if not formats:
        return f"  quantisation: fractional_bits unreadable ({sources}){level}"
    if len(formats) == 1:
        token, q_format, count = formats[0]
        head = f"{token[:token.index('f')]} {q_format} (fractional_bits={count}, {sources})"
    else:
        head = f"{', '.join(token for token, _, _ in formats)} ({sources})"
    if len(owners) > 1:
        head += f" on {len(owners)} owners"
    if not records:
        return f"  quantisation: {head}{level}"
    ceilings = sorted({float(record["ceiling"]) for record in records})
    ceiling = "/".join(f"{value:g}" for value in ceilings)
    clipped = sum(int(record["priors"]["clipped"]) for record in records)
    count = sum(int(record["priors"]["count"]) for record in records)
    return (f"  quantisation: {head}, ceiling +-{ceiling} LLR, "
            f"{clipped} of {count} priors clipped{level}")


def _request_source(requested: Any) -> str:
    """Return the readback source (``'explicit'``, ``'auto'`` or ``'default'``)."""
    if requested is None:
        return "default"
    return "auto" if isinstance(requested, str) and requested == "auto" else "explicit"


# ---------------------------------------------------------------------------
# outcomes and messages
# ---------------------------------------------------------------------------

_QUALIFIED = {
    **dict.fromkeys((("lane", "i16"), ("repair", "i16"), ("store", "i16")),
                    "i16 Q10.5: BP+LSD-0 and the two-member ensemble+LSD-0 against float32 on the "
                    "same shots, bb72 p=0.002, bb144 p=0.004, superdense d5 and surface si1000 d5, none "
                    "separably different (exact McNemar)"),
    ("lane", "i8"): ("i8 Q6.1 horizontal and flooding / Q5.2 vertical: at most 1.2 times the failures of float32 on "
                     "the same shots"),
    ("repair", "i8"): ("i8 Q5.2: BP+OSD-0 and BP+LSD-0 under round_minimum against float32 on the same "
                       "shots, superdense d5 and d7, surface si1000 and bb72, not separably different "
                       "(exact McNemar; the intervals leave up to 6 % on superdense d5 and si1000, 19 % "
                       "on d7 and 26 % on bb72), and fewer failures than Q6.1 on superdense d5"),
    ("store", "i8"): ("i8 Q6.1 horizontal / Q5.2 vertical: at most 1.2 times the failures of float32 on the same "
                      "shots; Q4.3 on horizontal members of a cohort of 16 or more: docs/quantization.md, Step and range"),
    ("sector", "i8"): ("sector i8 f=1: with one path and with eight not separably worse than float32 on superdense "
                       "d5/d9 and bb72, on bb90 with eight and 1.2 times the failures with one; f=2 and one path: far "
                       "more failures on superdense d9, bb72 and bb90 (docs/quantization.md, Saturation in 8-bit "
                       "sector passing)"),
    ("sector", "i16"): "sector i16 f=6 against float32 on the same shots, bb72",
}
_WIDTH_NAMES = {"i16": "int16", "i8": "int8"}
#: The package directory with its separator, so a sibling path that merely
#: starts with the same name (another distribution's package or metadata) is
#: not skipped when the warning locates its caller.
_PACKAGE_PREFIX = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep


class _Outcome:
    """Classified outcome for one decoder, used to deduplicate warnings."""

    level: str
    token: str | None
    reasons: tuple[str, ...]
    key: tuple[Any, ...]

    def __init__(self, owner: str, record: Mapping[str, Any] | None, case: Case | None,
                 source: str, auto: AutoResolution | None, problem: Any,
                 classification: Classification | None):
        self.owner, self.record, self.case, self.source = owner, record, case, source
        self.auto, self._problem, self.classification = auto, problem, classification
        self.fingerprint: str | None = None
        # The constructed owner (:func:`emit_for_owner`): its identity, by which a
        # compiled plan finds the problem of each of its owners.
        self.owner_id: int | None = None
        self.owner_type: type | None = None
        if classification is None:
            self.level, self.token, self.reasons = "elevated", None, ("unreadable_count",)
            self.key = (None, UNMODELLED, None, self.level, self.reasons, None, (), None)
            return
        assert record is not None  # a classification classifies a record
        here = classification.cell
        self.level, self.token, self.reasons = classification.level, record["token"], classification.reasons
        ratio = (None if classification.ratio is None or math.isinf(classification.ratio)
                 else round(classification.ratio, 2))
        self.key = (record["token"], here.label, here.structure_class, self.level, self.reasons,
                    int(record["posterior_codes"]), tuple(sorted(record["transform"].items())), ratio)

    def finalise(self, *, tail: bool) -> None:
        """Fingerprint the problem and, if ``tail`` is set, resolve ``'auto'`` for the message tail.

        This runs lazily when an outcome is shown in a warning or read from a
        mirror, and each step runs at most once.
        """
        if self._problem is None:
            return
        if self.fingerprint is None:
            self.fingerprint = self._problem.fingerprint()
        # A CUDA owner with no CPU twin's format keeps its default under
        # 'auto', so its outcome carries no 'auto' tail.
        if tail and self.auto is None and self.case is not None and not str(
                self.case.forced).startswith("cuda"):
            self.auto = auto_resolution(self.case, self._problem)

    def message(self) -> str:
        record = self.record
        if record is None:
            return (f"integer quantisation: {self.owner} runs {self.case.precision if self.case else 'an integer'} "
                    "precision with an unreadable fractional-bit count; its format cannot be checked.")
        priors, structure = record["priors"], record["structure"]
        classification = self.classification
        assert classification is not None  # a readable record is classified
        here = classification.cell
        width = _WIDTH_NAMES.get(self.case.precision if self.case else record["precision"],
                                 record["precision"])
        ceiling = f"ceiling +-{float(record['ceiling']):g} LLR"
        if float(record["posterior_ceiling"]) != float(record["ceiling"]):
            ceiling += f", posterior ceiling +-{float(record['posterior_ceiling']):g} LLR"
        anchored = ""
        if record["rank"]["rank_preserving"] and int(priors["exact_zero"]):
            anchored = f" ({priors['exact_zero']} exact zeros anchored)"
        fingerprint = "unknown" if self.fingerprint is None else self.fingerprint[:12]
        details = "; ".join(classification.details)
        lead = "for information"
        if self.level == "elevated":
            lead = f"calibrate: {details}"
        elif self.level == "high":
            known = "; ".join(f"{row.risk} ({row.evidence})" for row in classification.evidence)
            lead = "high risk: " + "; ".join(filter(None, (details, known and f"known risky: {known}")))
        text = (f"integer quantisation, {lead}. The BP messages are {width} numbers in steps of "
                f"{float(record['step']):g} LLR, so some predictions can differ from precision='f32'; compare the "
                f"failures of both on the same shots. {self.owner}, {record['q_format']} "
                f"(fractional_bits={record['fractional_bits']}, {self.source}; {ceiling}; route {here.label}, "
                f"structure class {here.structure_class}: max column degree {int(structure['max_col_degree'])}), "
                f"problem {fingerprint} ({priors['count']} columns): {priors['clipped']} of "
                f"{priors['count']} priors clipped, {priors['zeroed']} zeroed{anchored}, "
                f"{priors['sign_flipped']} sign flips, {priors['merged']} of {priors['distinct']} "
                f"distinct priors merged, max quantisation error {float(priors['max_abs_error']):.3g} LLR.")
        count = int(record["fractional_bits"])
        # An 'auto' count is the headroom rule's: only a named count is held to the default.
        if self.case is not None and self.source == "explicit" and count != self.case.default:
            text += (f" fractional_bits={count} is not the qualified default {self.case.default} for "
                     f"this decoder; the comparisons behind that default "
                     f"({_QUALIFIED.get((self.case.group, self.case.precision), 'none')}) do not "
                     "cover it.")
        if self.auto is not None and self.auto.count != count:
            text += f" fractional_bits='auto' resolves {self.auto.count} here."
        return text

    def as_dict(self) -> dict[str, Any]:
        classification = self.classification
        here = None if classification is None else classification.cell
        return {
            "owner": self.owner, "source": self.source, "level": self.level, "token": self.token,
            "fractional_bits": None if self.record is None else int(self.record["fractional_bits"]),
            "default": None if self.case is None else self.case.default,
            "route": None if here is None else here.label,
            "structure_class": None if here is None else here.structure_class,
            "max_col_degree": None if here is None else here.degree,
            "headroom": None if here is None else here.headroom,
            "ratio": (None if classification is None or classification.ratio is None
                      or math.isinf(classification.ratio) else classification.ratio),
            "reasons": self.reasons,
            "evidence": () if classification is None else tuple(row.id for row in classification.evidence),
            "auto": None if self.auto is None else {
                "count": self.auto.count, "interval": self.auto.interval, "reasons": self.auto.reasons},
            "fingerprint": self.fingerprint, "registry_key": self.key,
        }


class _Line(_Outcome):
    """Store a fixed-text Sinter outcome with one key and no record."""

    def __init__(self, key: tuple, text: str, token: str | None):
        self.owner, self.record, self.case, self.source = "sinter", None, None, "adapter"
        self.auto, self._problem, self.classification = None, None, None
        self.fingerprint = None
        self.owner_id = self.owner_type = None
        self.level, self.token, self.reasons, self.key, self._text = "info", token, (), key, text

    def message(self) -> str:
        return self._text


def outcome(owner: str, record: Mapping[str, Any] | None, case: Case | None, *, source: str,
            auto: AutoResolution | None = None, problem: Any = None,
            from_auto: bool = False) -> _Outcome:
    """Classify one decoder's record into an outcome (:func:`classify`).

    If ``from_auto`` is true, ``auto`` chose the count and its reasons
    (``resolution_sacrificed``, ``no_feasible_count``) are included.
    """
    classification = None
    if record is not None and case is not None:
        classification = classify(record, precision=case.precision, group=case.group,
                                  iterations=case.iterations, offset=case.offset,
                                  normalization=case.normalization, forced=case.forced,
                                  auto=auto if from_auto else None, cap=case.cap)
    return _Outcome(owner, record, case, source, auto, problem, classification)


# ---------------------------------------------------------------------------
# the warning and the registry
# ---------------------------------------------------------------------------

class QuantizationWarning(UserWarning):
    """Warning reporting the format, data and risk of an integer decoder.

    This is emitted once per classified outcome per process when an integer
    decoder is built or compiled. ``severity`` is ``'info'``, ``'elevated'`` or
    ``'high'``. Level ``'info'`` is emitted only when the caller names the
    format. ``report`` holds the structured record (also
    ``explain()['quantization']['warning']`` on windows). Silence it with a
    warnings filter.
    """

    def __init__(self, message: str, report: Mapping[str, Any] | None = None,
                 severity: str = "info"):
        super().__init__(message)
        self.report = report
        self.severity = severity


class Once:
    """Track warning keys across threads so each warning is emitted once per process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._keys: set[tuple] = set()

    def claim(self, keys: Iterable[tuple]) -> set[tuple]:
        """Record ``keys`` and return those not seen before."""
        with self._lock:
            new = set(keys) - self._keys
            self._keys |= new
        return new

    def release(self, keys: Iterable[tuple]) -> None:
        """Unmark ``keys`` when a warning raises before delivery."""
        with self._lock:
            self._keys.difference_update(keys)

    def reset(self) -> None:
        """Clear all keys (for tests)."""
        with self._lock:
            self._keys.clear()


_GIVEN = Once()
_reset_registry = _GIVEN.reset
_STATE = threading.local()


def _state() -> threading.local:
    if not hasattr(_STATE, "collectors"):
        _STATE.collectors = []
        _STATE.suppressed = _STATE.worker = _STATE.own_format = 0
    return _STATE


@contextlib.contextmanager
def collecting() -> Iterator[list[_Outcome]]:
    """Collect this thread's decoder outcomes instead of emitting them one by one.

    ``DecodingPlan.compile`` wraps a whole compile, so a windowed plan emits
    one warning listing its distinct outcomes (:func:`emit`).
    """
    bucket: list[_Outcome] = []
    state = _state()
    state.collectors.append(bucket)
    try:
        yield bucket
    finally:
        state.collectors.pop()


@contextlib.contextmanager
def suppressed() -> Iterator[None]:
    """Suppress warnings and do not record keys (probes and calibration)."""
    state = _state()
    state.suppressed += 1
    try:
        yield
    finally:
        state.suppressed -= 1


@contextlib.contextmanager
def worker_scope() -> Iterator[None]:
    """Mark a Sinter worker so ``'info'`` is skipped and higher levels warn once."""
    state = _state()
    state.worker += 1
    try:
        yield
    finally:
        state.worker -= 1


@contextlib.contextmanager
def own_format() -> Iterator[None]:
    """Skip ``'info'`` warnings when a decoder uses its default format, keeping ``'elevated'`` and ``'high'``."""
    state = _state()
    state.own_format += 1
    try:
        yield
    finally:
        state.own_format -= 1


def _mirror(items: Sequence[_Outcome], *, emitted: bool, level: str) -> dict[str, Any]:
    """Build the structured record for a warning.

    ``severity`` is the highest level among ``items``. ``level`` is the highest
    across all outcomes of the compile, including any already warned about in
    this process. Each listed outcome is fingerprinted, and ``'elevated'`` or
    ``'high'`` outcomes include the ``'auto'`` tail.
    """
    for item in items:
        item.finalise(tail=item.level != "info")
    severity = max((item.level for item in items), key=LEVELS.index)
    evidence: dict[str, dict[str, Any]] = {}
    for item in items:
        for row in (() if item.classification is None else item.classification.evidence):
            evidence[row.id] = {"id": row.id, "risk": row.risk, "evidence": row.evidence,
                                "sources": row.sources}
    messages = [item.message() for item in items]
    message = messages[0] if len(messages) == 1 else (
        f"integer quantisation: {len(messages)} distinct outcomes in this compile:\n"
        + "\n".join(f"({index}) {text}" for index, text in enumerate(messages, 1)))
    return {"severity": severity, "level": level,
            "reasons": tuple(sorted({reason for item in items for reason in item.reasons})),
            "evidence": tuple(evidence.values()), "message": message, "emitted": emitted,
            "registry_key": tuple(item.key for item in items),
            "outcomes": tuple(item.as_dict() for item in items)}


def _highest(items: Iterable[_Outcome]) -> str:
    return max((item.level for item in items), key=LEVELS.index)


class WarningMirror:
    """Hold one compile's structured warning record, building it on first read.

    When a warning was emitted, this wraps its ``report``. When nothing was
    emitted (outcomes already seen, ``'info'`` in a worker, or inside
    :func:`suppressed`), :meth:`record` builds the mirror of the distinct
    outcomes on first read, skipping fingerprinting and ``'auto'`` resolution at
    compile time. The mirror also retains the outcomes for the compiled plan's
    lifetime so :meth:`problem_for` can retrieve each decoder's problem.
    """

    def __init__(self, outcomes: Sequence[_Outcome], shown: Sequence[_Outcome], *,
                 emitted: bool, record: dict[str, Any] | None = None):
        self._outcomes, self._shown = tuple(outcomes), tuple(shown)
        self._emitted = emitted
        self._record = record
        self._lock = threading.Lock()

    def record(self) -> dict[str, Any]:
        """Return the :func:`_mirror` record, built once."""
        with self._lock:
            if self._record is None:
                self._record = _mirror(self._shown, emitted=self._emitted, level=_highest(self._outcomes))
            return self._record

    def problem_for(self, owner: Any) -> Any:
        """Return the compile problem stored for ``owner``, or ``None``."""
        return next((item._problem for item in self._outcomes
                     if item.owner_id == id(owner) and item.owner_type is type(owner)), None)


#: ``warnings.warn(skip_file_prefixes=...)`` exists from Python 3.12; older
#: interpreters get the equivalent ``stacklevel`` from a frame walk.
_HAS_SKIP_FILE_PREFIXES = sys.version_info >= (3, 12)


def _warn(warning: Warning | str) -> None:
    """Emit a warning at the first frame outside the package (strings emit ``UserWarning``)."""
    if _HAS_SKIP_FILE_PREFIXES:
        cast(Any, warnings.warn)(warning, skip_file_prefixes=(_PACKAGE_PREFIX,))
        return
    # stacklevel 1 is this frame; each package frame above it adds one.
    frame: FrameType | None
    frame, level = sys._getframe(0), 1
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE_PREFIX):
        frame, level = frame.f_back, level + 1
    warnings.warn(warning, stacklevel=level)


def emit(items: Iterable[_Outcome], *, mirror: bool = True) -> WarningMirror | None:
    """Warn once for the outcomes not yet emitted in this process.

    Outcomes already in the registry, or at ``'info'`` inside
    :func:`worker_scope` or :func:`own_format`, are skipped. Inside
    :func:`suppressed`, nothing is emitted or recorded. Any remaining outcomes
    are combined into one :class:`QuantizationWarning` at the first caller frame
    outside the package. Their keys stay recorded if a filter ignores the
    warning (Python does not report filter actions), and are unmarked if a
    filter raises so later calls raise too.

    Only emitted outcomes are fingerprinted here, with the ``'auto'`` tail at
    ``'elevated'`` or ``'high'``. Skipped or suppressed outcomes read no native
    report and hash nothing. :class:`WarningMirror` builds their record on
    first read.

    Returns
    -------
    WarningMirror or None
        When ``mirror`` is true and outcomes exist, the compile's mirror of the
        emitted outcomes (or of all distinct outcomes when none are emitted).
        ``None`` otherwise.
    """
    outcomes = list(items)
    distinct = list({item.key: item for item in outcomes}.values())
    if not distinct:
        return None
    state = _state()
    if state.suppressed:
        return WarningMirror(outcomes, distinct, emitted=False) if mirror else None
    listed = [item for item in distinct if not ((state.worker or state.own_format) and item.level == "info")]
    new = _GIVEN.claim(item.key for item in listed)
    listed = [item for item in listed if item.key in new]
    if not listed:
        return WarningMirror(outcomes, distinct, emitted=False) if mirror else None
    record = _mirror(listed, emitted=True, level=_highest(distinct))
    try:
        _warn(QuantizationWarning(record["message"], report=record, severity=record["severity"]))
    except BaseException:
        # The mark is set first so two threads listing one outcome warn once; a
        # warning that raised was not delivered, so its outcomes are not emitted.
        _GIVEN.release(new)
        raise
    return WarningMirror(outcomes, listed, emitted=True, record=record) if mirror else None


# ---------------------------------------------------------------------------
# construction sites
# ---------------------------------------------------------------------------

def emit_for_owner(owner: Any, case: Case, *, problem: Any = None, requested: Any = None,
                   auto: AutoResolution | None = None, label: str | None = None,
                   count: int | None = None,
                   native_record: Mapping[str, Any] | None = None) -> _Outcome:
    """Classify a built integer decoder and emit or collect its outcome.

    Parameters
    ----------
    owner : object
        The built decoder, whose native ``quantization`` record is read.
    case : Case
        The decoder's context.
    problem : LaneProblem or _SectorProblem, optional
        The decoder's problem, used for the ``'auto'`` tail, the fingerprint,
        and ``python_fallback`` reports at ``count`` when no native record
        exists. Retained for the lifetime of the outcome (kept by a compiled
        plan).
    requested : int, 'auto' or None
        Requested bit count. Sets source to ``'explicit'``, ``'auto'`` or
        ``'default'``.
    auto : AutoResolution, optional
        Resolution produced for ``'auto'``.
    label : str, optional
        Decoder name for the message (defaults to the type name).
    count : int, optional
        Bit count used by a decoder without a native record.
    native_record : mapping, optional
        Record to classify instead of ``owner.quantization`` (for one path
        store of a mixed sector decoder).

    Returns
    -------
    _Outcome
        Appended to the active :func:`collecting` bucket, or emitted now.
        Classification reads only the decoder's record and seeds ``problem`` at
        its bit count. Fingerprinting and the ``'auto'`` tail wait until
        :func:`emit` shows the outcome, so unlisted outcomes read no further
        report.
    """
    native = getattr(owner, "quantization", None) if native_record is None else native_record
    record = native
    source_label = _request_source(requested)
    if record is None and problem is not None and count is not None:
        fmt = next((item for item in cuda_formats(owner) or () if item[0] == case.precision), None)
        record = dict(problem.report_at(count, None if fmt is None else (fmt[0], fmt[2], fmt[3])))
        if case.forced is not None:  # else the CPU twin's route kind (a CUDA owner of its format)
            record["route_kind"] = UNMODELLED
        source_label = "python_fallback"
    elif native is not None and problem is not None:
        problem.seed(int(native["fractional_bits"]), native)
    from_auto = auto is not None and isinstance(requested, str) and requested == "auto"
    item = outcome(label or type(owner).__name__, record, case, source=source_label,
                   auto=auto, problem=problem, from_auto=from_auto)
    item.owner_id, item.owner_type = id(owner), type(owner)
    collectors = _state().collectors
    if collectors:
        collectors[-1].append(item)
    else:
        emit((item,), mirror=False)
    return item


def sinter_parent_line(adapter: str, precision: str, fractional_bits: Any) -> None:
    """Emit the parent process's info warning for an integer Sinter adapter.

    The parent has no DEM to classify. The message names the format and states
    that each worker classifies its task's DEM and prints elevated and high
    warnings. ``fractional_bits`` is ``None`` for the decoder default,
    ``'auto'``, a count, or one count per path.
    """
    token = None
    if fractional_bits is None:
        count = "default"
    elif isinstance(fractional_bits, str):
        count = fractional_bits  # 'auto': each worker resolves on its own DEM
    elif isinstance(fractional_bits, (list, tuple)):
        count = str(list(fractional_bits))
    else:
        count = str(int(fractional_bits))
        token = f"{precision}f{count}"
    text = (f"integer quantisation: {adapter} decodes {precision} (fractional_bits={count}); each "
            "task's DEM is classified in its Sinter worker, which prints the 'calibrate' and "
            "'high risk' warnings to its stderr once per process. Warnings "
            "filters set in this process do not reach spawned workers.")
    emit((_Line(("sinter", adapter, precision, count), text, token),), mirror=False)


QuantizationWarning.__module__ = "ldpc"
