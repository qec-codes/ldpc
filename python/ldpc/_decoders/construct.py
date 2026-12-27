"""Build one native decoder from the keywords of its class.

``_construct`` rejects unsupported keywords, resolves each option (``resolve``) and calls the native class.
``_construct_cuda`` does the same for a CUDA class.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from types import ModuleType
from typing import Any, Mapping

from . import ensemble_checks as _ensemble_checks
from .capabilities import available_decoder_capabilities
from .integer_formats import checked_count, whole_number
from .keywords import (_DUPLICATE_SPELLINGS, _ENSEMBLE_SCHEDULE_AXES, _HOOKS, _LAYERED_NATIVE_FAMILY, ORDER_KEYWORDS,
                       _PRIVATE_KEYWORDS, private_spellings, refuse_refinement_value)
from .records import _EXPLAIN_NOTE, _EXPLAIN_ROUTE, _RECORDING, _noted_class
from .repair import _ensemble_member_count
from .resolve import (AXIS_WORDS, CentralDecoderSpec, axis_word, checked_backend, checked_precision, ensemble_history_plane,
                      enum_member, history_plane, _lane_keywords, _lane_name_for, lexical_key, _normalise_enum_name,
                      omitted_cuda_layered, per_bit_prior, _reject, _resolved_layered, _resolved_precision,
                      _resolved_schedule)


def _duplicate_spelling_refusal(duplicate: str) -> str:
    """Format the error message for a ``_DUPLICATE_SPELLINGS`` keyword."""
    if duplicate in ("check_order", "bit_order") and _RECORDING.get():
        axis = "horizontal" if duplicate == "check_order" else "vertical"
        return f"{duplicate} is not a Vibe keyword. A single BP class takes layers=[[i] for i in order] on the {axis} axis"
    return (f"{duplicate} is a second spelling of an option this surface "
            f"already has; {_DUPLICATE_SPELLINGS[duplicate]} is the one that reaches it")


def _backend_lanes(spec: CentralDecoderSpec, cuda: bool) -> dict[str, Any]:
    """Map each precision of *spec* on one backend to its native class."""
    if not cuda:
        return {name: spec.lanes[_lane_name_for(spec, name)] for name in spec.precisions}
    return {name: getattr(spec.native_core, row.cuda_bound_name)
            for row in available_decoder_capabilities(spec.native_core)
            if row.central_name == spec.name and row.cuda_bound_name
            for name in row.cuda_precisions}


@cache
def _enumerated(core: ModuleType, kind: str) -> dict[str, Any]:
    """Map each enumerated keyword of *kind* across CPU and CUDA bindings to its enum type."""
    enums = {"axes": core.SerialEnsembleAxis}
    for row in available_decoder_capabilities(core):
        for bound in (row.bound_name, row.cuda_bound_name) if row.kind == kind else ():
            for keyword, annotation in ((bound and _lane_keywords(getattr(core, bound))) or {}).items():
                enum_type = getattr(core, annotation.rsplit(".", 1)[-1], None)
                if isinstance(getattr(enum_type, "__members__", None), Mapping):
                    enums[keyword] = enum_type
    return enums


def _resolved_enum_options(spec: CentralDecoderSpec, options: dict[str, Any]) -> None:
    """Resolve every enumerated option, and each ``axes`` entry, by name."""
    enums = _enumerated(spec.native_core, spec.kind)
    try:
        for keyword in [keyword for keyword in options if keyword in enums]:
            value = options[keyword]
            if keyword != "axes":
                options[keyword] = enum_member(enums[keyword], value, keyword)
            elif isinstance(value, (list, tuple)):
                options[keyword] = [_axis_member(enums[keyword], axis) for axis in value]
    except ValueError as error:
        raise ValueError(f"{spec.name}: {error}") from None


def _axis_member(axis_type: Any, value: Any) -> Any:
    """Resolve an ``axes`` entry to a ``SerialEnsembleAxis`` member."""
    word = axis_word(value, "axes")
    if not isinstance(word, str):
        return word
    if word not in AXIS_WORDS:
        raise ValueError(f"axes must be 'horizontal' or 'vertical'; "
                         f"got {value!r}")
    return axis_type.__members__[AXIS_WORDS[word]]


#: Keywords a CUDA repair or ensemble owner parses but admits at one value
#: only (the value every CPU owner runs): no backend offers a choice there.
_CUDA_SINGLE_VALUE = {"check_update": "MinSum", "check_syndrome": "True",
                      "small_cluster_enum_max_bits": "0"}


def _off_lane_refusal(spec: CentralDecoderSpec, key: str, native_key: str,
                      precision: str, cuda: bool) -> str | None:
    """Format an error if another binding takes *native_key*, else ``None``."""
    lanes = _backend_lanes(spec, cuda)
    takers = [name for name, lane in lanes.items() if native_key in (_lane_keywords(lane) or {})]
    if takers:
        return (f"{spec.name}(precision={precision!r}): '{key}' is an option of precision "
                f"{', '.join(repr(name) for name in takers)}")
    other = _backend_lanes(spec, not cuda)
    if not cuda and spec.kind != "bp" and native_key in _CUDA_SINGLE_VALUE:
        return (f"{spec.name}: {key} is not an option of this decoder on either backend "
                f"(backend='cuda' admits only {_CUDA_SINGLE_VALUE[native_key]})")
    if any(native_key in (_lane_keywords(lane) or {}) for lane in other.values()):
        return (f"{spec.name}: {key} is a CPU option; backend='cuda' does not take it" if cuda
                else f"{spec.name}: {key} is a CUDA option (backend='cuda')")
    return None


def _refuse_unaccepted(spec: CentralDecoderSpec, native: Any, options: Mapping[str, Any],
                       precision: str, cuda: bool) -> None:
    """Raise ``TypeError`` for any keyword in *options* that *native* does not accept.

    This runs just before the native constructor, after the central layer has
    consumed its own options. It reports keywords that belong to another
    precision or backend, or unknown keywords that nanobind would otherwise
    reject with a signature dump. Because CUDA bindings parse and reject unknown
    keywords natively, on CUDA this checks only keywords from other precisions
    or the CPU backend.
    """
    accepted = _lane_keywords(native)
    if accepted is None:
        return
    for key in options:
        if key in accepted:
            continue
        sentence = _off_lane_refusal(spec, key, key, precision, cuda)
        if sentence is not None or not cuda:
            raise TypeError(sentence or f"{spec.name}() got an unexpected keyword '{key}'")


def _executor(core: ModuleType, members: int) -> Any:
    """Return the execution policy for ``members``.

    With the complete-round cutoff, no policy changes a decoded bit. With ``'arrival'``, it decides which proofs
    arrive first. The asynchronous cohort runs one shot's members together and a batch in streams, falling back to
    parallel shots when a second stream does not pay. ``counters['selected_execution_policy']`` reports which policy
    ran. With one member or without OpenMP, there is no member team.
    """
    policies = core.SerialEnsembleExecutionPolicy
    return policies.AsyncMemberCohort if members > 1 and core._HAS_OPENMP else policies.ShotParallel


def _has_one_check(pcm: Any) -> bool:
    """Return whether *pcm* has one row. Non-matrix inputs are left to the native constructor."""
    import numpy as np

    try:
        return int(pcm.check_count if hasattr(pcm, "check_count") else (np.shape(pcm) or (0,))[0]) == 1
    except ValueError:
        return False


#: The CUDA execution shape: each call resolves its own launch from its shot count.
#: A batch larger than one chunk streams, uploading and downloading one chunk
#: while the device computes the other; a batch of one chunk or less reserves no
#: second slot. Graphs are captured for one-shot calls only (the pipeline runs a
#: larger call eagerly), so pre-warming a batch buys a first-touch allocation and
#: no replay. ``chunk_shots`` stays omitted, which composes the chunk from free
#: device memory (the keyword's docstring).
_CUDA_EXECUTION_SHAPE = dict(cooperative_threads=128, use_cuda_graph=True, stream_chunks=True)


#: CUDA ensemble policies, each with the value the CPU ensemble runs. A CPU
#: lane that takes the keyword applies every value itself; on a lane that does
#: not, the CPU accepts the value it runs and refuses the others by name.
_CUDA_ENSEMBLE_POLICIES = {"member_cutoff": "complete_round"}

#: CUDA launch, staging and repair-arena controls no CPU constructor takes
#: (``collect_statistics`` too, outside the CPU ensembles).
_CUDA_EXECUTION_KEYWORDS = frozenset({
    "device_id", "chunk_shots", "cooperative_threads", "use_cuda_graph", "stream_chunks",
    "collect_posteriors", "repair_workspace_budget_bytes", "repair_device_headroom_bytes",
    "lsd_local_columns", "lsd_local_rows", "lsd_overflow_slots",
})

def _quantization_case(
    spec: CentralDecoderSpec, precision: Any, pcm: Any, *, schedule: Any,
    members: Any, max_iterations: Any, options: Mapping[str, Any], cuda: bool = False,
) -> tuple[Any, Any]:
    """Build the quantisation case and problem for an integer decoder.

    Return ``(None, None)`` for floating-point precisions or classes without a BP
    stage. The route kind is predicted from the resolved schedule, the member
    axis and the int8 freeze (``sticky_posterior``). The built decoder's native
    record reports the kind that runs. A CUDA decoder uses its CPU counterpart's
    case because integer CUDA BP is min-sum only, matching the CPU output and
    format. On a serial int8 CUDA decoder, ``min_sum_clamp`` (rejected on the
    CPU) sets the message cap. A CUDA ensemble with mixed axes has no CPU
    counterpart (rejected on the CPU) and sets ``forced='cuda_mixed_axes'``.
    """
    from . import headroom as _headroom, integer_formats as _integer_formats
    if precision not in {"i8", "i16"} or not spec.has_bp:
        return None, None
    name = "SerialHorizontalCheckwise" if schedule is None else schedule.name
    repaired = _integer_formats.repair_lane_owner(spec.name)
    if spec.is_ensemble:
        axes = options.get("axes")
        axis = _ENSEMBLE_SCHEDULE_AXES.get(name, "HorizontalChecks") if schedule is not None else (
            axes[0] if axes is not None and len(axes) else
            getattr(members[0], "axis", "HorizontalChecks") if members is not None and len(members)
            else "HorizontalChecks")
        vertical = "Vertical" in str(axis)
        if precision == "i16":
            kind = _headroom.BP_IN_PLACE
        else:
            kind = (_headroom.BP_FROZEN if options.get("sticky_posterior", True)
                    else _headroom.BP_IN_PLACE)
        band_owner = "ensemble_int16_store" if precision == "i16" else "ensemble_int8_store"
    else:
        vertical = name == "SerialVerticalBitwise"
        serial = name in _ENSEMBLE_SCHEDULE_AXES
        kind = (_headroom.BP_RECOMPUTED if not serial else
                _headroom.BP_FROZEN if precision == "i8" else _headroom.BP_IN_PLACE)
        band_owner = "repair_lane" if precision == "i8" and repaired else "direct_lane"
    update = _normalise_enum_name(options.get("check_update")) or ""
    named_axes = [] if options.get("axes") is None else list(options["axes"])
    named_axes += [getattr(member, "axis", "") for member in members or ()]
    mixed = cuda and spec.is_ensemble and len({"Vertical" in str(axis) for axis in named_axes}) > 1
    forced = "cuda_mixed_axes" if mixed else "product_sum" if "ProductSum" in update else None
    transform = dict(offset=float(options.get("min_sum_offset", 0.0)),
                     normalization=float(options.get("min_sum_normalization", 1.0)),
                     clamp=float(options.get("min_sum_clamp", 0.0)))
    case = _headroom.band_case(spec.name, band_owner, precision, kind=kind, vertical=vertical,
                               iterations=whole_number(max_iterations),
                               forced=forced, **transform)
    if repaired:
        case = replace(case, group="repair")
    if (cuda and not spec.is_ensemble and precision == "i8" and name in _ENSEMBLE_SCHEDULE_AXES
            and transform["clamp"] > 0.0):
        # The CUDA serial int8 lane clamps every check-to-bit message (its CPU twin runs no clamp, so the
        # native record carries none): the clamp is the cell's message cap.
        case = replace(case, cap=transform["clamp"])
    count = len(members) if members is not None else int(options.get("ensemble_size", 1))
    if (spec.is_ensemble and precision == "i8" and not vertical
            and count >= spec.native_core._LARGE_COHORT_MEMBERS):
        # The native default of a horizontal int8 member of a cohort of 16 or
        # more (ensemble_simd::kLargeCohortMembers) on both backends.
        case = replace(case, default=3)
    priors = next(((key, options[key]) for key in ("channel_llrs", "channel_probs")
                   if options.get(key) is not None), None)
    if priors is None:
        return case, None
    # The ensemble stores hold float32 priors; the lanes read float64.
    return case, _headroom.LaneProblem(pcm, priors, precision=precision,
                                       kind=kind, float32=spec.is_ensemble, **transform)


def _resolve_auto_request(
    spec: CentralDecoderSpec, precision: Any, fractional_bits: Any,
    case: Any, problem: Any, *, resolve: bool = True,
) -> tuple[Any, Any]:
    """Resolve ``fractional_bits='auto'`` on the decoder's problem.

    Any other request is returned unchanged. ``'auto'`` raises ``ValueError`` at a
    float precision or without priors. With ``resolve=False``, only those checks run
    and ``'auto'`` is returned as given (a CUDA ensemble with mixed axes keeps its
    per-axis defaults).
    """
    from . import headroom as _headroom, integer_formats as _integer_formats
    if not (isinstance(fractional_bits, str) and fractional_bits == "auto"):
        return fractional_bits, None
    if case is None:
        _integer_formats.checked_count(spec.name, fractional_bits, precision, "")  # refuses it at a float precision
    if problem is None:
        _reject(spec, "fractional_bits='auto' reads the owner's priors; pass channel_probs "
                "or channel_llrs")
    if not resolve:
        return fractional_bits, None
    return _headroom.resolve_count(fractional_bits, case, problem)


def message_bits_precision(precision: Any, bits: Any, reject: Any) -> Any:
    """Combine native ``message_bits`` with ``precision`` and return the effective precision.

    With ``precision='f32'``, 8 or 16 selects ``'i8'`` or ``'i16'`` (including its
    quantisation warning). Call ``reject`` if ``bits`` is not an integer or
    contradicts ``'i8'`` or ``'i16'``. ``DecodingPlan`` resolves ``message_bits``
    here. The central constructors reject it as a duplicate of ``precision=``.
    """
    if bits is None:
        return precision
    if whole_number(bits) is None:
        reject(f"message_bits must be an integer (0, 8 or 16); got {bits!r}")
    if precision == "f32" and bits in (8, 16):
        return f"i{bits}"
    if precision in ("i8", "i16") and bits != int(precision[1:]):
        reject(f"message_bits={bits!r} contradicts precision={precision!r}, which names the message format")
    return precision


def _construct_cuda(
    cls: Any, pcm: Any, *, precision: Any, layered: Any, layers: Any, logical_observables: Any,
    fractional_bits: Any, schedule: Any,
    max_iterations: Any, members: Any, correction_limit: Any,
    options: dict[str, Any],
) -> Any:
    """Build a CUDA decoder from the CUDA binding on its native registry row."""
    from . import quantization as _quantization
    spec: CentralDecoderSpec = cls._ldpc_spec
    if options.get("repair_each_member"):
        _reject(spec, "repair_each_member is a CPU option: the CUDA ensembles repair the rows of failure_aggregate")
    is_layered, groups, layered_named = _resolved_layered(spec, layered, layers)
    resolved_schedule = _resolved_schedule(spec, schedule)
    if not layered_named:
        # A plan's omitted answer reaches here as LAYERED_INFERRED; explicit members keep their orders.
        is_layered = omitted_cuda_layered(has_bp=spec.has_bp, is_ensemble=spec.is_ensemble,
                                          schedule=resolved_schedule, check_update=options.get("check_update"),
                                          explicit_order=members is not None)
    # A CUDA owner runs its CPU twin's format, so 'auto' resolves by the CPU
    # rule on the owner's own problem; a cohort that mixes axes has no CPU
    # twin and keeps its per-axis defaults (its case names why).
    requested = fractional_bits
    case, problem = _quantization_case(
        spec, precision, pcm, schedule=resolved_schedule, members=members,
        max_iterations=max_iterations, options=options, cuda=True)
    fractional_bits, auto = _resolve_auto_request(
        spec, precision, fractional_bits, case, problem,
        resolve=case is not None and case.forced is None)
    if isinstance(fractional_bits, str) and fractional_bits == "auto":
        fractional_bits = None
    lane = "f32" if precision in {"i16", "i8"} else precision
    candidates = [row for row in available_decoder_capabilities(spec.native_core)
                  if row.central_name == spec.name and row.dtype == lane
                  and row.cuda_bound_name]
    if not candidates:
        _reject(spec, "CUDA implementation is unavailable in this build/precision; "
                "build with LDPC_ENABLE_CUDA=ON")
    kwargs = dict(options)
    # EveryLayer members keep the shape's width, which is 256 for them.
    if options.get("convergence_check") == spec.native_core.SerialEnsembleConvergenceCheck.EveryLayer:
        kwargs.setdefault("cooperative_threads", 256)
    for key, value in _CUDA_EXECUTION_SHAPE.items():
        kwargs.setdefault(key, value)
    if precision in {"i8", "i16"}:
        if not spec.has_bp:
            _reject(spec, "CUDA integer precision configures BP messages; standalone repair uses f32/f64")
        # An omitted fraction resolves natively, per format and schedule (a
        # cohort's at its members' axis), and the integer width fills the
        # message width.
        kwargs["message_bits"] = 8 if precision == "i8" else 16
    if fractional_bits is not None:
        # The native registry owns these ranges. Reject before the constructor
        # selects a CUDA device, including through plans and Sinter workers;
        # an omitted fraction is resolved natively inside them.
        kwargs["fractional_bits"] = checked_count(
            spec.name, fractional_bits, precision, "cuda",
            candidates[0].cuda_precision_rules.get(precision, {}).get("fractional_bits"))
    if spec.has_bp:
        if (is_layered and not spec.is_ensemble and resolved_schedule is not None
                and resolved_schedule.name not in _ENSEMBLE_SCHEDULE_AXES):
            _reject(spec, "layered=True requires a serial schedule")
        kwargs["max_iterations"] = max_iterations
        if resolved_schedule is not None:
            kwargs["schedule"] = resolved_schedule
        if members is None or layered_named:
            # An ensemble hands an unnamed layered default to the native binder
            # (None), which alone resolves an inferred layered family: to the
            # random one where the code has too few layer orders for the members.
            kwargs["layered"] = (None if spec.is_ensemble and is_layered and not layered_named
                                 else is_layered)
        if groups is not None:
            kwargs["layers"] = groups
    elif groups is not None:
        _reject(spec, "layers= requires a BP iteration")
    if spec.is_ensemble:
        if resolved_schedule is not None and resolved_schedule.name not in _ENSEMBLE_SCHEDULE_AXES:
            _reject(spec, "ensemble members require a serial schedule")
        if members is not None:
            if schedule is not None or groups is not None or layered_named:
                _reject(spec, spec.native_core._EXPLICIT_MEMBERS_REFUSAL)
            kwargs["members"] = members
        elif schedule is not None and "axes" in kwargs:
            _reject(spec, "schedule= and axes= name the same thing")
        if correction_limit is not None:
            kwargs["correction_limit"] = correction_limit
    kwargs["logical_observables"] = logical_observables
    bound = candidates[0].cuda_bound_name
    assert bound is not None  # the candidates are the rows that bind one
    native = getattr(spec.native_core, bound)
    cls.register(native)
    _refuse_unaccepted(spec, native, options, precision, cuda=True)
    note, source = _EXPLAIN_NOTE.get(), _EXPLAIN_ROUTE.get()
    if isinstance(native, type):
        native = _noted_class(native, note, source)
    decoder = native(pcm=pcm, **kwargs)
    if case is not None:
        _quantization.emit_for_owner(decoder, case, problem=problem, requested=requested,
                                     auto=auto, label=spec.name, count=decoder.fractional_bits)
    # An ensemble's members against the device tasks that can run them at once.
    from .._runtime import path_capacity as _path_capacity
    _path_capacity.emit(_path_capacity.record_of(decoder), owner=spec.name, noun="members")
    return decoder


def _construct(
    cls: Any,
    pcm: Any,
    *,
    precision: Any,
    layered: Any,
    layers: Any,
    backend: Any,
    logical_observables: Any,
    fractional_bits: Any,
    schedule: Any = None,
    max_iterations: Any = None,
    members: Any = None,
    correction_limit: Any = None,
    channel_probs: Any = None,
    channel_llrs: Any = None,
    options: dict[str, Any],
) -> Any:
    """Resolve one construction request and return the native decoder."""
    from . import quantization as _quantization
    spec: CentralDecoderSpec = cls._ldpc_spec
    precision = checked_precision(spec.name, precision)
    # The priors reach the lane as the caller named them, and only then.
    options.update((key, value) for key, value in (
        ("channel_probs", channel_probs), ("channel_llrs", channel_llrs)) if value is not None)
    given = list(options)
    for duplicate in _DUPLICATE_SPELLINGS:
        if duplicate in options:
            _reject(spec, _duplicate_spelling_refusal(duplicate))
    refuse_refinement_value(spec.name, options, spec.kind)
    private_spellings(spec.name, options, _PRIVATE_KEYWORDS if spec.is_ensemble else _PRIVATE_KEYWORDS | _HOOKS)
    # The table is the public surface: after the named refusals, a key the
    # caller gave that a lane of this class takes but no row of its table
    # names is refused here, so it never reaches the lane. Every other key
    # the table does not name meets its refusal below: by name where one
    # exists, else as an unexpected keyword.
    for key in given:
        if key in options and key in cls._ldpc_lane_keywords and key not in cls._ldpc_keywords:
            raise TypeError(f"{spec.name}() got an unexpected keyword '{key}'")
    _resolved_enum_options(spec, options)
    if options.get("channel_probs") is not None:
        options["channel_probs"] = per_bit_prior(spec.name, "channel_probs", options["channel_probs"], pcm)
    if spec.is_ensemble and options.get("axes") is not None:
        import numpy as np

        axes = options["axes"]
        try:
            valid_axes = isinstance(axes, (list, tuple, np.ndarray)) and all(
                isinstance(axis, spec.native_core.SerialEnsembleAxis) for axis in axes
            )
        except TypeError:
            valid_axes = False
        if not valid_axes:
            _reject(spec, "axes must be a sequence of axis strings ('horizontal', 'vertical')")
    if spec.is_ensemble and members is None and "ensemble_size" not in options:
        # An ensemble defaults to two members. The native
        # default is 1, the raw class's one-member bypass, where the `Auto`
        # SIMD default declines before pricing anything. An explicit
        # `ensemble_size=1` gives a single path, and an explicit `members=`
        # cohort carries its own count. The native generators validate an `axes=` list's length
        # against `member_count` and derive nothing from it.
        # A single check has one horizontal order, so one member.
        options["ensemble_size"] = (1 if options.get("axes") is None and _has_one_check(pcm) else
                                    _ensemble_member_count(options))

    if ("llr_history" not in options and spec.pipeline in ("bp_lsd", "bp_osd") and not spec.is_ensemble
            and history_plane(precision, options.get("check_update"))):
        options["llr_history"] = spec.native_core.LlrHistoryMode.RoundMinimum
    count = 0
    if spec.is_ensemble and spec.pipeline in ("bp_lsd", "bp_osd") and backend == "cuda":
        count = len(members) if members is not None else _ensemble_member_count(options)
    if ("llr_history" not in options and count
            and ensemble_history_plane(count, options.get("failure_aggregate"))):
        # The CUDA ensembles keep the first-two planes where the CPU's would
        # (ensemble_history_plane); the native owner resolves no omitted value.
        options["llr_history"] = "round_minimum"
    if "llr_history" in options and spec.pipeline in ("bp_lsd", "bp_osd") and backend == "cuda":
        # The CUDA owner takes the word.
        value = options["llr_history"]
        key = lexical_key(str(getattr(value, "name", value)))
        if key not in ("final", "roundminimum"):
            _reject(spec, "llr_history must be 'final' or 'round_minimum'")
        options["llr_history"] = "final" if key == "final" else "round_minimum"
    if backend == "cuda":
        return _construct_cuda(
            cls, pcm, precision=precision, layered=layered, layers=layers, logical_observables=logical_observables,
            fractional_bits=fractional_bits,
            schedule=schedule, max_iterations=max_iterations, members=members,
            correction_limit=correction_limit, options=options,
        )

    for key, cpu_value in _CUDA_ENSEMBLE_POLICIES.items():
        if key in options:
            if not spec.is_ensemble:
                _reject(spec, f"{key} configures an ensemble")
            lane = (spec.lanes.get(_lane_name_for(spec, precision))
                    if precision in spec.precisions else None)
            lane_keywords = _lane_keywords(lane)
            if lane_keywords is None or key in lane_keywords:
                continue  # the CPU lane takes the policy itself (an unsigned lane validates natively)
            if options[key] != cpu_value:
                _reject(spec, f"{key}={options[key]!r} is not available on the CPU backend "
                        f"(backend='cuda' runs it); the CPU runs {key}={cpu_value!r}")
            options.pop(key)
    cuda_only = [key for key in options if key in _CUDA_EXECUTION_KEYWORDS
                 or (key == "collect_statistics" and not spec.is_ensemble)]
    if cuda_only:
        _reject(spec, f"{cuda_only[0]} is a CUDA execution control (backend='cuda')")
    # The quantisation case of an integer construction: 'auto' resolves on the
    # owner's own problem before the native owner exists (the native owner
    # never sees the string), and the constructed owner is classified and
    # warned about once it does.
    requested = fractional_bits
    resolved_schedule = _resolved_schedule(spec, schedule)
    case, problem = _quantization_case(
        spec, precision, pcm, schedule=resolved_schedule, members=members,
        max_iterations=max_iterations, options=options)
    fractional_bits, auto = _resolve_auto_request(
        spec, precision, fractional_bits, case, problem)

    if not spec.is_ensemble and spec.has_bp and precision in {"i8", "i16"}:
        if "min_sum_clamp" in options:
            _reject(spec, "direct integer BP runs no min_sum_clamp on the CPU (backend='cuda' "
                    "applies one on its serial schedules)")
        if "check_update" in options:
            update = _normalise_enum_name(options["check_update"])
            if update != "MinSum":
                _reject(spec, "direct integer BP supports check_update=MinSum only")
            options = dict(options)
            options.pop("check_update")

    native, kwargs = _resolved_precision(spec, precision, fractional_bits)
    is_layered, groups, layered_named = _resolved_layered(spec, layered, layers)
    # Validated by the registry, then applied by it: Python hands the
    # validated word back to the decoder, which caps its own routes with it.
    # No route logic here.
    resolved_backend = checked_backend(spec.name, spec.native_core, backend)

    if not spec.has_bp and groups is not None:
        # A `layers` list is a partition of an update order, and these two
        # classes have no BP stage and therefore no iteration, so a
        # named partition is refused; `solver_door` refuses `layered`.
        _reject(
            spec,
            "layers= partitions a serial BP iteration's order and this class has "
            "no BP stage: leave it out",
        )

    if spec.has_bp and not spec.is_ensemble and is_layered:
        # A layered iteration needs a serial schedule: the option asks for a layer
        # partition of an iteration order and a flooding iteration has no order to
        # partition. `schedule=None` leaves the native default
        # (kDefaultBpSchedule, the horizontal serial iteration), which already is
        # one. A caller who wants the vertical layered iteration names
        # `schedule=SerialVerticalBitwise` beside `layered=True`, and one who
        # names flooding is refused here, where the message can
        # name the two options that disagree.
        if (resolved_schedule is not None
                and resolved_schedule.name not in _ENSEMBLE_SCHEDULE_AXES):
            _reject(
                spec,
                f"layered=True partitions a serial iteration's order and "
                f"schedule={resolved_schedule.name} has none; the layered "
                f"schedules are {list(_ENSEMBLE_SCHEDULE_AXES)}",
            )

    if spec.is_ensemble:
        if resolved_schedule is not None:
            axis_name = _ENSEMBLE_SCHEDULE_AXES.get(resolved_schedule.name)
            if axis_name is None:
                _reject(
                    spec,
                    f"schedule={resolved_schedule.name} is not an ensemble "
                    "member schedule; the members run "
                    f"{list(_ENSEMBLE_SCHEDULE_AXES)}",
                )
            if "axes" in options:
                _reject(spec, "schedule= and axes= name the same thing")
            if members is not None:
                _reject(spec, spec.native_core._EXPLICIT_MEMBERS_REFUSAL)
            kwargs["axes"] = [
                getattr(spec.native_core.SerialEnsembleAxis, axis_name)
            ]
        if members is None or layered_named:
            # An explicit member list is the cohort and the library refuses a family beside it: only a family the
            # caller named travels, so that refusal stands.
            kwargs["member_family"] = getattr(spec.native_core.SerialEnsembleMemberFamily,
                                              _LAYERED_NATIVE_FAMILY[is_layered])
        if (is_layered and members is None and options.get("axes") is not None and len(options["axes"]) > 1
                and len(set(options["axes"])) == 1 and options.get("ensemble_size") in (None, len(options["axes"]))):
            # A uniform list names one axis per member: the layered generator takes that axis once, and the
            # member count is the list's length; a named count that differs keeps the native refusal.
            options = {**options, "axes": list(options["axes"])[:1]}
        if groups is not None:
            kwargs["layers"] = groups
        if members is not None:
            kwargs["members"] = members
        if correction_limit is not None:
            kwargs["correction_limit"] = correction_limit
        # The int16 message store is a forced cross-shot route by definition,
        # so that store chooses the mode. The int8
        # store's cross-shot route is `Auto`-adoptable and `Force`-able, so
        # the library default (`Auto`) stands.
        precision_name = _normalise_enum_name(kwargs.get("message_precision")) or "Float"
        required_mode = spec.ensemble_precision_rules[precision_name]["required_simd_mode"]
        if required_mode:
            kwargs["simd_mode"] = getattr(spec.native_core.SerialEnsembleSimdMode, required_mode)
        if backend != "auto":
            # The native validator sees the cap, so a named cap admits and
            # refuses what LDPC_SIMD_BACKEND does at construction.
            kwargs["backend"] = resolved_backend
    elif resolved_schedule is not None:
        kwargs["schedule"] = resolved_schedule

    if spec.has_bp and not spec.is_ensemble:
        # The single path's layering is its update order. The native decoder
        # installs it from the shared layer plan and validates a supplied
        # partition there, so exactly one implementation answers "is this a
        # cover of the axis" whichever surface asked.
        if precision in {"i8", "i16"}:
            # A direct integer lane has one update order per schedule. Its
            # native class takes no `layered=`/`layers=`: on the horizontal
            # check order and on the vertical bit order it updates the whole
            # graph, and its edge-lane objects install no layer partition.
            if (layered_named and is_layered) or groups is not None:
                _reject(
                    spec,
                    "with integer messages the CPU installs no layer partition over its "
                    "serial schedule. Omit layered=True and layers=.",
                )
        else:
            if is_layered:
                kwargs["layered"] = True
            if groups is not None:
                kwargs["layers"] = groups

    if spec.has_bp:
        kwargs["max_iterations"] = max_iterations
    kwargs["logical_observables"] = logical_observables
    if not options.keys().isdisjoint(ORDER_KEYWORDS.get(spec.name, ())):  # a positive order: the doors drop 0
        from .._runtime.side_modules import order_module

        native = getattr(order_module(), f"_{spec.name[:5]}HigherOrder{precision.upper()}")
        cls.register(native)
    _refuse_unaccepted(spec, native, options, precision, cuda=False)
    note, source = _EXPLAIN_NOTE.get(), _EXPLAIN_ROUTE.get()
    if isinstance(native, type) and (not spec.is_ensemble or note is not None or source is not None or _RECORDING.get()
                                     or hasattr(native, "_failure_aggregation_policy")):
        native = _noted_class(native, note, source)
    # A named value wins, so every option below the central surface stays reachable.
    kwargs.update(options)
    if spec.is_ensemble and "execution_policy" not in options:
        kwargs["execution_policy"] = _executor(spec.native_core, _ensemble_member_count(kwargs))
    decoder = _built(native, pcm, kwargs, spec.name)
    _apply_backend_cap(spec, decoder, backend, resolved_backend)
    if case is not None:
        _quantization.emit_for_owner(decoder, case, problem=problem, requested=requested,
                                     auto=auto, label=spec.name)
    # An ensemble's members against the cores that can run them at once: warned here, once a configuration, where
    # the configured executor is the batch-one member team (any other runs a shot's members in turn or as streams).
    from .._runtime import path_capacity as _path_capacity
    if getattr(getattr(decoder, "_execution_policy", None), "name", None) == "PathParallelLatency":
        _path_capacity.emit(_path_capacity.record_of(decoder), owner=spec.name, noun="members")
    return decoder


#: The native generator's refusal of a random cohort larger than an axis's distinct serial schedules.
_SCHEDULES_EXHAUSTED = "unable to generate the requested number of distinct serial schedules"


def _built(native: Any, pcm: Any, kwargs: dict[str, Any], owner: str) -> Any:
    """Instantiate *native*, converting schedule-exhaustion errors into ``owner``'s ``ValueError`` with both counts
    (``ensemble_checks.distinct_schedules``)."""
    try:
        return native(pcm=pcm, **kwargs)
    except RuntimeError as exc:
        text = str(exc)
        if text == _SCHEDULES_EXHAUSTED and kwargs.get("members") is None:
            import numpy as np

            shape = (pcm.check_count, pcm.bit_count) if hasattr(pcm, "bit_count") else np.shape(pcm)
            if len(shape) == 2:
                _ensemble_checks.distinct_schedules(owner, int(kwargs.get("ensemble_size", 1)), kwargs.get("axes"),
                                                    int(shape[0]), int(shape[1]))
        raise


def _apply_backend_cap(
    spec: CentralDecoderSpec, decoder: Any, requested: Any, resolved: str
) -> None:
    """Apply the requested SIMD backend cap to *decoder* before returning it.

    This runs during construction before any decode call. The native setter
    recomputes the decoder's kernel plan so every later call obeys the cap.

    ``'auto'`` applies no cap. Standalone GF(2) solvers are exact, choose no
    SIMD instruction set, and have no setter. Their backend string was already
    validated against this CPU.

    Every class with a BP stage has vector kernels. If a BP native class lacks
    the setter, raise ``RuntimeError`` so it cannot run vector kernels that the
    caller excluded.

    A named backend restricts instruction sets in the same way as
    ``LDPC_SIMD_BACKEND``. If the cap leaves no valid kernel (such as
    ``_simd_mode=Force`` with ``'scalar'``), the setter raises the same error as
    the process cap, and it propagates unchanged.
    """
    if requested == "auto":
        return
    setter = getattr(decoder, "_set_backend_request", None)
    if setter is None:
        if spec.has_bp:
            raise RuntimeError(
                f"{spec.name}: native class {type(decoder).__name__} has a "
                "vector route but no backend cap setter; backend="
                f"{requested!r} cannot be honoured"
            )
        return
    setter(resolved)


def resolved_native_class(decoder_class: type, precision: str = "f32") -> type:
    """Return the native class used to construct *decoder_class* at *precision*.

    The central classes define the public options. The native class provides the
    methods, properties and nanobind constructor signature inspected by the
    documentation and option-matrix checks.
    """
    native, _ = _resolved_precision(getattr(decoder_class, "_ldpc_spec"), precision, None)
    return native
