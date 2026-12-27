"""Build a matrix ensemble, sector-passing decoder or composed decoder with ``ldpc.Vibe``.

``Vibe`` selects the route once and returns its decoder. ``composed`` builds windows via the private plan layer.
``ensemble_checks`` validates shared keywords and each route checks its own options. The BP classes use
``single_route`` for one-path sector passing.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import functools
import inspect
import textwrap
from abc import ABCMeta
from collections.abc import Iterable, Mapping, Sequence, Set
from typing import Any

import numpy as np

from .. import _core
from .._runtime import path_capacity as _path_capacity
from . import (classes as _classes, composed as _composed, construct as _construct, ensemble_checks as _ensemble_checks,
               keywords as _keywords, records as _records, resolve as _resolve)
from .problems import (_METHODS, _method, problem_kind, refuse_other_problem, refuse_partition, refuse_signed_parent_matrix,
                       refuse_split_keywords, _sector_model, _stim_kind, warn_split_errors, whole_model,
                       whole_parents)
from .records import (_PROBLEM_KEYWORDS, _SINTER_KEYWORDS, _Unrecordable, load_configuration, _plain,
                      refuse_named_split, split_entry)

#: The matrix route's decoder class by repair.
_MATRIX_OWNERS = {None: "EnsembleBpDecoder", "lsd": "EnsembleBpLsdDecoder", "osd": "EnsembleBpOsdDecoder"}
#: The matrix route's keywords a problem with a sector model does not take, each with what to pass instead.
_SECTOR_PASSING_REFUSES = {
    "channel_probs": "the circuit or detector error model carries its priors: omit it",
    "channel_llrs": "the circuit or detector error model carries its priors: omit it",
    "logical_observables": "the circuit or detector error model carries its observables: omit it",
    "members": "sector passing generates its paths: ensemble_size= and the per-path lists shape the cohort",
}
#: The opening of the sector-passing decoder's refusal of a keyword it does not take.
_UNKNOWN_SECTOR_KEYWORD = "SectorDecoder got an unexpected keyword argument "
#: The CUDA sector owner's refusal of integer messages beside a hard path or a policy for each path.
_CUDA_FLOAT_PATHS = "require floating local state"


def single_route(cls: Any, problem: Any, **options: Any) -> Any:
    """Build a one-path sector-passing ``Vibe`` decoder with the repair of ``cls``, reporting errors under ``cls``."""
    with _keywords.in_the_name_of(cls._ldpc_spec.name, "Vibe"):
        return Vibe(problem, **single_keywords(cls, options))


def single_keywords(cls: Any, options: Mapping[str, Any]) -> dict[str, Any]:
    """Convert a BP class's ``options`` for a sector route to ``Vibe`` keywords with one path, the class's repair and
    ``axes`` from ``schedule``. Keep shared keywords, drop ``None`` defaults, and reject unsupported keywords by name.
    ``SinterDecoder`` also calls this in the parent process."""
    owner = cls._ldpc_spec.name
    method, repair = _method(owner, options["method"]), _keywords.SINGLE_REPAIRS[owner]
    own = cls._ldpc_keywords
    vibe = inspect.signature(Vibe.__new__).parameters
    options = {key: value for key, value in options.items() if value is not None or key not in cls._ldpc_keywords}
    for key in options:
        if key in vibe and key not in own:
            one = "" if key in ("ensemble_size", "axes") else "ensemble_size=1, "
            # A refinement repairs with LSD-0 and takes no other repair beside it.
            named = "" if key in ("repair", "refinement") else f"repair={repair!r}, "
            raise TypeError(f"{owner}: {key}= is a keyword of Vibe: call ldpc.Vibe(problem, method={method!r}, "
                            f"{one}{named}{key}=...)")
        if key in own and key not in vibe and key != "schedule":
            raise TypeError(f"{owner}: {key}= is a keyword of the whole matrix: omit it with method={method!r}")
    if "schedule" in options:
        name = getattr(_resolve._resolved_schedule(cls._ldpc_spec, options.pop("schedule")), "name")
        axes = {schedule: word for word, member in _resolve.AXIS_WORDS.items()
                for schedule, axis in _keywords._ENSEMBLE_SCHEDULE_AXES.items() if axis == member}
        axes["Flooding"] = "flooding"
        if name not in axes:
            raise ValueError(f"{owner}: schedule={name!r} does not run with method={method!r}: use {', '.join(axes)}")
        options["axes"] = axes[name]
    return {**options, "ensemble_size": 1, "repair": repair}


def _vibe_prefix(name: str, route_keywords: dict[str, Any], words: tuple[Any, ...]) -> Any:
    """Validate the options that ``Vibe`` checks before reading a problem, and return any requested window.

    The Sinter parent uses the same checks in the same order.
    """
    refuse_split_keywords(name, route_keywords)
    return _composed.window_of(name, *words)


def _sector_route_refusals(name: str, matrix_only: dict[str, Any]) -> None:
    """Reject matrix-only keywords when ``Vibe`` uses sector passing."""
    for key, reason in _SECTOR_PASSING_REFUSES.items():
        if matrix_only.get(key) is not None:
            raise ValueError(f"{name}: {key}: {reason}")


def refuse_repair_memory(name: str, options: Mapping[str, Any], repair: str | None, sector: bool = False) -> None:
    """Reject ``repair_memory`` without a repair, and on the CPU's sector route, naming ``name``."""
    on_cpu = options.get("repair_pool_budget_bytes") is not None
    if repair is None and (on_cpu or options.get("repair_workspace_budget_bytes") is not None):
        raise ValueError(f"{name}: repair_memory= limits a repair, and repair=None leaves none")
    if sector and on_cpu:
        raise ValueError(f"{name}: repair_memory= limits sector passing with backend='cuda' alone; on the CPU it "
                         f"limits the repair of a matrix (method='full')")


def _unsplit_settings(name: str, repair: str | None, backend: str, window: Any, refinement: int | None,
                      named: dict[str, Any], options: dict[str, Any]) -> int:
    """Fill in ``_UNSPLIT_RECIPE`` where a call on a circuit or detector error model without two sectors omits a value:
    the limit in ``named``, the scale in ``options`` and the refinement, which is returned. Refuse what needs
    ``method='full'`` by name."""
    from ..recommended import _UNSPLIT_RECIPE

    unsplit = "the detectors do not split into two sectors, so the whole matrix is decoded"
    if window is not None:
        raise ValueError(f"{name}: detector_rounds= and window=: {unsplit}; pass method='full' to decode it in windows, "
                         f"or partition= to name the sectors")
    if repair != "lsd":
        raise ValueError(f"{name}: repair={repair!r}: {unsplit}, with LSD-0 repair; pass method='full' for OSD-0 or no "
                         f"repair")
    if backend == "cuda":
        raise ValueError(f"{name}: backend='cuda': {unsplit}, on the CPU; pass method='full' for the CUDA matrix ensemble")
    if named["max_iterations"] is None:
        named["max_iterations"] = _UNSPLIT_RECIPE["max_iterations"]
    options.setdefault("min_sum_normalization", _UNSPLIT_RECIPE["min_sum_normalization"])
    return _UNSPLIT_RECIPE["refinement"] if refinement is None else refinement


def refuse_model_fields(owner: str, named: dict[str, Any]) -> None:
    """Reject explicit priors and observables when the model already includes them, naming ``owner``."""
    for key in _composed.PROBLEM_FIELDS:
        if named.get(key) is not None:
            raise ValueError(f"{owner}: {key}: {_SECTOR_PASSING_REFUSES[key]}")


def refuse_named_sector_keywords(name: str, options: dict[str, Any]) -> None:
    """Run ``keywords._refuse_named_keywords`` before reading options and report errors under ``name``, so the class
    and ``SinterDecoder`` raise the same message."""
    from .._sector import keywords as _sector_keywords

    with _keywords.in_the_name_of(name, "SectorDecoder"):
        _sector_keywords._refuse_named_keywords(options)


def vibe_refinement_where(kind: str | None, routed: str | None, backend: Any) -> str | None:
    """Return the route label for ``_ensemble_checks.refinement`` when ``REFINEMENT_MAX`` already applies (a matrix,
    ``method='full'`` or CUDA), or ``None`` if the call may use the CPU sector-passing decoder."""
    if kind is None:
        return "on the matrix ensemble"
    if routed == "full":
        return "on the matrix ensemble (method='full')"
    return "on CUDA" if backend == "cuda" else None


@functools.lru_cache(maxsize=1)
def _sector_passing_only() -> frozenset[str]:
    """Read the sector-specific keywords once from the native class signatures."""
    classes = _classes.central_decoder_classes(_core)
    keywords = set(_resolve._lane_keywords(_core._SectorDecoderF32) or ())
    keywords.add("cooperative_threads")
    keywords.difference_update(("axis", "iterations_per_sector"))
    keywords = {key for key in keywords if not key.startswith("path_") or key == "path_refill"}
    for owner in _MATRIX_OWNERS.values():
        cls = classes[owner]
        keywords.difference_update(cls._ldpc_keywords, cls._ldpc_lane_keywords)
    return frozenset(keywords | {"memory_budget", "node_lane_mode"})  # read before the CPU's native class


def _matrix_options(name: str, options: dict[str, Any], why: str | None) -> None:
    """Validate the matrix options and supply the generator with a list of axes."""
    if isinstance(options.get("axes"), str):
        options["axes"] = [options["axes"]]
    sector_only = _sector_passing_only()
    for key in options:
        if key in sector_only:
            raise _sector_keyword(name, key, why)


def _sector_keyword(name: str, key: str, why: str | None) -> ValueError:
    """Return the ``ValueError`` for passing sector-only keyword ``key`` to the matrix ensemble."""
    return ValueError(f"{name}: {key} is a keyword of the sector route, and the route is the matrix ensemble ({why})")


def _flooding(options: dict[str, Any]) -> bool:
    """Return whether ``options`` selects ``axes='flooding'`` in a build that supports it.

    In a build without flooding, this returns ``False`` and the decoder rejects the axis value."""
    from .._sector import keywords as _sector_keywords

    axis = options.get("axes")
    return ("flooding" in _sector_keywords._WORDS["axis"].__members__ and isinstance(axis, str)
            and _resolve.lexical_key(axis) == "flooding")


def _named_budget(options: Mapping[str, Any]) -> bool:
    """Return whether ``options`` sets a sector-passing BP budget (``_ensemble_checks.SECTOR_BUDGETS``)."""
    return any(options.get(key) is not None for key in _ensemble_checks.SECTOR_BUDGETS)


def refuse_flooding_without_budget(name: str, options: dict[str, Any]) -> None:
    """Reject flooding without a BP budget."""
    if _flooding(options) and not _named_budget(options):
        raise ValueError(f"{name}: axes='flooding' requires an explicit BP budget. "
                         "Set max_iterations= or iterations_per_pass=")


def refuse_passes_without_budget(name: str, options: dict[str, Any]) -> None:
    """Reject ``passes`` other than 3 when no BP budget is given, because beside a named count the recipe's
    ``iterations_per_pass`` has three entries on every model, and a count that differs from the number of limits. Shared
    by ``Vibe`` and ``SinterDecoder`` so both raise the same message."""
    from .. import recommended

    passes, recipe = options.get("passes"), recommended._SECTOR_RECIPE["iterations_per_pass"]
    limits = options.get("iterations_per_pass")
    if passes is not None and hasattr(limits, "__len__") and len(limits) != passes >= 2:
        raise ValueError(f"{name}: iterations_per_pass={np.asarray(limits).tolist()} has {len(limits)} entries and "
                         f"passes={int(passes)}: give one limit a pass, or omit passes=")
    if (passes is not None
            and passes >= 2 and passes != len(recipe)   # a count below 2 is the native '>= 2' refusal's
            and not _named_budget(options)):
        raise ValueError(f"{name}: passes={int(passes)} needs a BP budget of its own: beside a named passes= the "
                         f"recipe's limits are iterations_per_pass={recipe}. Name max_iterations= (each pass's "
                         f"limit) or iterations_per_pass= with one limit a pass")


#: The words of a refusal of the refinement itself, as its owners word it: CUDA's LSD owner off its ordinary and wide
#: kernels (``repair_decoder.inc``) and the sector option the refinement does not combine with
#: (``sector_options.hpp``). No device, memory or allocation error carries them: a CUDA error whose context names the
#: refinement reads "reset sector refinement counts: <the CUDA error>".
_REFINEMENT_REFUSALS = ("refinement runs on the ordinary, wide and wider kernels only", "refinement does not combine with")

#: The CUDA repair owner's refusal of a ``repair_workspace_budget_bytes`` that cannot hold one solver slot and its
#: admission cursor (``repair_workspace.hpp``).
_REPAIR_BUDGET_REFUSAL = "repair_workspace_budget_bytes cannot fit one solver slot and admission cursor"

#: The construction refusals that mean the refined repair slot does not fit an automatic budget: the CUDA sector
#: owner's automatic chunk (``sector_decoder_kernel_policy.inc``) and the repair owner's device budget
#: (``repair_workspace.hpp``). The reasons warned about in this process, each once.
_AUTOMATIC_SLOT_SHORTFALLS = ("one shot of this decoder takes", _REPAIR_BUDGET_REFUSAL)
_SLOT_FALLBACKS_WARNED: set[str] = set()


def _warn_slot_fallback(reason: str, note: str, stacklevel: int = 5) -> None:
    """Issue ``RefinementWarning`` the first time this process falls back to order 0 for ``reason``."""
    import warnings

    from ..recommended import RefinementWarning

    if reason not in _SLOT_FALLBACKS_WARNED:
        _SLOT_FALLBACKS_WARNED.add(reason)
        warnings.warn(note, RefinementWarning, stacklevel=stacklevel)


def _refuses_refinement(error: Exception) -> bool:
    """Return whether ``error`` rejects ``refinement`` itself, matching ``_REFINEMENT_REFUSALS`` or an unexpected
    ``'refinement'`` keyword."""
    text = str(error)
    unexpected = "unexpected keyword" in text and "'refinement'" in text
    return unexpected or any(words in text for words in _REFINEMENT_REFUSALS)


def _refined(construct: Any, count: int, defaulted: bool) -> Any:
    """Call ``construct(count, None)``, falling back to ``construct(0, note)`` if a default refinement is unsupported.

    When ``defaulted`` is ``True`` and the solver rejects ``refinement`` (a ``TypeError`` or ``ValueError`` matched by
    ``_refuses_refinement``), rebuild with ``refinement=0``, record the reason in ``explain()``, and emit
    ``RefinementWarning`` once per process per reason. Any other error, including device or allocation failures
    that the sector bindings raise as ``ValueError``, propagates without retry. An explicit ``refinement`` is never
    retried."""
    try:
        return construct(count, None)
    except (TypeError, ValueError) as error:
        if not (defaulted and count and _refuses_refinement(error)):
            raise
        refusal = error
    note = f"refinement resolved to 0: {refusal}"
    reason = next((words for words in _REFINEMENT_REFUSALS if words in str(refusal)), "unexpected keyword")
    decoder = construct(0, note)
    _warn_slot_fallback(reason, note, stacklevel=6)
    return decoder


@functools.lru_cache(maxsize=1)
def _route_options() -> tuple[str, ...]:
    """Return the ``Vibe`` parameters between ``partition`` and ``route_keywords``, which belong to the selected
    route."""
    names = tuple(inspect.signature(Vibe.__new__).parameters)
    return names[names.index("partition") + 1:names.index("route_keywords")]


@functools.lru_cache(maxsize=1)
def _none_defaults() -> frozenset[str]:
    """Return the ``Vibe`` keywords and private hooks whose default is ``None``.

    Passing ``None`` for any of these is treated as omitting it in ``Vibe``, configuration records and
    ``SinterDecoder``."""
    return frozenset(name for name, parameter in inspect.signature(Vibe.__new__).parameters.items()
                     if parameter.default is None).union("_" + key for key in _keywords._HOOKS)


def _snapshot(keywords: Mapping[str, Any]) -> dict[str, Any]:
    """Convert construction ``keywords`` to a plain-data dictionary for ``configuration()``.

    Problem priors and observables are omitted, as are ``None`` values for keywords in ``_none_defaults()``. Values
    that cannot be converted by ``_plain`` are wrapped in ``_Unrecordable``."""
    record: dict[str, Any] = {}
    for key, value in keywords.items():
        if key in _PROBLEM_KEYWORDS or (value is None and key in _none_defaults()):
            continue
        try:
            record[key] = _plain(value)
        except TypeError:
            record[key] = _Unrecordable(value)
    return record


def refuse_ensemble_enums(keywords: Mapping[str, Any]) -> None:
    """Reject native enums before Sinter converts them to string names."""
    for key in ("axes", "_layered_colouring", "_convergence_check", "_execution_policy", "_simd_mode"):
        value = keywords.get(key)
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, enum.Enum) or (isinstance(value, (list, tuple))
                                            and any(isinstance(item, enum.Enum) for item in value)):
            raise TypeError(f"Vibe: {key} takes a name, not a native enum")


def _member_axis(axis: str) -> _core.SerialEnsembleAxis:
    if not isinstance(axis, str):
        raise TypeError("axis must be 'horizontal' or 'vertical'")
    return _construct._axis_member(_core.SerialEnsembleAxis, axis)


def _own_values(keywords: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``keywords`` with list and array values shallow-copied so later mutations do not affect the decoder.
    Convert ``iterations_per_pass`` from any ordered iterable to a list."""
    from .._sector.keywords import _iterable

    own = {key: copy.copy(value) if isinstance(value, (list, np.ndarray)) else value
           for key, value in keywords.items()}
    limits = own.get("iterations_per_pass")
    if not isinstance(limits, (str, bytes, Mapping, Set)) and _iterable(limits):
        own["iterations_per_pass"] = list(limits)
    return own


#: The keywords that say how many paths or members to run. Without one the count is ``Vibe``'s own choice.
_COUNT_KEYWORDS = ("ensemble_size", "_members", "axes")


def _recorded(build: Any) -> Any:
    """Wrap ``build`` so the returned decoder records its construction keywords and any defaults from
    ``_vibe_resolved``."""

    @functools.wraps(build)
    def new(cls: Any, problem: Any, **keywords: Any) -> Any:
        if keywords.get("backend") == "cpu":
            keywords["backend"] = "auto"
        refuse_ensemble_enums(keywords)
        own_count = all(keywords.get(key) is None for key in _COUNT_KEYWORDS)
        # Nobody is warned of a path count they did not ask for: the record alone states it.
        with _keywords.repair_memory_words(keywords), _records.recording(), \
                _path_capacity.quiet() if own_count else contextlib.nullcontext():
            decoder = build(cls, problem, **keywords)
        resolved = {key: value for key, value in getattr(decoder, "_vibe_resolved", {}).items()
                    if keywords.get(key) is None}
        if keywords.get("partition") is not None:
            keywords = {**keywords, "partition": split_entry(keywords["partition"])}
        try:
            decoder._vibe_configuration = _snapshot({**keywords, **resolved})
        except AttributeError:
            pass  # an object that takes no attribute has no configuration() either: the build is never refused for it
        return decoder

    return new


class Vibe(metaclass=ABCMeta):
    """An ensemble of belief propagation (BP) decoders for one problem.

    Pass a circuit, detector error model or check matrix. ``Vibe`` selects the
    method for it. ``decoder.explain()["route"]`` reports the route.

    >>> import ldpc, stim
    >>> circuit = stim.Circuit.generated("surface_code:rotated_memory_x",
    ...     distance=5, rounds=5, after_clifford_depolarization=0.001)
    >>> decoder = ldpc.Vibe(circuit)
    >>> syndromes = circuit.compile_detector_sampler().sample(1000)
    >>> decoder.batch_decode(syndromes).shape
    (1000, 1)

    Parameters
    ----------
    problem : PCM or array_like, SectorModel, stim.Circuit or stim.DetectorErrorModel
        Pass ``channel_probs`` or ``channel_llrs`` for a matrix. The other
        inputs include their own priors and observables. Do not decompose the
        errors of a detector error model.
    ensemble_size : int, optional
        Number of decoders to run, each with its own update order. Defaults to
        8 paths on sectors, 2 members on a matrix, or 1 on a single-check
        matrix without ``axes``. Larger values give fewer failures
        and take longer.
    method : {'sector_passing', 'full'}, optional
        ``'sector_passing'`` alternates between the X and Z sectors, or decodes
        the only one. It is the default when detectors can be assigned to
        sectors. ``'full'`` decodes the whole matrix.
    repair : {'lsd', 'osd', None}, default='lsd'
        Solver to run when BP does not solve a shot. Without a window, sector
        passing also repairs shots where the paths disagree. ``None`` disables
        repair.
    refinement : int, optional
        Number of fault groups that repair may swap to improve its correction.
        Defaults to 32 with LSD on a circuit or detector error model, and to 0
        on a matrix or with ``method='full'``. The limit is 4096 for CPU sector
        passing and 1024 elsewhere. Sector passing supports it only with
        ``repair='lsd'``.
    max_iterations : int, optional
        Maximum BP iterations per member, at least 1. Defaults to 30 on a
        matrix or with ``method='full'``, and to 5 on a circuit whose detectors
        do not split into sectors. On sector passing, this sets the limit for
        every pass instead of ``iterations_per_pass``.
    passes : int, optional
        Passes per path, one sector per pass. Defaults to 3, or 4 when both
        sectors carry observables and are decoded together. Any value but 3
        also needs ``iterations_per_pass`` or ``max_iterations``.
    iterations_per_pass : ordered iterable of int, optional
        BP iteration limit for each pass. Defaults to ``[1, 2, 4]`` or
        ``[1, 2, 4, 2]``, and its length sets ``passes``. Pass either this or
        ``max_iterations``.
    prior_policy, fractional_bits, min_sum_normalization : scalar or sequence, optional
        Pass one value, or a list with one value per path on sector passing.
        ``prior_policy`` selects whether a pass uses the other sector's beliefs
        (``'feedback'``) or solved faults (``'hard_reweight'``). Paths
        alternate, or all use ``'feedback'`` if a fault has probability above
        1/2. ``min_sum_normalization`` scales min-sum messages, defaulting to
        0.875 on a circuit or detector error model, and to 1 on a matrix or
        with ``method='full'``.
        ``fractional_bits`` sets the fractional bits of an integer format.
    hard_reweight_weight : float, optional
        Weight given to the other sector's solution on a hard path, above 0 and
        up to 1. The default is 0.75, and 1 trusts it fully.
    axes : str or sequence of str, optional
        ``"horizontal"`` (default) updates check by check and ``"vertical"``
        bit by bit. A list sets one axis per member or path. Single-path sector
        passing also accepts ``"flooding"``.
    backend : {'cpu', 'auto', 'scalar', 'neon', 'avx2', 'avx512', 'cuda'}, default='auto'
        ``'auto'`` uses the best CPU instructions and ``'cuda'`` uses the GPU.
        The other values restrict the CPU instruction set.
    precision : str or sequence of str, optional
        Number format for BP messages (``'f32'``, ``'f64'``, ``'i16'`` or
        ``'i8'``). Defaults to ``'i16'`` for CPU sector passing and ``'f32'``
        elsewhere.
    channel_probs : float or array_like of float, shape (bit_count,), optional
        Error probability of each bit of a matrix, or one for all bits.
    channel_llrs : array_like of float, shape (bit_count,), optional
        Log-likelihood ratios log((1 - p) / p) instead of ``channel_probs``.
        CPU repair requires values of at least 0.
    logical_observables : PCM or array_like, shape (logical_count, bit_count), optional
        Observables of a matrix. When given, decoding returns observable flips.
    seed : int, optional
        Seed for update orders. Uses a fixed seed if omitted.
    detector_rounds : array_like of int, optional
        Round of each detector or check for ``window``. Defaults to the third
        detector coordinate of a circuit or detector error model.
    window : int, optional
        Decode in sliding windows of this many rounds. At code distance d, start
        with ``window=(3 * d + 1) // 2, commit=d``.
    commit : int, optional
        Rounds committed per window, from 1 to ``window`` (half by default). The
        remaining rounds must cover the span of any single fault.
    rounds : int, optional
        Total rounds when later rounds have no detectors.
    partition : sequence of int, mapping or callable, optional
        Custom split assigning each detector to sector 0 or 1, as a list or
        function of its index and coordinates.
    **route_keywords
        See Other Parameters.

    Other Parameters
    ----------------
    {shared_keywords}
    proof : {'logical_sector', 'syndrome'}, optional
        ``'logical_sector'`` accepts a path solving the observable sector
        (default when sufficient). ``'syndrome'`` requires solving both. It is
        the default without observables and is needed for corrections with a
        window or on CUDA.
    stop_at_first_valid_path : bool, optional
        If ``True``, return the first valid path. If ``False``, run all paths
        and return the likeliest correction. By default, a shot stops once
        enough paths agree on the observables, or on the committed rounds in a
        window. With one sector and no window on the CPU, it stops at the first
        valid path. Without a window on the CPU, passing ``True`` or ``False``
        when each observable uses one of the two sectors also runs four joint
        passes instead of two halves.
    memory_budget : int, float or 'auto', optional
        GPU memory limit for sector passing in bytes, or a fraction of free memory.

    Returns
    -------
    decoder
        ``decode`` decodes one syndrome and ``batch_decode`` decodes one row per
        shot. Both return observable flips when observables are present, or
        corrections otherwise. ``converged`` reports if the last shot was
        solved, and ``batch_decode(..., details=True)`` reports each shot.

    Notes
    -----
    See ``docs/vibe.md`` for method selection and ``docs/options.md`` for
    common options.
    """

    def __new__(cls, problem: Any, *, ensemble_size: int | None = None, method: str | None = None,
                repair: str | None = "lsd",
                refinement: int | None = None, max_iterations: int | None = None,
                backend: str = "auto", precision: str | Sequence[str] | None = None,
                channel_probs: Any = None, channel_llrs: Any = None, logical_observables: Any = None,
                seed: int | None = None, detector_rounds: Any = None,
                window: int | None = None, commit: int | None = None, rounds: int | None = None,
                partition: Any = None,
                passes: int | None = None, iterations_per_pass: Iterable[int] | None = None,
                prior_policy: Any = None, hard_reweight_weight: float | None = None, fractional_bits: Any = None,
                min_sum_normalization: Any = None, axes: Any = None, layered: bool | None = None,
                bits_per_step: int | None = None, correction_limit: int | None = None,
                device_id: int | None = None, chunk_shots: int | None = None, collect_statistics: bool | None = None,
                repair_memory: int | None = None,
                collect_posteriors: bool | None = None, stream_chunks: bool | None = None, llr_history: str | None = None,
                member_cutoff: str | None = None, repair_each_member: bool | None = None, proof: str | None = None,
                stop_at_first_valid_path: bool | None = None, memory_budget: int | float | str | None = None,
                **route_keywords: Any) -> Any:
        name = cls.__name__
        supplied = locals()
        refuse_other_problem(name, problem)
        warn_split_errors(problem)
        _keywords.refuse_other_numbers(cls, supplied)
        route_keywords.update((key, supplied[key]) for key in _route_options() if supplied[key] is not None)
        _keywords.take_repair_memory(name, route_keywords, backend)
        _keywords.take_hooks(name, route_keywords)
        members = route_keywords.pop("members", None)
        detector_rounds = _composed.default_rounds(name, problem, detector_rounds, window)
        window = _vibe_prefix(name, route_keywords, (detector_rounds, window, commit, rounds,
                                                     route_keywords.pop("window_chunk_shots", None)))
        kind = problem_kind(problem)
        routed = _method(name, method)
        size = _ensemble_checks.ensemble_size(name, ensemble_size)
        if seed is not None:
            from .. import recommended

            with _keywords.in_the_name_of(f"{name}: seed", "seed"):
                seed = recommended._validate_seed(seed)
        repair = _ensemble_checks.repair(name, repair)
        refuse_repair_memory(name, route_keywords, repair)
        _keywords.drop_ldpc2_order_zero(route_keywords, repair or "")
        _keywords.refuse_thread_count(name, route_keywords)
        _keywords.refuse_unknown_keywords(name, route_keywords)
        matrix_only = dict(max_iterations=max_iterations, channel_probs=channel_probs, channel_llrs=channel_llrs,
                           logical_observables=logical_observables, members=members)
        # The CPU sector-passing decoder takes the widest refinement; every other route refuses a wider one by name, a
        # matrix (whose only route is the matrix ensemble) and CUDA before any route is read.
        where = vibe_refinement_where(kind, routed, backend)
        count = _ensemble_checks.refinement(name, repair, refinement, _ensemble_checks.REFINEMENT_MAX if where else
                                            _ensemble_checks.SECTOR_REFINEMENT_MAX, where)
        # An omitted count leaves the matrix ensemble at its own default, order 0.
        matrix_refinement = None if refinement is None else count
        # explain()['route'] of the matrix routes: the matrix as given, or a problem's whole matrix.
        whole = _records.explain_route(kind or "matrix")
        if kind == "SectorModel" and routed == "full":
            refuse_partition(name, partition, "a SectorModel carries its own split")
            with whole:
                return cls._parents(name, problem, size, repair, matrix_refinement, backend, precision, seed,
                                    matrix_only, route_keywords, window)
        # A named split requests the sector route unless the method already selects a route.
        sector_passing = _METHODS[routed] if routed is not None else None
        if routed is None and partition is not None:
            sector_passing = True
        model, why = _sector_model(name, problem, sector_passing, partition=partition)
        if model is not None:
            _sector_route_refusals(name, matrix_only)
            refuse_repair_memory(name, route_keywords, repair, sector=True)
            # max_iterations=T is the limit of each pass; without it and iterations_per_pass the recipe's limits hold.
            _ensemble_checks.sector_budget(name, max_iterations, route_keywords, "on the sector route")
            build = functools.partial(
                cls._sector_passing, name, size=size, repair=repair, count=count, refinement=refinement, backend=backend,
                precision=copy.copy(precision), seed=seed, options=_own_values(route_keywords), window=window)
            decoder = build(model)
            if window is not None:
                build.keywords["window"] = window._replace(
                    detector_rounds=decoder._decoder.plan._requested["detector_rounds"])
            # ``update_channel_probs`` builds it again, on the same model with other priors.
            decoder._rebuild, decoder._columns = build, None if kind == "SectorModel" else "compiled"
        else:
            _ensemble_checks.refuse_wide_refinement(name, count, "on the matrix ensemble")
            note = None
            if kind is not None and routed is None:  # no two sectors were found
                matrix_refinement = _unsplit_settings(name, repair, backend, window, matrix_refinement, matrix_only,
                                                      route_keywords)
                note = f"whole matrix: {why}"
            with whole, _records.explain_note(note):
                decoder = cls._matrix(name, problem, note or why, size, repair, matrix_refinement, backend,
                                      dict(matrix_only, precision=precision, seed=seed), route_keywords, window=window)
        if window is None and not isinstance(decoder, cls):
            cls.register(type(decoder))  # a composed decoder is returned unregistered
        return decoder

    class _Member(_core.SerialEnsembleMember):
        """Make one member with an exact visit order for the private hook ``_members=``.

        Use ``'horizontal'`` with a permutation of the check rows or
        ``'vertical'`` with a permutation of the bit columns.
        """
        def __init__(self, axis: str, order: Sequence[int]) -> None:
            super().__init__(_member_axis(axis), order)

    @classmethod
    def from_configuration(cls, problem: Any, configuration: Any, **problem_keywords: Any) -> Any:
        """Build a Vibe decoder from a saved configuration.

        Parameters
        ----------
        problem : circuit, detector error model, matrix or SectorModel
            The problem to decode, as for ``Vibe``.
        configuration : dict or str or os.PathLike
            A record from ``decoder.configuration()`` or the path to its JSON file.
        **problem_keywords
            Supply the matrix's ``channel_probs`` or ``channel_llrs`` and optional
            ``logical_observables`` separately.

        Returns
        -------
        decoder
            The decoder that ``Vibe`` builds for this problem from the saved
            keywords.

        Raises
        ------
        TypeError
            For an invalid record type, an unexpected keyword or a Sinter
            transport setting. Use ``SinterDecoder.from_configuration`` for
            records with transport settings.
        ValueError
            For a different decoder's record, a partition
            saved as a digest or function name, or an invalid keyword value.
        OSError, json.JSONDecodeError
            If reading the file or parsing its JSON fails.
        """
        other = sorted(set(problem_keywords) - set(_PROBLEM_KEYWORDS))
        if other:
            raise TypeError(f"{cls.__name__}.from_configuration: {', '.join(other)}= is not a problem keyword "
                            f"({', '.join(_PROBLEM_KEYWORDS)}); name it in the configuration")
        keywords = load_configuration(configuration)[0]
        refuse_named_split(f"{cls.__name__}.from_configuration: ", f"{cls.__name__}(problem, ...)", keywords,
                           ("partition",))
        sinter = [key for key in _SINTER_KEYWORDS if key in keywords]
        if sinter:
            raise TypeError(f"{cls.__name__}.from_configuration: {', '.join(f'{key}=' for key in sinter)} "
                            f"{'is a keyword' if len(sinter) == 1 else 'are keywords'} of SinterDecoder, not of "
                            f"{cls.__name__}: load this record with SinterDecoder.from_configuration, or drop the "
                            f"keyword (num_threads= is an "
                            f"argument of batch_decode)")
        return cls(problem, **{**keywords, **problem_keywords})

    @staticmethod
    def _matrix(name: str, problem: Any, why: str | None, size: int | None, repair: str | None, refinement: int | None,
                backend: str, named: dict[str, Any], options: dict[str, Any],
                window: Any = None) -> Any:
        """Build the matrix ensemble with ``repair`` on a matrix or on the whole matrix of a Stim problem. When
        ``window`` is set, build a windowed matrix ensemble via ``composed.vibe_matrix``."""
        classes = _classes.central_decoder_classes(_core)
        central = classes[_MATRIX_OWNERS[repair]]
        _matrix_options(name, options, why)
        named = dict(named, max_iterations=_keywords.default_budget(named["max_iterations"]))
        kind = _stim_kind(problem)
        if kind is not None:
            problem = whole_model(name, kind, problem, named, "a matrix ensemble")
        named = dict(named, ensemble_size=size)
        with _keywords.in_the_name_of(name, central.__name__):
            if window is not None:
                return _composed.vibe_matrix(name, problem, repair, refinement, backend, named, options, window)
            # An omitted keyword leaves the class's own default in force.
            options = dict(options, backend=backend, **{key: value for key, value in named.items() if value is not None})
            if repair is not None and refinement is not None:
                options["refinement"] = refinement
            return central(problem, **options)

    @staticmethod
    def _parents(name: str, model: Any, size: int | None, repair: str | None, refinement: int | None,
                 backend: str, precision: str | None, seed: int | None, named: dict[str, Any], options: dict[str, Any],
                 window: Any) -> Any:
        """Build ``Vibe`` with ``method='full'`` on a ``SectorModel``.

        Decode the model's original parents as a whole matrix with its priors and observables, or build the windowed
        decoder via ``composed.vibe_matrix`` when ``window`` is set."""
        refuse_model_fields(name, named)
        refuse_signed_parent_matrix(name, model)
        why = "method='full' on a SectorModel"
        if window is not None:
            _matrix_options(name, options, why)
            budget = _keywords.default_budget(named["max_iterations"])
            with _keywords.in_the_name_of(name, _MATRIX_OWNERS[repair]):
                return _composed.vibe_matrix(name, model, repair, refinement, backend,
                                             dict(named, precision=precision, seed=seed, ensemble_size=size,
                                                  max_iterations=budget), options, window)
        named = dict(named)
        matrix = whole_parents(model, named)
        decoder = Vibe._matrix(name, matrix, why, size, repair, refinement, backend,
                               dict(named, precision=precision, seed=seed), options)
        if not isinstance(decoder, Vibe):
            Vibe.register(type(decoder))
        return decoder

    @staticmethod
    def _sector_passing(name: str, model: Any, *, size: int | None, repair: str | None, count: int, refinement: Any,
                        backend: str, precision: str | None, seed: int | None, options: dict[str, Any],
                        window: Any = None) -> Any:
        """Build the sector decoder or its windows from one merged recipe."""
        from .. import recommended
        from .._sector import decoder as _sector_decoder, halves as _halves, keywords as _sector_keywords
        from . import quantization as _quantization

        if backend != "cuda":
            _resolve.checked_backend(name, _core, backend)
        if count and repair != "lsd":
            raise ValueError(f"{name}: refinement={refinement!r} with repair='osd' under sector passing: only LSD-0 is "
                             f"refined there; use BpLsdDecoder, or Vibe with repair='lsd'")
        if backend == "cuda":
            _ensemble_checks.refuse_wide_refinement(name, count, "on CUDA")
        options = _keywords.sector_hooks(options)
        refuse_named_sector_keywords(name, options)
        limits = options.get("iterations_per_pass")
        if options.get("passes") is None and limits is not None and len(limits) != 3:
            options = {**options, "passes": len(limits)}  # one limit a pass; three is the recipe's own count
        refuse_flooding_without_budget(name, options)
        refuse_passes_without_budget(name, options)
        flooding = _flooding(options)
        kwargs, recipe_note = recommended._sector_passing_keywords(
            model, window=window is not None, size=size, repair=repair, precision=precision, seed=seed,
            backend=backend, options=options)
        if options.get("passes") == 2 and kwargs.get("stop_at_first_valid"):  # the recipe where one sector decides
            raise ValueError(f"{name}: passes must be at least 3 unless both sectors carry observables; got 2")
        recipe_count = kwargs.pop("refinement", count)
        if refinement is None:
            count = recipe_count
        if flooding and "layered" not in options:
            kwargs.pop("layered", None)  # the recipe layers its serial iterations; a flooding visit has no order to layer
        ran = {"refinement": count}  # the count of the construction that returns
        per_path = (precision, options.get("fractional_bits"), options.get("min_sum_normalization"))
        sectors = (None if window is not None or backend == "cuda" or any(map(_sector_keywords._vector, per_path)) else
                   _halves.observable_sectors(model, kwargs.get("ensemble_size", 1), options))
        if sectors is not None:
            recipe_note = _halves.NOTE + ("; with repair=None no path is repaired" if repair is None else "")

        def construct(refine: int, note: str | None) -> Any:
            ran["refinement"] = refine
            with _keywords.in_the_name_of(name, "SectorDecoder"):
                try:
                    if window is not None:
                        return _composed.vibe_sector_window(name, model, kwargs, refine, window)
                    refined = {"refinement": refine} if refine else {}
                    if sectors is not None:
                        def half(index: int, part: Any) -> Any:
                            recipe, _ = recommended._sector_passing_keywords(
                                part, size=(kwargs["ensemble_size"] + 1 - index) // 2, repair=repair,
                                precision=precision, seed=seed, backend=backend, options=options)
                            recipe.pop("refinement", None)
                            return _sector_decoder._SectorDecoder(part, **recipe, **refined)

                        noted = _records._noted_class(
                            _halves._SectorHalvesDecoder, "; ".join(text for text in (recipe_note, note) if text))
                        return noted(model, sectors, half)
                    notes = "; ".join(text for text in (recipe_note, note) if text)
                    owner = _sector_decoder._SectorDecoder
                    if notes:
                        owner = _records._noted_class(owner, notes)
                    return owner(model, **kwargs, **refined)
                except ValueError as error:
                    # Give both routes the public constructor's unknown-keyword error.
                    if str(error).startswith(_UNKNOWN_SECTOR_KEYWORD):
                        key = str(error)[len(_UNKNOWN_SECTOR_KEYWORD):].strip("'")
                        if key in inspect.signature(Vibe.__new__).parameters:
                            raise TypeError(f"{name}: {key}= is a keyword of the whole matrix: omit it with "
                                            f"method='sector_passing'") from None
                        raise TypeError(f"{name}() got an unexpected keyword {key!r}") from None
                    if _CUDA_FLOAT_PATHS in str(error):
                        raise ValueError(f"{name}: precision={precision!r} with backend='cuda' needs prior_policy='feedback': "
                                         f"omit precision=, or decode on the CPU") from None
                    raise

        # The recipe's own number format is no news to a caller who named none.
        own_format = precision is None and options.get("fractional_bits") is None
        try:
            with _quantization.own_format() if own_format else contextlib.nullcontext():
                decoder = _refined(construct, count, refinement is None)
        except ValueError as error:
            if not (refinement is None and count):
                raise
            own_budget = "repair_workspace_budget_bytes" in kwargs or kwargs.get("memory_budget", "auto") != "auto"
            if own_budget and _REPAIR_BUDGET_REFUSAL in str(error):
                # The caller's limit of the repair, or of the whole decoder, leaves no slot for the default refinement.
                raise ValueError(f"{error}: the default refinement={count} needs a refined repair slot; pass "
                                 f"refinement=0, or a larger repair_memory") from error
            reason = next((words for words in _AUTOMATIC_SLOT_SHORTFALLS if words in str(error)), None)
            if own_budget or reason is None:
                raise
            # An automatic budget that cannot hold the refined slot: order 0, with the reason read back and warned.
            told = _keywords._ENGINE_LIMIT.sub("repair_memory", str(error))
            note = f"refinement resolved to 0: the automatic budget cannot hold the refined repair slot ({told})"
            decoder = construct(0, note)
            _warn_slot_fallback(reason, note)
        if refinement is None and backend == "cuda" and repair == "lsd":
            # On CUDA the record names the count that ran, the recipe's or 0 where the owner refused it, so a saved
            # record rebuilds this decoder whatever the default.
            with contextlib.suppress(AttributeError):
                decoder._vibe_resolved = dict(ran)
        return decoder


Vibe.__new__ = staticmethod(_recorded(Vibe.__new__))  # type: ignore[method-assign]  # a decoder carries its keywords


if Vibe.__doc__:
    Vibe.__doc__ = inspect.cleandoc(Vibe.__doc__).replace("{shared_keywords}", "\n".join(
        f"{row.name} : {row.type}, optional\n" + textwrap.fill(
            row.vibe, 79, initial_indent="    ", subsequent_indent="    ",
            break_long_words=False, break_on_hyphens=False)
        for row in _keywords._KEYWORDS if row.vibe is not None
    ))

Vibe.__init__ = _classes._documented_init(Vibe.__doc__)  # type: ignore[method-assign]
Vibe.__new__.__doc__ = _keywords.NEW_DOC
Vibe.__module__ = "ldpc"
