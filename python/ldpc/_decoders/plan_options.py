"""Define option classes and vocabularies for decoding plans: windows, repair and execution profiles.

Accepted plan options come from ``src_python/module/plan_owner_specs.inc``, and supported repairs come from
:mod:`ldpc._decoders.repair`.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, Mapping, get_args

import numpy as np

from ..window import _integer, _window_commit
from .problems import _method
from .repair import RepairFallback, RepairMethod

#: The plan vocabularies, one definition each; ``_central.pyi`` re-exports them.
Backend = Literal["cpu", "auto", "scalar", "neon", "avx2", "avx512", "cuda"]
PlanPrecision = Literal["f32", "f64", "i8", "i16"]

_FAMILIES = {
    "bp": "BpDecoder", "bp_lsd": "BpLsdDecoder", "bp_osd": "BpOsdDecoder",
    "lsd": "LsdDecoder", "osd": "OsdDecoder",
    "ensemble_bp": "EnsembleBpDecoder",
    "ensemble_bp_lsd": "EnsembleBpLsdDecoder",
    "ensemble_bp_osd": "EnsembleBpOsdDecoder",
    "sector": "SectorDecoder",
}
#: The families a plan names. ``'vibe'`` is the schedule ensemble, ``ldpc.Vibe``'s word: ``options['method']``
#: chooses its route as ``Vibe``'s ``method`` does (``'sector_passing'`` the sector-passing decoder, omitted or
#: ``'full'`` the matrix ensemble), and the plan runs that route's stage one (``_stage``).
_PLAN_FAMILIES = ("bp", "lsd", "osd", "vibe")
#: The route key of a ``'vibe'`` plan, read by the plan layer alone.
_ROUTE_KEYS = frozenset({"method"})


def _vibe_stage(options: Any) -> str:
    """Return the first stage of a ``'vibe'`` plan: ``'sector'`` for sector passing or ``'ensemble_bp'``."""
    if not isinstance(options, Mapping):
        return "ensemble_bp"  # the options' own refusal comes later
    owner = "DecodingPlan('vibe')"
    return "sector" if _method(owner, options.get("method")) == "sector_passing" else "ensemble_bp"


def _native_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``options`` without ``'method'``, which native constructors do not accept."""
    return {key: value for key, value in options.items() if key not in _ROUTE_KEYS}


def _owner_word(owner: str) -> str:
    """Format a native decoder family key as a user-facing plan name."""
    return {"ensemble_bp": "vibe", "sector": "vibe (method='sector_passing')",
            "ensemble_bp_lsd": "vibe (repair lsd)", "ensemble_bp_osd": "vibe (repair osd)"}.get(owner, owner)


#: The owner families a central class builds (the CUDA ones take the native message_bits).
_CENTRAL_FAMILIES = frozenset({"bp", "bp_lsd", "bp_osd", "ensemble_bp", "ensemble_bp_lsd", "ensemble_bp_osd"})
_BACKENDS: tuple[str, ...] = get_args(Backend)
# A partial CUDA window builds inners without an ensemble stage at this chunk when the execution
# profile names none; the window composes its own chunk at or below it from free memory.
_CUDA_WINDOW_INNER_CHUNK = 32768


def _owner_table() -> Mapping[str, Any]:
    """Return ``_core._plan_owner_specs()`` keyed by decoder family."""
    from .. import _core
    from . import capabilities as _capabilities
    return _capabilities.plan_owner_capabilities(_core)


@functools.lru_cache(maxsize=1)
def _option_vocabulary() -> tuple[frozenset[str], frozenset[str]]:
    """Return ``(execution_keys, reserved_keys)`` from ``_owner_table()``.

    ``execution_keys`` holds keywords accepted in ``ExecutionProfile.options``
    by at least one decoder. ``reserved_keys`` adds keywords passed as plan or
    profile fields or ``compile()`` arguments, which ``DecodingPlan.options``
    rejects.
    """
    keywords = [keyword for row in _owner_table().values() for keyword in row.keywords.values()]
    execution = frozenset(keyword.name for keyword in keywords
                          if keyword.scope == "execution" and not keyword.field)
    reserved = execution | frozenset(keyword.name for keyword in keywords if keyword.field)
    return execution, reserved


def _resolved_backend(backend: str) -> str:
    """Resolve ``ExecutionProfile.backend`` through the native backend registry.

    ``'auto'`` selects the best available CPU backend. A named CPU backend sets
    an upper limit checked against the host CPU and process cap, raising the
    same ``ValueError`` across all families if unavailable. ``'cuda'`` is
    returned unchanged.
    """
    if backend == "cuda":
        return backend
    from .. import _core
    try:
        return str(_core._resolve_backend_request("auto" if backend == "cpu" else backend))
    except RuntimeError as error:  # the registry's own diagnostic, kept whole
        raise ValueError(f"ExecutionProfile: {error}") from None


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, np.ndarray):
        return _freeze(value.tolist())
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    # Native enumeration values and SerialEnsembleMember descriptors are
    # immutable. Keeping them keeps the native constructor vocabulary.
    if value is None or isinstance(value, (str, int, float, bool, np.generic)):
        return value
    from .. import _core
    if isinstance(value, _core.SerialEnsembleMember) or (
        type(value).__module__ == "ldpc._core" and hasattr(value, "name")
    ):
        return value
    raise TypeError(f"unsupported plan option value: {type(value).__name__}")


def _options(options: Mapping[str, Any], *, execution: bool) -> Mapping[str, Any]:
    if not isinstance(options, Mapping) or any(not isinstance(key, str) for key in options):
        raise TypeError("options must be a mapping with string keys")
    execution_keys, reserved_keys = _option_vocabulary()
    invalid = set(options) - execution_keys if execution else set(options) & reserved_keys
    if invalid:
        location = ("DecodingPlan.options" if execution else
                    "ExecutionProfile, compile() or a DecodingPlan field")
        raise ValueError(f"options {sorted(invalid)} belong in {location}")
    frozen: Mapping[str, Any] = _freeze(options)
    return frozen


def _flag(value: Any, name: str) -> bool:
    """Validate that a boolean flag (``correction``, ``details``, ``bit_packed``) is a Python ``bool``."""
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool")
    return value


_INT32_MIN, _INT32_MAX = int(np.iinfo(np.int32).min), int(np.iinfo(np.int32).max)


def _num_threads(value: Any) -> int:
    """Validate and return a non-negative integer thread count."""
    if type(value) is int and 0 <= value <= _INT32_MAX:
        return value
    threads = _integer(value, "num_threads", minimum=_INT32_MIN)
    if threads < 0:
        raise ValueError("num_threads must be non-negative")
    return threads


@dataclass(frozen=True)
class ExecutionProfile:
    """Store execution settings. Runtime choices are reported in diagnostics.

    Parameters
    ----------
    backend : {'auto', 'cpu', 'scalar', 'neon', 'avx2', 'avx512', 'cuda'}, default 'auto'
        ``'auto'`` and ``'cpu'`` select the best available CPU backend.
        ``'cuda'`` selects the GPU, and the other names cap the CPU instruction
        set.
    num_threads : int, default 0
        CPU worker threads per call. ``0`` keeps the native decoder's default.
        For single-shot CPU sector passing (and each sector window's inner
        decoder at batch size 1), that default uses ``min(paths, OpenMP
        threads, physical cores)`` threads. Counts remain subject to native
        memory, thread and nested-team limits. On CUDA, a whole-matrix plan
        ignores ``num_threads``, and a windowed plan rejects values above 1.
        Negative values raise ``ValueError``.
    options : mapping, default {}
        Native execution controls (``_simd_mode``, ``_execution_policy``,
        ``chunk_shots``, ``device_id`` and others). Unknown keys raise
        ``ValueError``.

    Notes
    -----
    Construction does not check host hardware. ``DecodingPlan.validate``
    resolves the backend on the host and rejects backends or keys that the
    target decoder does not accept.
    """

    backend: Backend = "auto"
    num_threads: int = 0
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.backend == "cpu":
            object.__setattr__(self, "backend", "auto")
        if self.backend not in _BACKENDS:
            raise ValueError(f"backend must be one of {_BACKENDS}")
        object.__setattr__(self, "num_threads", _num_threads(self.num_threads))
        object.__setattr__(self, "options", _options(self.options, execution=True))


@dataclass(frozen=True)
class WindowOptions:
    """Configure sliding-window decoding over detector rounds.

    Configures the window decoder and its round stream. Windows do not pass
    posteriors as priors to later windows. Pass ``detector_rounds`` to
    ``compile()``.

    Parameters
    ----------
    window : int
        Detector rounds visible to each window (at least 1).
    commit : int, optional
        Rounds committed per step (``1 <= commit <= window``). Defaults to
        ``max(1, window // 2)``.
    rounds : int, optional
        Total detector rounds. Defaults to one plus the largest round label.
    chunk_shots : int, optional
        Maximum shots per outer chunk. ``None`` uses the window decoder's
        default.
    """

    window: int
    commit: int | None = None
    rounds: int | None = None
    chunk_shots: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "window", _integer(self.window, "window", minimum=1))
        object.__setattr__(self, "commit", _window_commit(self.window, self.commit))
        if self.commit > self.window:
            raise ValueError("commit must not exceed window")
        if self.rounds is not None:
            object.__setattr__(self, "rounds", _integer(self.rounds, "rounds", minimum=1))
        if self.chunk_shots is not None:
            object.__setattr__(self, "chunk_shots", _integer(self.chunk_shots, "chunk_shots", minimum=1))


@dataclass(frozen=True, kw_only=True)
class RepairOptions:
    """Configure terminal repair after BP across all plan families.

    Parameters
    ----------
    method : {'lsd', 'osd', 'none'}, default 'lsd'
        Order-0 LSD (``'lsd'``), order-0 OSD (``'osd'``), or ``'none'`` for no
        repair. Sector passing keeps ``RepairOptions('none')``, whereas other
        families normalise ``'none'`` to ``repair=None``.
    bits_per_step : int
        Frontier bits added per LSD-0 cluster growth step (default ``1``).
        Values other than ``1`` require ``method='lsd'``.
    refinement : int
        Number of nullspace vectors an LSD cluster keeps for refinement after
        LSD-0 (default ``0``, which runs only LSD-0). Allowed values are ``[0,
        1024]``, or ``[0, 4096]`` for CPU sector passing. Positive values
        require ``method='lsd'`` and affect decoded results. Public decoder
        classes use the same keyword name.
    llr_history : {'final', 'round_minimum'}, optional
        Select which BP posteriors an unsolved shot passes to order-0 repair.
        ``'final'`` passes the posteriors from the last BP iteration (or the
        last iteration of each pass in sector passing). ``'round_minimum'``
        passes each bit's signed minimum posterior across all completed
        iterations (or across the pass in sector passing), so a bit that BP
        strongly flipped at any iteration arrives at repair as a likely error.
        Supported for ``'bp'`` and whole-matrix ``'vibe'`` at every precision on
        the CPU and CUDA (including windows), for CPU sector passing, and for
        CUDA sector passing on supported path configurations. When omitted, the
        default is ``'round_minimum'`` for floating-point ``'bp'`` with
        ``MinSum`` or ``ProductSum``, for integer ``'bp'``, and for whole-matrix
        ``'vibe'`` unless ``failure_aggregate='combined'`` with more than two
        members. Elsewhere, including sector passing, the default is
        ``'final'``. The compiled plan's repair record reports the value that
        runs.

    Notes
    -----
    For ``'bp'`` and whole-matrix ``'vibe'``, repair solves once over all
    columns of the matrix. For sector passing, it solves the compact matrix of
    each unsatisfied sector and lifts the result.

    Construction validates each field's value. ``DecodingPlan.validate`` (called
    by ``compile`` before allocating native decoders) checks whether a native
    decoder supports the first stage, problem and repair method, and raises
    ``ValueError`` naming the first stage and missing capability if not.
    """

    method: RepairMethod = field(default="lsd", kw_only=False)
    #: Private hook (``_fallback='full'``): the full-matrix comparator with the same method after an
    #: unresolved sector route (LSD/OSD, CPU).
    _fallback: RepairFallback = "none"
    bits_per_step: int = 1
    #: Private hook (``_candidate_tie_shift=``): the LSD-0 equal-key rank shift.
    _candidate_tie_shift: int = 0
    llr_history: str | None = None
    refinement: int = 0

    def __post_init__(self) -> None:
        from . import repair as _repair
        if self.method not in _repair.METHODS:
            raise ValueError(f"repair method must be one of {_repair.METHODS}")
        if self._fallback not in _repair.FALLBACKS:
            raise ValueError(f"repair fallback must be one of {_repair.FALLBACKS}")
        if self.llr_history is not None:
            object.__setattr__(self, "llr_history", _repair.normalise_llr_history(self.llr_history))
        object.__setattr__(self, "bits_per_step", _integer(self.bits_per_step, "bits_per_step", minimum=1))
        object.__setattr__(self, "_candidate_tie_shift",
                           _integer(self._candidate_tie_shift, "candidate_tie_shift"))
        object.__setattr__(self, "refinement", _integer(self.refinement, "refinement", minimum=0))
        if self.method == "none":
            defaults = dict(_fallback="none", bits_per_step=1, _candidate_tie_shift=0, llr_history=None,
                            refinement=0)
            if any(getattr(self, key) != value for key, value in defaults.items()):
                raise ValueError("repair method 'none' takes no other repair fields")


def _resolve_repair(family: str, options: dict[str, Any],
                    repair: RepairOptions | None) -> tuple[str, RepairOptions | None]:
    """Normalise ``(family, repair)`` at plan construction, mutating ``options``.

    Sector passing moves ``options['llr_history']`` and
    ``options['refinement']`` into ``repair``, while OSD-0 repair keeps
    ``options['refinement']`` in ``options``. Any other repair key in
    ``options`` raises ``ValueError``, including on ``'lsd'`` and ``'osd'``
    plans (``'osd'`` also rejects LSD-0 keys other than ``refinement``).
    """
    from . import repair as _repair
    stage_family = family
    none = repair is not None and repair.method == "none"
    if family in ("lsd", "osd"):
        # The direct order-zero solvers have no repair stage and no order
        # keyword; the OSD solver has no LSD options either, its own
        # refinement count aside.
        spelled = set(_repair.RESERVED_OPTION_KEYS)
        if family == "osd":
            spelled |= set(_repair.LSD_OPTION_KEYS) - {"refinement"}
        refused = sorted(set(options) & spelled)
        if refused:
            raise ValueError(f"options {refused} are not accepted by the direct order-zero "
                             f"{family!r} solver, which has no repair stage")
        return stage_family, None if none else repair
    if stage_family == "sector" and "llr_history" in options:
        # A sector recipe's history (recommended._sector_options) is its terminal repair's: it moves into
        # RepairOptions, which may name it as well only with the same value.
        history = _repair.normalise_llr_history(options.pop("llr_history"))
        repair = RepairOptions("lsd") if repair is None else repair
        if repair.llr_history is not None and repair.llr_history != history:
            raise ValueError(f"options['llr_history'] = {history!r} conflicts with RepairOptions(llr_history="
                             f"{repair.llr_history!r}): a sector-route plan takes one history")
        repair = replace(repair, llr_history=history)
    if stage_family == "sector" and "refinement" in options:
        # A sector recipe's refinement (recommended._sector_options) is its terminal LSD-0 repair's too, moved
        # the same way.
        count = options.pop("refinement")
        repair = RepairOptions("lsd") if repair is None else repair
        if repair.refinement and repair.refinement != count:
            raise ValueError(f"options['refinement'] = {count!r} conflicts with RepairOptions(refinement="
                             f"{repair.refinement!r}): a sector-route plan takes one count")
        repair = replace(repair, refinement=count)
    repair_keys = set(_repair.RESERVED_OPTION_KEYS + _repair.LSD_OPTION_KEYS)
    if repair is not None and repair.method == "osd":
        repair_keys.discard("refinement")  # OSD-0's count: the inner class's keyword, not the LSD-0 field
    reserved = sorted(set(options) & repair_keys)
    if reserved:
        raise ValueError(f"options {reserved} spell repair; use DecodingPlan(repair=...)")
    if stage_family == "sector" and repair is None:
        # The sector route's default terminal stage, made explicit (which paths it repairs follows selection).
        repair = RepairOptions("lsd")
    if stage_family != "sector" and repair is not None and repair.method == "none":
        repair = None
    return stage_family, repair


def _inference_keys(table: Mapping[str, Any]) -> set[str]:
    """Return non-field ``DecodingPlan.options`` keys restricted by ``table``."""
    return {name for row in table.values() for name, keyword in row.keywords.items()
            if keyword.scope == "inference" and not keyword.field}


def _acceptors(table: Mapping[str, Any], key: str, scope: str = "execution") -> str:
    """Format plan families accepting *key* in *scope*, with any limits."""
    names = []
    for row in table.values():
        keyword = row.keywords.get(key)
        if keyword is None or keyword.scope != scope or keyword.field:
            continue
        limits = [] if len(keyword.devices) == 2 else list(keyword.devices)
        if keyword.precisions:
            limits.append("/".join(keyword.precisions))
        names.append(f"{_owner_word(row.family)} ({'; '.join(limits)})" if limits else _owner_word(row.family))
    return ", ".join(names) or "none"


# Each constructor documents itself with its class docstring (one source).
ExecutionProfile.__init__.__doc__ = ExecutionProfile.__doc__
WindowOptions.__init__.__doc__ = WindowOptions.__doc__
RepairOptions.__init__.__doc__ = RepairOptions.__doc__
