"""The sector-passing decoder that ``ldpc.Vibe`` and the BP classes build on a sector model."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import os
import sys
import warnings
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .. import _core
from .._decoders.integer_formats import _TOTAL_BITS, checked_count, whole_number
from .._decoders.plan_options import PlanPrecision
from .._decoders.update import Updatable
from .keywords import (_CUDA_OPTIONS, _PATH_LISTS, _PUBLIC_REPAIRS, _SECTOR_PRIVATE, _VISIT_KEYS,
                       _check_execution_options, _native_keywords, _path_numerics, _path_readback,
                       _private_spelling, _private_values, _recipe_defaults, _refuse_named_keywords, _sector_words,
                       _vector)
from .model import SectorModel
from .partition import _partition_readback

#: Route byte -> name, in the native enumeration order.
SECTOR_ROUTES: tuple[str, ...] = (
    "zero_syndrome",
    "threshold",
    "lift",
    "sector_repair",
    "full_fallback",
    "unresolved",
)
_UNRESOLVED_ROUTE = SECTOR_ROUTES.index("unresolved")

#: Integer messages that end at this many LLR or fewer cut strong beliefs off: a joint repair would compare poor corrections.
_NO_JOINT_REPAIR_RANGE = 32


#: The unrefined-sector warnings raised in this process, by sector set: each once.
_UNREFINED_WARNED: set[tuple[int, ...]] = set()


def _unrefined_note(sectors: tuple[int, ...]) -> str:
    """The sentence a CUDA owner that runs ``sectors`` at order 0 under a positive refinement warns once a process and
    publishes as ``explain()['refinement_note']``."""
    names = " and ".join(str(s) for s in sectors)
    return (f"refinement runs at order 0 on sector {names}: its compact matrix is past every CUDA kernel that runs the "
            f"refinement (at most 22,528 checks, no more checks than columns); the CPU refines it. "
            f"counters['lsd_refine_unrefined'] counts the solves.")


def _note_worker_processes() -> None:
    """In a process that ``multiprocessing`` started, a Sinter worker among them, count the workers beside it, which share
    the L3 cache: a one-thread batch there picks its tiles and lanes for its part (``runtime::worker_l3_bytes``). Where
    the system does not list its parent's children, they count as a full set, one a core."""
    process = sys.modules.get("multiprocessing.process")
    if process is None or process.parent_process() is None:
        return
    threads, workers, children = f"/proc/{os.getppid()}/task", os.cpu_count() or 1, set()
    with contextlib.suppress(OSError):  # each thread of the parent lists the children it started
        for thread in os.listdir(threads):
            with contextlib.suppress(OSError), open(f"{threads}/{thread}/children") as listed:
                children.update(listed.read().split())
    if str(os.getpid()) in children:  # spawned workers have the parent's resource tracker beside them
        workers = len(children) - ("--multiprocessing-fork" in sys.orig_argv)
    _core._set_worker_processes(workers)


def _warn_unrefined_sectors(sectors: tuple[int, ...]) -> None:
    """Warn ``RefinementWarning`` the first time this process builds a CUDA owner that runs ``sectors`` at order
    0 under a positive refinement, because no CUDA refine instance holds their compact matrices; every such owner
    states it in ``explain()['refinement_note']``."""
    from ..recommended import RefinementWarning

    key = tuple(sectors)
    if key not in _UNREFINED_WARNED:
        _UNREFINED_WARNED.add(key)
        warnings.warn(_unrefined_note(key), RefinementWarning, stacklevel=3)


# ---------------------------------------------------------------------------
# the decoder
# ---------------------------------------------------------------------------
_PRECISIONS = {"f32": "_SectorDecoderF32", "f64": "_SectorDecoderF64",
               "i16": "_SectorDecoderF32", "i8": "_SectorDecoderF32"}


class _SectorDecoder(Updatable):
    """The decoder ``ldpc.Vibe`` returns for a problem in two sectors.

    Build it with :class:`ldpc.Vibe`, whose docstring describes the keywords
    it takes and their defaults. Each path runs belief propagation (BP) on one
    sector at a time and hands its result to the other sector
    (``docs/sector_passing.md``). ``Vibe`` chooses the settings below, and
    ``explain()['options']`` holds the values in use.

    Parameters
    ----------
    direction : {'logical_support', 'alternate', 'sector_0_first', 'sector_1_first'}, optional
        The sector a path starts on. By default the passes end on the sector
        that decides the observables, and start on sector 0 where neither
        does alone; ``'logical_support'`` by name refuses that case. With
        ``'alternate'`` odd paths start on sector 1.
    local_check_interval : int, default=1
        Check the syndrome of the sector after this many BP iterations each,
        and end the pass once it is satisfied. 0 runs every pass in full. It
        must not exceed the longest pass.
    stop_at_first_valid : bool
        End a path at its first valid answer. False lets later passes find a
        likelier one. Must be False with ``passes=2``.
    path_refill : bool, default=False
        CPU only: after each path, regroup the unsolved shots of a batch. It
        needs ``stop_at_first_valid_path=True`` and error probabilities of at
        most 1/2. A single shot runs as without it.
    interface_rule : str or sequence of {'exact', 'minsum'}, default='exact'
        How the beliefs of one sector become messages for the other: with the
        exact formula or with min-sum. A word also sets the rule that ranks
        the answers. A list, one per path, keeps the exact ranking on floating
        point paths and uses more GPU memory.
    warm : bool, default=True
        Keep the messages of a sector from its last pass when a path returns
        to it. False is refused with ``passes=2``.
    min_sum_offset : float, default=0.0
        Subtracted from the size of min-sum messages; at least 0.
    min_sum_clamp : float, default=0.0
        Largest size of min-sum messages; 0 sets no limit.
    llr_cap : float, default=30.0
        Largest size of a log-likelihood ratio (LLR) in a sector. Integer
        messages between the sectors become float32 above 60.
    intervisit_repair : {'off', 'every_visit'}, default='off'
        When to repair: at the end of a path, and before a
        ``'hard_reweight'`` pass the sector it reads (``'off'``), or after
        every pass that leaves its sector unsolved (``'every_visit'``). The
        repaired answer competes like any other and changes no BP message.
        With several paths ``'every_visit'`` needs
        ``stop_at_first_valid_path=False``.
    failure_aggregate : {'both', 'first_two', 'combined'}, default='both'
        What is repaired where ``stop_at_first_valid_path=True`` and no path
        of several solves the shot: the mean of the first two paths' beliefs
        (``'first_two'``), a sum over all paths (``'combined'``), or each of
        these, keeping the likelier answer (``'both'``). Elsewhere every path
        is repaired on its own and only the default is accepted; on the CPU a
        shot that no path solves is then also repaired from the beliefs of
        each path after its first two passes.
    node_lane_mode : {'off', 'force'}, optional
        CUDA only: update the rows of a group in parallel within each path.
        The results are the same. Chosen from the paths and the size of the
        sectors where neither it nor ``cooperative_threads`` is given.
    cooperative_threads : {32, 64, 128}, optional
        CUDA only: the GPU threads that work on one path. Omitted, chosen from
        the paths and the size of the sectors, and larger for a few shots.
        ``explain(shots)['cooperative_threads']`` holds the number in use.
    repair_workspace_budget_bytes : int, optional
        CUDA only: the GPU memory for the repair of each sector. Omitted, a
        quarter of a named ``memory_budget``, else of the card, and at least
        512 MiB. A budget too small for one repair is refused; a smaller one
        can cost speed and changes no result.
    use_cuda_graph : bool, default=True
        CUDA only: replay each call as a recorded graph.

    Warns
    -----
    ldpc.PathOversubscriptionWarning
        One shot has more paths than can run at once: the cores that this
        process may use, or what the GPU holds. The paths then run in turns,
        with the same result. Raised at construction, once per configuration;
        ``explain()['path_capacity']`` holds the numbers.
    ldpc.QuantizationWarning
        Integer messages, once per outcome and process.

    Notes
    -----
    Four paths that exchange beliefs and four that exchange solved faults::

        ldpc.Vibe(model, ensemble_size=8, min_sum_normalization=0.875,
                   prior_policy=['feedback', 'hard_reweight'] * 4)

    ``axes`` and ``prior_policy`` take their words in any case, with or
    without underscores (``axes='Vertical'``, ``prior_policy='HardReweight'``).

    A decoder runs one call at a time. On the CPU a decode call from a second
    thread waits, and on CUDA it raises ``CUDA decoder is already in use``: give
    each thread its own decoder. They can share one :class:`SectorModel`.
    """

    _model: SectorModel

    def _prepare(self, model: SectorModel, *, precision: str | Sequence[str] | None = None,
                 fractional_bits: int | Literal["auto"] | Sequence[int] | None = None,
                 cooperative_threads: int | None = None, **options: Any) -> tuple[Any, dict[str, Any]]:
        if not isinstance(model, SectorModel):
            raise TypeError("model must be a ldpc.sector.SectorModel")
        _refuse_named_keywords(options)
        options.update(_recipe_defaults({**options, "precision": precision, "fractional_bits": fractional_bits}))
        if _vector(precision):
            stores = list(precision)
            if not stores or any(not isinstance(x, str) or x not in _PRECISIONS for x in stores):
                raise ValueError(f"SectorDecoder: precision takes one of {list(_PRECISIONS)} for each path; got {stores}")
            if "f64" in stores and any(x != "f64" for x in stores):
                raise ValueError("precision='f64' requires f64 on every path")
            precision = "f64" if stores[0] == "f64" else "f32"
            options["path_message_precisions"] = ["float" if x.startswith("f") else x for x in stores]
            if fractional_bits is not None and not _vector(fractional_bits):
                if isinstance(fractional_bits, str):
                    raise ValueError("name fractional_bits per path for a list of precisions")
                fractional_bits = [0 if x.startswith("f") else fractional_bits for x in stores]
        if _vector(fractional_bits):
            stores = options.get("path_message_precisions") or itertools.repeat(precision or "f32")
            for count, store in zip(fractional_bits, stores):
                if store != "float":
                    checked_count("SectorDecoder", count, store, "sector")
            options["path_message_frac_bits"] = fractional_bits
            fractional_bits = None
        if precision is not None and precision not in _PRECISIONS:
            raise ValueError(f"SectorDecoder: precision must be one of {list(_PRECISIONS)}; got {precision!r}")
        if not isinstance(options.get("layered", False), bool):
            raise ValueError(f"SectorDecoder: layered must be True, False or None (auto); got {options['layered']!r}")
        if "refinement" in options:
            # The count and its bound in Vibe's words (ValueError), ahead of any native owner's own check (the store's
            # trial build included); CUDA keeps the bound of every other route.
            from .._decoders.ensemble_checks import REFINEMENT_MAX, SECTOR_REFINEMENT_MAX, refinement
            cuda = isinstance(options.get("backend"), str) and options["backend"].lower() == "cuda"
            refinement("SectorDecoder", "lsd", options["refinement"], REFINEMENT_MAX if cuda else SECTOR_REFINEMENT_MAX,
                       "on CUDA" if cuda else None)
        named_precision, named_fraction = precision, fractional_bits
        self._precision_note = None
        if precision is None:
            precision, options, self._precision_note = self._default_store(
                model, fractional_bits, cooperative_threads, options)
        from .._decoders.keywords import private_spellings
        private_spellings("SectorDecoder", options, _SECTOR_PRIVATE)
        _private_values(options)
        for key, native in _PATH_LISTS.items():
            if _vector(options.get(key)):
                options[native] = options.pop(key)
        if "axes" in options:
            options["axis"] = options.pop("axes")
        with _native_keywords():
            options = _sector_words(_path_numerics(options))
        # Integer feedback paths share one interface table. Its rule follows
        # those paths even if a hard path with its own exact rule comes first.
        rules = options.get("path_interface_rules", ())
        policies = options.get("path_prior_policies", ())
        stores = options.get("path_message_precisions", ())
        for i, rule in enumerate(rules):
            policy = policies[i] if i < len(policies) else options.get("prior_policy", "feedback")
            store = stores[i] if i < len(stores) else precision
            if policy == "feedback" and store in ("i8", "i16"):
                options["interface_rule"] = rule
                break
        requested_options = _path_numerics(options)
        if "axis" in requested_options:
            requested_options["axes"] = requested_options.pop("axis")
        if "repair" in requested_options:  # the record holds the caller's word, the native owner its own
            requested_options["repair"] = _PUBLIC_REPAIRS.get(requested_options["repair"], requested_options["repair"])
        if self._precision_note:
            requested_options.pop("path_message_precisions", None)  # Omit the inferred default from the request.
        if "layered_colouring" in options:
            from .._decoders.resolve import _colouring_spec
            options["layered_colouring"] = _colouring_spec(options["layered_colouring"])
        _check_execution_options(options, options.get("backend"), cooperative_threads)
        self._model = model
        self._precision = precision
        self._options = requested_options
        # The record holds what the caller named: the precision and the fraction as given ('auto' stays 'auto').
        if named_precision is not None:
            self._options["precision"] = named_precision
        if named_fraction is not None:
            self._options["fractional_bits"] = named_fraction
        if cooperative_threads is not None:
            self._options["cooperative_threads"] = cooperative_threads
        _path_readback(self._options, precision)
        if "message_precision" in options or "message_frac_bits" in options:
            raise ValueError("use precision and fractional_bits for local message storage")
        options = dict(options)
        self._quantization_case = None
        if precision in ("i8", "i16"):
            from .._decoders import headroom as _headroom
            cuda = options.get("backend") == "cuda"
            case, problem = self._quantization_context(
                model, precision, {**options, "message_precision": precision},
                cuda=cuda, dtype="float32")
            requested, auto = fractional_bits, None
            if isinstance(fractional_bits, str) and fractional_bits == "auto":
                # A CUDA local store holds the CPU's format and codes (the shared native record),
                # so 'auto' resolves by the CPU rule on the owner's CPU keywords.
                rule = self._quantization_context(
                    model, precision, {key: value for key, value in options.items()
                                       if key not in _CUDA_OPTIONS and key != "backend"}
                    | {"message_precision": precision},
                    cuda=False, dtype="float32") if cuda else (case, problem)
                fractional_bits, auto = _headroom.resolve_count(fractional_bits, *rule)
            elif fractional_bits is None:
                fractional_bits = case.default
            self._quantization_case = (case, problem, requested, auto)
            options.update(message_precision=precision, message_frac_bits=checked_count(
                "SectorDecoder", fractional_bits, precision, "sector"))
        elif fractional_bits is not None:
            checked_count("SectorDecoder", fractional_bits, precision, "sector")
        self._fractional_bits = fractional_bits
        if options.get("backend") == "cuda":
            native_name = "_SectorDecoderCudaF64" if precision == "f64" else "_SectorDecoderCuda"
            if not hasattr(_core, native_name):
                raise ValueError("this build does not include native CUDA sector decoding; build with LDPC_ENABLE_CUDA=ON")
            native_class = getattr(_core, native_name)
            options = dict(options)
            options.pop("backend")
            # An omitted chunk is the device's (0), resolved at construction.
            options.setdefault("chunk_shots", 0)
            if cooperative_threads is not None:
                options["cooperative_threads"] = cooperative_threads
        else:
            native_class = getattr(_core, _PRECISIONS[precision])
        formats = zip(options.get("path_message_precisions") or itertools.repeat(precision),
                      options.get("path_message_frac_bits") or [options.get("message_frac_bits", 0)])
        if hasattr(native_class, "joint_repair") and any(
                store in _TOTAL_BITS and 2 ** (_TOTAL_BITS[store] - 1 - count) <= _NO_JOINT_REPAIR_RANGE
                for store, count in formats):
            options.setdefault("joint_repair", False)
        return native_class, options

    @classmethod
    def _default_store(cls, model: SectorModel, fractional_bits: Any, cooperative_threads: int | None,
                       options: dict[str, Any]) -> tuple[str, dict[str, Any], str | None]:
        """The local store of an owner that names no ``precision``.

        On the CPU a soft path runs int16 and a hard path float: an all-soft
        cohort takes ``'i16'``, a mixed one ``'f32'`` with
        ``precision`` setting its soft paths to ``'i16'``. An
        owner with the round-minimum history (``llr_history='round_minimum'``)
        keeps float local state on every path unless it names a store. Every
        other owner, and one whose options refuse integer state, runs
        ``'f32'``. Returns the precision, the options and the reason, which
        ``explain()`` reads back as ``precision_default``.
        """
        if fractional_bits is not None or options.get("path_message_precisions"):
            return "f32", options, None  # the storage is named: those keywords decide
        if options.get("backend") == "cuda":
            return "f32", options, "float: CUDA soft paths keep float local state"
        try:
            numerics = dict(options)
            if "_prior_policy" in numerics:  # the private spelling names the policy as well
                numerics["prior_policy"] = numerics.pop("_prior_policy")
            if _vector(numerics.get("prior_policy")):
                numerics["path_prior_policies"] = numerics.pop("prior_policy")
            words = _sector_words(_path_numerics(numerics))
        except (ValueError, TypeError):
            return "f32", options, None  # the ordinary preparation refuses it in its own sentence
        if words.get("llr_history") == "round_minimum":
            return "f32", options, "float: the round-minimum history keeps float local state unless a store is named"
        scalar = str(words.get("prior_policy", "feedback"))
        policies = words.get("path_prior_policies") or []
        soft = [policy != "hard_reweight" for policy in policies] or [scalar != "hard_reweight"]
        if not any(soft):
            return "f32", options, "float: hard paths run float local state"
        trial = dict(options)
        precision = "i16"
        reason = "i16: CPU soft paths default to int16 local state"
        if not all(soft):
            precision = "f32"
            reason = "i16 on soft paths, float on hard paths: the CPU default of a mixed cohort"
            trial["path_message_precisions"] = ["i16" if path else "float" for path in soft]
        try:
            check = dict(trial)
            paths = check.pop("path_message_precisions", None)
            store = precision if paths is None else ["f32" if x == "float" else x for x in paths]
            cls._validate_preparation(model, precision=store, cooperative_threads=cooperative_threads, **check)
        except (ValueError, RuntimeError, TypeError) as refusal:
            return "f32", options, f"float: these options refuse integer state ({refusal})"
        return precision, trial, reason

    def __init__(self, model: SectorModel, *, precision: PlanPrecision | Sequence[PlanPrecision] | None = None,
                 fractional_bits: int | Literal["auto"] | Sequence[int] | None = None,
                 cooperative_threads: int | None = None, **options: Any):
        native_class, prepared = self._prepare(model, precision=precision, fractional_bits=fractional_bits,
                                               cooperative_threads=cooperative_threads, **options)
        with _native_keywords():
            self._native = native_class(model.native, **prepared)
        _note_worker_processes()
        # A CUDA owner whose refinement cannot run on a sector's compact matrix runs that sector at order 0, its
        # solves counted (counters['lsd_refine_unrefined']): warned here, once a process.
        unrefined = getattr(self._native, "_unrefined_sectors", ())
        if unrefined:
            _warn_unrefined_sectors(unrefined)
        # What decode and batch_decode return: the predictions when the model has observables.
        self._observed = model.observable_count > 0
        self._logical_calls_only = options.get("backend") == "cuda" and self._native.options["proof"] == "logical_sector"
        self._bind_rows()
        # One shot's paths against the units that can run them at once: warned here, once a configuration.
        from .._runtime import path_capacity as _path_capacity
        _path_capacity.emit(_path_capacity.record_of(self), owner="Vibe")
        if prepared.get("proof") == "logical_sector" and prepared.get("window_proof_model") is not None:
            self._options.pop("window_proof_model", None)
        if self._precision_note:
            # The default store is the library's choice, so nothing warns about it; explain() reads it.
            from .._decoders import quantization as _quantization
            with _quantization.suppressed():
                self._classify_store(model, options, prepared)
        else:
            self._classify_store(model, options, prepared)

    def _classify_store(self, model: SectorModel, options: Mapping[str, Any], prepared: Mapping[str, Any]) -> None:
        """Classify the constructed owner's integer stores and emit their outcomes."""
        precision = self._precision
        if prepared.get("proof") == "logical_sector" and prepared.get("window_proof_model") is not None:
            # Construction validates the proof. Retained reports read the fully lowered numerical options.
            prepared = {key: value for key, value in prepared.items()
                        if key not in ("proof", "window_proof_model")}
            if self._quantization_case is not None:
                case, problem, requested, auto = self._quantization_case
                self._quantization_case = (case, None if problem is None else problem._reporting_copy(), requested, auto)
        record = self._native.quantization
        resolved = self._native.options

        def capped(case: Any) -> Any:
            # The local messages' bound, independent of the count: llr_cap, or a smaller clamp.
            bounds = (float(resolved["llr_cap"]), float(resolved["min_sum_clamp"]))
            return dataclasses.replace(case, cap=min(value for value in bounds if value > 0))

        if record is not None and options.get("backend") == "cuda" and (
                resolved["interface_rule"] == "minsum" or resolved["exact_math"] == "lane"):
            # The CUDA MinSum and exact-lane routes publish the CPU's bytes, so they take the CPU
            # classification; the 'double' route stays unmodelled.
            requested, auto = self._quantization_case[2:] if self._quantization_case is not None else (None, None)
            self._quantization_case = (*self._quantization_context(
                model, str(record["precision"]), {key: value for key, value in prepared.items()
                                                  if key not in _CUDA_OPTIONS},
                cuda=False, dtype="float64" if precision == "f64" else "float32"), requested, auto)
        if record is None:
            # A mixed per-path cohort publishes no store record: classify each
            # distinct integer path store it runs.
            self._quantization_case = None
            from .._decoders import quantization as _quantization
            for key, path_record in {(r["precision"], r["fractional_bits"]): r
                                     for r in self._native.path_quantization if r is not None}.items():
                case, problem = self._quantization_context(
                    model, str(key[0]), prepared, cuda=options.get("backend") == "cuda",
                    dtype="float64" if precision == "f64" else "float32")
                _quantization.emit_for_owner(self, capped(case), problem=problem, label="Sector passing",
                                             native_record=path_record)
        elif self._quantization_case is None or self._quantization_case[0].precision != record["precision"]:
            # Every path overrides the store ``precision`` names with one
            # format: classify the format that runs.
            self._quantization_case = (*self._quantization_context(
                model, str(record["precision"]), prepared, cuda=options.get("backend") == "cuda",
                dtype="float64" if precision == "f64" else "float32"), None, None)
        if self._quantization_case is not None:
            from .._decoders import quantization as _quantization
            case, problem, requested, auto = self._quantization_case
            _quantization.emit_for_owner(self, capped(case), problem=problem, requested=requested,
                                         auto=auto, label="Sector passing")
            self._quantization_case = None

    @staticmethod
    def _quantization_context(model: SectorModel, precision: str, keywords: Mapping[str, Any], *,
                              cuda: bool, dtype: str) -> tuple[Any, Any]:
        """The warning case and problem of an owner whose local store runs ``precision``.

        ``keywords`` are the native owner's keywords. The case carries the
        native sector band row's default (6/1 for i16/i8). A CUDA case
        is unmodelled and holds no problem; a CUDA owner that publishes the
        CPU's bytes takes the CPU case once built, and 'auto' resolves on the
        CPU case before it is built.
        """
        from .._decoders import headroom as _headroom
        case = _headroom.band_case(
            "SectorDecoder", "sector", precision, kind=_headroom.SECTOR_LOCAL,
            offset=float(keywords.get("min_sum_offset", 0.0)),
            normalization=float(keywords.get("min_sum_normalization", 1.0)),
            forced="cuda" if cuda else None)
        return case, None if cuda else _headroom._SectorProblem(model, keywords, dtype=dtype)

    @classmethod
    def _validate_preparation(cls, model: SectorModel, **options: Any) -> None:
        # Reuse the exact wrapper and native constructor parsers. This temporary
        # Python configuration holds no native owner or decoding workspace.
        config = cls.__new__(cls)
        native_class, prepared = config._prepare(model, **options)
        with _native_keywords():
            native_class._validate(model.native, **prepared)

    __init__.__doc__ = __doc__

    @property
    def model(self) -> SectorModel:
        """The problem that the decoder solves, split into two sectors.

        ``update_llrs`` gives each column of a circuit or a detector error model the probability
        ``p = 1 / (1 + exp(llr))``. A column that stands for the complement of a fault gives that parent ``1 - p``;
        every other named parent takes ``p``, as do all parents of a ``SectorModel``. The other parents keep their
        probabilities. A decoder built on this model can have ratios that differ in the last digit, which can decide a
        tie.
        """
        if self._model_behind:
            self._model, self._model_behind = self._model._with_priors_of(self._compiled_model()), False
        return self._model

    def _compiled_model(self) -> Any:
        """The compiled decoder's own model, whose priors ``update_llrs`` changes in place."""
        return self._native.model

    def _llr_writer(self, built: bool = False) -> Any:
        return getattr(self._native, "update_llrs", None)

    @property
    def precision(self) -> str:
        """Number format of the BP messages, such as ``'i16'``."""
        return self._precision

    @property
    def fractional_bits(self) -> int | None:
        """Fractional bits of integer messages; None for floating point."""
        return self._fractional_bits

    @property
    def quantization(self) -> dict[str, Any] | None:
        """The integer format in use; None for floating point.

        ``fractional_bits`` is the number in use, and ``'sectors'`` holds one
        record per sector.
        """
        record: dict[str, Any] | None = self._native.quantization
        return record

    @property
    def path_quantization(self) -> tuple[dict[str, Any] | None, ...]:
        """The integer format of each path, as a tuple.

        Each entry is a record like :attr:`quantization`, or None for a path
        in floating point.
        """
        return tuple(self._native.path_quantization)

    @property
    def ensemble_size(self) -> int:
        """Number of paths."""
        return int(self._native.options["ensemble_size"])

    @property
    def refinement(self) -> int:
        """How many groups of faults a cluster of the repair may swap."""
        return int(self._native.options["refinement"])

    def configuration(self) -> dict[str, Any]:
        """The JSON-ready keywords ``Vibe`` built this decoder with; ``Vibe.from_configuration`` rebuilds it."""
        from .._decoders.records import _configuration

        return _configuration(self)

    @property
    def _public_options(self) -> dict[str, Any]:
        """Resolved public keywords with only the selected BP budget.

        ``pass_plan(path)`` gives limits in pass order and totals in
        sector order. Paths with different visit plans report their
        own count, direction and limits there.

        A marked owner's pass plan certifies its proof scope and consumes the
        enclosing model at construction, so these options do not rebuild it.
        An automatic CUDA chunk reads back 0 and resolves again;
        ``explain(shots)['head.chunk_shots']`` reads the chunk in force. A
        private hook, and a keyword holding a private value, read back under
        their underscore spelling.
        """
        options = _private_spelling(self._resolved_options())
        axis = options.pop("axis")
        options["axes"] = axis
        _path_readback(options, self.precision)
        if isinstance(options.get("_layered_colouring"), _core.SerialEnsembleColouring):
            options["_layered_colouring"] = options["_layered_colouring"].name
        return options

    def _resolved_options(self) -> dict[str, Any]:
        """The resolved keywords under their native names."""
        resolved = dict(self._native.options)
        if resolved.get("path_visit_options"):
            for key in _VISIT_KEYS:
                resolved.pop(key)
        elif not resolved["iterations_per_pass"]:
            resolved["iterations_per_pass"] = self.pass_plan()["iterations_per_pass"]
        resolved.pop("iterations_per_sector")
        resolved.pop("message_precision")
        resolved.pop("message_frac_bits")
        resolved.pop("exact_math")  # no keyword: explain()['numerical_policy'] reads the form that runs
        resolved.pop("commit_votes", None)  # the window owner names the columns they are about
        resolved.pop("vote_lead", None)  # Vibe's own, on a whole record
        if resolved.get("backend") != "cuda":
            resolved.pop("node_lane_mode")  # a CUDA execution lever
        resolved.update(precision=self.precision, fractional_bits=self.fractional_bits)
        if "repair" in resolved:  # the native spelling read back in the constructor's words
            resolved["repair"] = _PUBLIC_REPAIRS.get(resolved["repair"], resolved["repair"])
        if resolved.get("backend") == "cuda" and not self._options.get("chunk_shots"):
            resolved["chunk_shots"] = 0
        return resolved

    def explain(self, shots: int = 0, entry_point: str = "batch", num_threads: int = 0) -> dict[str, Any]:
        """Describe what a call would run, without decoding.

        Parameters
        ----------
        shots : int, default=0
            Shots of the call; 0 describes the decoder alone.
        entry_point : {'batch', 'single', 'device'}, default='batch'
            ``batch_decode``, ``decode`` (needs ``shots=1``) or a batch that is already on the GPU.
        num_threads : int, default=0
            Threads of the call.

        Returns
        -------
        dict
            ``route`` names the method, ``partition`` how the detectors were split, and ``options`` every keyword
            with the value in use. ``effective_executor`` and ``lane_width`` name the CPU instructions and the shots
            they decode side by side, ``path_capacity`` how many paths run at once and ``quantization`` the integer
            format. ``print(decoder.explain()['description'])`` gives a summary to read. The other keys are for debugging.
        """
        # The route follows the call's shape and the explicit execution options.
        # ``shots`` prices full and partial chunks without allocating device work.
        # ``entry_point`` selects ``batch``, ``single`` (requires one shot), or
        # CUDA ``device`` preparation. Outer graph replay owns the runtime record
        # for a borrowed device entry; inner host counters cannot observe replay.
        # Runtime work, including repairs, remains in ``counters``.
        # ``quantization`` is the native quantisation record (``None`` for
        # floating point). ``repair`` names the terminal repair the selection
        # resolves: ``'every_path'`` (cost selection, and ``correction_limit``),
        # ``'rows: <rows>, <norm>'`` (first-valid selection over several paths)
        # or ``'none'`` (``'rows: first_two'`` reads no norm).
        # ``axes`` (present only when the keyword is given) lists one axis
        # per path; ``path_sector_axes`` (present only for ``_explicit_axes``)
        # lists one axis per (path, sector) pair, path-major: path ``k``'s two
        # sectors at ``2k`` and ``2k + 1``. ``partition`` reads back the split of
        # the model's detectors: its ``schema`` and each schema's outcome
        # (``evidence``), as ``model.partition`` holds them, and ``route`` is
        # ``'sector passing'``.
        # ``refinement_note`` (present only on a
        # CUDA owner that runs a sector at order 0 under a positive refinement,
        # its compact matrix past every CUDA kernel that refines) is the sentence
        # the owner's construction warns once a process.
        shots = whole_number(shots)
        if shots is None or shots < 0:
            raise ValueError("shots must be a non-negative integer")
        from .._decoders.plan_options import _num_threads

        result = dict(self._native.execution_descriptor(shots, entry_point))
        result["options"] = self._public_options
        result["kernel_name"] = self.kernel_name
        result["zero_syndrome_shortcut"] = not self.model.census["negative_llr_parents"]
        result["num_threads"] = _num_threads(num_threads)
        if "path_axes" in result:
            result["axes"] = result.pop("path_axes")
        result["precision"] = self.precision
        _path_readback(result["numerical_policy"], self.precision)
        result["precision_default"] = self._precision_note
        result["fractional_bits"] = self.fractional_bits
        result["quantization"] = self.quantization
        result["repair"] = self._native.repair_form
        result["partition"] = _partition_readback(self._model.partition)
        from .._decoders.records import SECTOR_PASSING_ROUTE

        result["route"] = SECTOR_PASSING_ROUTE
        result["scope"] = "prepared execution for requested shape; runtime counters are separate"
        result["task_count_scope"] = ("paths admitted for the shots on the device; achieved work and "
                                      "occupancy are not counted"
                                      if self._public_options.get("backend") == "cuda" else
                                      "paths admitted for the shots; CPU launches, lanes and worker tasks "
                                      "are not counted")
        unrefined = tuple(getattr(self._native, "_unrefined_sectors", ()))
        if unrefined:
            result["refinement_note"] = _unrefined_note(unrefined)
        result["description"] = self._description(result)
        return result

    def _description(self, execution: dict[str, Any]) -> str:
        """The exchange rules this decoder applies between the two sectors.

        Every value is read back from the native decoder's resolved options,
        so the description cannot drift from what runs.
        """
        o = self._resolved_options()
        lines = [
            f"SectorDecoder precision={self._precision} kernel={self.kernel_name} lanes={self.lane_width}" +
            (f" ({self._precision_note})" if self._precision_note else ""),
            f"  executor={execution['effective_executor']}",
            (f"  paths {o['ensemble_size']} (explicit local orders/axes and per-path visit budgets; " if "explicit_orders" in o else
             f"  paths {o['ensemble_size']} "
             f"({'no order: every check reads the posteriors at its iteration start' if o['axis'] == 'flooding' else 'paired colour-block orders, each odd path reversing its even partner' if o['layered'] else 'path 0 identity order then seeded unit permutations'}; "
             f"{o['axis']} axis, seed {o['seed']}; ") +
            ("per-path direction" if "path_visit_options" in o else f"direction {o['direction']}") +
            f"), stop at first valid path: {o['stop_at_first_valid_path']}" +
            (f", complete-round limit K={o['correction_limit']}: stop at the earliest checkpoint by which K paths "
             "converged" if o["correction_limit"] else "") +
            (f", early end: {votes} paths whose proofs commit the same"
             if (votes := self._native.options.get("commit_votes")) else "") +
            (f", early end: {lead} more paths prove the logicals of the best proof than do not"
             if (lead := self._native.options.get("vote_lead")) else ""),
            ("  fixed_marginals: every visit uses the original group marginal; no publication is consumed"
             if o["prior_policy"] == "fixed_marginals" else
             f"  cycle 0: initial both marginals; each sector's prior is the {o['interface_rule']} "
             "XOR-aggregate of its groups' parent LLRs; neither sector sees the other's cycle-0 output"),
        ]
        lines.append(f"  local storage {o['precision']}, fractional bits {o['fractional_bits']}; "
                     f"CPU path refill {o['path_refill']}")
        for name, native in _PATH_LISTS.items():
            if o.get(native):
                lines.append(f"  {name}: {self._public_options[name]}")
        if "path_visit_options" in o:
            plans = [self.pass_plan(i) for i in range(o["ensemble_size"])]
            for path, plan in enumerate(plans):
                lines.append(f"  path {path}: sectors {plan['sectors']}, BP iterations per pass "
                             f"{plan['iterations_per_pass']}, source generations {plan['source_generation']}")
        else:
            plans = [self.pass_plan()]
            sequence = "-".join(str(s) for s in plans[0]["sectors"])
            lines.append(f"  {o['passes']} planned passes {sequence}, "
                         f"BP iterations per pass {plans[0]['iterations_per_pass']}")
        policies = set(o.get("path_prior_policies") or [o["prior_policy"]])
        revisits = any(len(plan["sectors"]) > 2 for plan in plans)
        if o["prior_policy"] == "fixed_marginals":
            lines.append("  no cross-sector feedback")
        elif not revisits:
            lines.append("  two independent marginal passes on every path")
        else:
            if "feedback" in policies:
                lines.append("  after the first pair, soft paths use the opposite sector's latest publication")
            if "hard_reweight" in policies:
                lines.append("  after the first pair, hard paths reweight from a certified opposite-sector row "
                             "when available. An auxiliary repair can supply that row")
        if revisits:
            lines.append("  local messages " + ("retained between visits" if o["warm"] else "restarted each visit"))
        exact = self._native.options["exact_math"]  # the resolved form; not a keyword, so not in options
        if o["interface_rule"] == "minsum":
            lines.append(f"  exact_math={exact}: the minsum interface forms no exact factor")
        else:
            factor = "aggregate and extrinsic"
            if exact == "lane":
                arithmetic = ("in float across the kernel's lanes (the cycle-0 polynomial phi, "
                              "float prefix/suffix sums; changes inference)")
            elif o.get("backend") == "cuda":
                arithmetic = "in CUDA double arithmetic"
            elif o["llr_cap"] > 60:
                arithmetic = "by the direct double boxplus (llr_cap above 60)"
            else:
                arithmetic = "in double through libm, one lane at a time"
            lines.append(f"  exact_math={exact}: consuming visits evaluate the exact {factor} {arithmetic}")
        interval = o["local_check_interval"]
        checks = f"local check interval {interval} BP iterations" if interval else "full BP budget"
        lines.append(f"  {o.get('axis', 'per-path axis')} min-sum, {checks}, LLR cap {o['llr_cap']}")
        lines.append(
            "  candidates after the first pair and each later checkpoint: thresholded parent beliefs (a tie prefers 0), and locally valid hard "
            "decisions lifted through the spanning forest; a syndrome proof certifies the whole original parent "
            "model, while under proof='logical_sector' a candidate may instead certify the selected logical "
            "sector and its projection; "
            "selection by configuration cost"
            + ("" if getattr(self._native, "joint_repair", False) else " (the repairs of a shot no path's BP proved: under "
               "proof='logical_sector' by the priors and the other sector's beliefs)")
            + ", then content, then earliest path/cycle"
            + (f"; a path stops with a proof after at least {o['min_feedback_visits']} consuming visits"
               if o["stop_at_first_valid"] else "; a first proof alone does not end the path")
        )
        terminal = []
        solver = {"lsd": "LSD-0", "osd": "OSD-0"}
        if o.get("intervisit_repair", "off") != "off":
            lines.append(
                f"  intervisit {solver[o['repair']]}: {o['intervisit_repair']}; solve failed local states only, "
                + "successful solves reach checkpoint lifts only, publications stay extrinsic"
                + ", retain BP messages separately"
            )
        form = self._native.repair_form
        if form == "every_path":
            terminal.append(
                f"sector {solver[o['repair']]} repair of every path whose BP proves nothing, from that path's "
                "state (at most one solve per unsatisfied sector, then the common lift and the original proof), "
                "the repaired candidate competing on cost"
            )
        elif form != "none":
            terminal.append(
                f"sector {solver[o['repair']]} repair of a shot no path proved from the {form}; each row one solve "
                "per unsatisfied sector, then the lift from the paths' majority thresholds and the original proof"
            )
        else:
            terminal.append("no sector repair")
        if o.get("repair_prior_residual"):
            terminal[-1] += ("; each dequantised local posterior regains its prior's quantisation residual "
                             "before the solver orders columns")
        if getattr(self._native, "joint_repair", False):
            terminal.append("a joint repair of both sectors where the paths end with solutions that flip different observables: "
                            "two passes from each of up to eight solutions, exchanges of a few faults, the likeliest correction" +
                            (" (none inside a window)" if o.get("backend") == "cuda" else ""))
        if o.get("refinement", 0):
            terminal.append(f"each LSD-0 solve refined over {o['refinement']} witnesses a cluster")
        if (o.get("bits_per_step", 1), o.get("candidate_tie_shift", 0)) != (1, 0):
            terminal.append(f"LSD-0 options bits_per_step={o['bits_per_step']}, "
                            f"candidate_tie_shift={o['candidate_tie_shift']}")
        if o["fallback"] in ("full_lsd", "full_osd"):
            terminal.append(
                f"then the explicitly requested full-matrix {'LSD-0' if o['fallback'] == 'full_lsd' else 'OSD-0'} "
                "fallback from the combined beliefs"
            )
        else:
            terminal.append("no full-matrix fallback")
        lines.append("  terminal: " + "; ".join(terminal) + "; otherwise the shot is unresolved")
        if o.get("proof") == "logical_sector":
            lines.append(f"  proof logical_sector: a proof of sector {self.pass_plan()['inferred_sector']}'s rows "
                         "alone also counts after whole-syndrome proofs. Candidate repairs solve only that sector. "
                         + ("This route supports logical predictions only" if self._logical_calls_only else
                            "A correction takes the other sector from the same path"))
        zero = "answered as f = 0 without BP" if not self.model.census["negative_llr_parents"] else \
            "not short-cut (some parents have a negative LLR): it competes on cost like any syndrome"
        lines.append(f"  the all-zero (shifted) syndrome is {zero}")
        return "\n".join(lines)

    @property
    def lane_width(self) -> int:
        """Number of shots that a batch decodes side by side in one CPU thread."""
        return int(self._native.lane_width)

    @property
    def kernel_name(self) -> str:
        """CPU instructions of a batch, or the name of the CUDA kernel."""
        return str(self._native.kernel_name)

    @property
    def counters(self) -> dict[str, Any]:
        """Work of the last call, as a dict of counts.

        ``passes_run`` counts the passes and ``active_lane_iterations`` the BP iterations over all shots and paths,
        ``sector_repairs`` the repairs, of which a shot can need several. ``path_capacity`` tells how many paths ran at
        once. The other keys are for debugging; ``details.converged`` tells which shots were solved.

        On several threads a shot that ends early starts more or fewer paths from one call to the next, so the counts
        can differ between equal calls. The results do not, except with ``member_cutoff='arrival'``.
        """
        # ``path_capacity`` (under ``'execution'`` on CUDA) reports ``paths``,
        # ``requested``, ``available``, ``rounds``, ``unit`` and
        # ``task_threads``. The available
        # workers or device tasks run one shot's paths concurrently. This is
        # one for serial execution and zero if no path ran. For the configured
        # capacity see ``explain()['path_capacity']``.
        #
        # CPU ``sector_repairs`` counts local solver calls, including
        # ``auxiliary_repairs`` for hard reweighting. A shot can need
        # several calls. Use ``details.converged`` for the final proof.
        #
        # CPU ``passes_run`` sums actual sector visits across shots and
        # paths. ``active_lane_iterations`` counts BP iterations for each
        # active lane. ``iterations_executed`` counts tile iterations, so a
        # SIMD tile with several active shots contributes one per update.
        #
        # On CPU, ``iterations_executed`` and ``local_edge_iterations`` include exact
        # reuse of independent sector visits. Subtract ``reused_iterations`` and
        # ``reused_edge_iterations``, respectively, for the work the kernels ran.
        # A batch on several threads can reuse a few visits more or fewer from
        # one call to the next.
        #
        # ``team_narrowing`` appears only when the CPU repair pool limits the
        # team. It gives the ``requested`` and ``admitted`` worker counts,
        # ``slot_bytes`` per clone, ``budget_bytes`` and the ``reason``.
        return dict(self._native.counters)

    @property
    def converged(self) -> bool:
        """Whether the last single shot was solved, by BP or by the repair."""
        return bool(self.last_result["valid"])

    @property
    def last_result(self) -> dict[str, Any]:
        """The record of the last single shot, with its route and whether it was solved."""
        return dict(self._native.last_result)

    @property
    def workspace_bytes(self) -> int:
        """Working memory of the decoder in bytes.

        On the CPU this is the memory of one batch worker, on the GPU the
        device and staging memory with that of the repairs. The model is not
        counted.
        """
        return int(self._native.workspace_bytes)

    @property
    def memory_budget(self) -> str | int | float | None:
        """The ``memory_budget`` the decoder was built with; None on the CPU."""
        return getattr(self._native, "memory_budget", None)

    @property
    def device_bytes_held(self) -> int:
        """GPU memory held now for work, in bytes, with that of the repairs (0 on the CPU)."""
        return int(getattr(self._native, "device_workspace_bytes", 0))

    def trim(self) -> None:
        """Free the GPU memory and the transfer memory that the decoder holds for its work.

        The model stays on the GPU. The next call takes new memory, and an
        automatic chunk is sized again to what is free then. Without this call
        the decoder keeps its memory.

        Raises
        ------
        ValueError
            On the CPU.
        RuntimeError
            While the decoder belongs to a window or an open stream.
        """
        if not hasattr(self._native, "trim"):
            raise ValueError("trim() releases CUDA storage; this decoder runs on the CPU")
        self._native.trim()

    @property
    def worker_cap(self) -> int:
        """CPU threads that the process could run at once when the decoder was built."""
        return int(self._native.worker_cap)

    @property
    def terminal_pool_size(self) -> int:
        """Number of repairs that can run beside the first one."""
        return int(self._native.terminal_pool_size)

    @property
    def terminal_slot_byte_ceiling(self) -> int:
        """Most bytes that each repair counted in ``terminal_pool_size`` keeps."""
        return int(self._native.terminal_slot_byte_ceiling)

    def path_order(self, path: int, sector: int) -> np.ndarray:
        """Return the update order of a path in a sector: its checks, or its columns on the vertical schedule."""
        return np.asarray(self._native.path_order(path, sector))

    def pass_plan(self, path: int = 0) -> dict[str, Any]:
        """The passes of a path: the sector and the BP limit of each.

        Parameters
        ----------
        path : int, default=0
            The path whose plan to read.

        Returns
        -------
        dict
            ``sectors`` and ``iterations_per_pass`` give the sector and the
            most BP iterations of each pass, and ``iterations_per_sector``
            the sums for sectors 0 and 1. ``marginal`` marks the passes that
            start from the problem's own priors, ``initial`` the first pass on
            each sector and ``can_stop`` the passes after which the path may
            end. ``inferred_sector`` is the one sector that decides the
            observables, negative where there is none. The other keys are for
            debugging.
        """
        return dict(self._native.pass_plan(path))

    def _reset_call_witness(self) -> None:
        """Clear the last-call counters of a call rejected before the native entry, which clears them itself."""
        reset = getattr(self._native, "_reset_call_witness", None)
        if reset is not None:
            reset()

    def _refuse_correction(self) -> None:
        """Raise on CUDA where the decoder solves the observables' sector alone, which leaves no correction to return."""
        if self._logical_calls_only:
            from .._decoders.problems import NO_CORRECTION
            self._reset_call_witness()
            raise ValueError(NO_CORRECTION)

    def _bind_rows(self) -> None:
        """The native entries of one shot."""
        self._correction_row: Callable[[Any, int], NDArray[np.uint8]] = getattr(self._native, "decode", None)
        self._row: Callable[[Any, int], NDArray[np.uint8]] = (
            self._native.decode_logical if self._observed else self._correction_row)

    def decode(self, syndrome: Any, *, num_threads: int = 0) -> NDArray[np.uint8]:
        """Decode one shot.

        Parameters
        ----------
        syndrome : array_like of uint8, shape (detectors,)
            0 or 1 for each detector.
        num_threads : int, default=0
            CPU threads. 0 uses up to one per path, within ``OMP_NUM_THREADS`` and the cores that this process may
            use, 1 runs the paths in turn, and at least twice the number of paths also splits single passes. The
            result is the same, except with ``member_cutoff='arrival'``. CUDA ignores it.

        Returns
        -------
        ndarray of uint8, shape (observables,) or (faults,)
            The observable flips, or the correction where the problem has no observables. ``converged`` tells
            whether the shot was solved.
        """
        return self._row(syndrome, num_threads)

    def decode_correction(self, syndrome: Any, *, num_threads: int = 0) -> NDArray[np.uint8]:
        """Decode one shot and return its correction, also where the problem has observables.

        Where it converged it explains every detector and flips what the other calls predict. On CUDA the default decoder
        solves only what decides the flips and refuses; build it with ``proof='syndrome'`` there.

        Parameters
        ----------
        syndrome : array_like of uint8, shape (detectors,)
            0 or 1 for each detector.
        num_threads : int, default=0
            CPU threads, as in :meth:`decode`.

        Returns
        -------
        ndarray of uint8, shape (faults,)
            1 for each fault of the correction.
        """
        self._refuse_correction()
        return self._correction_row(syndrome, num_threads)

    def _batch_pair(self, syndromes: Any, num_threads: int, logical: bool, bit_packed: bool = False
                    ) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
        """The rows of one native batch call and each shot's route code."""
        rows: tuple[NDArray[np.uint8], NDArray[np.uint8]]
        rows = self._native.batch_decode(syndromes, num_threads, logical, bit_packed)
        return rows

    def _batch(self, syndromes: Any, num_threads: int, logical: bool, details: bool, bit_packed: bool = False) -> Any:
        if not (isinstance(details, bool) and isinstance(bit_packed, bool)):
            self._reset_call_witness()
            raise TypeError(f"{'bit_packed' if isinstance(details, bool) else 'details'} must be a bool")
        if not logical:
            self._refuse_correction()
        rows, routes = self._batch_pair(syndromes, num_threads, logical, bit_packed)
        if not details:
            return rows
        return rows, _core.BatchDetails(route=routes, converged=(routes != _UNRESOLVED_ROUTE))

    def batch_decode(self, syndromes: Any, *, num_threads: int = 0, details: bool = False,
                     bit_packed: bool = False) -> Any:
        """Decode many shots.

        Parameters
        ----------
        syndromes : array_like of uint8, shape (shots, detectors)
            One syndrome per row.
        num_threads : int, default=0
            CPU threads. 0 chooses them from the batch, within ``OMP_NUM_THREADS`` and the cores that this process
            may use: a small one runs shot by shot with the paths side by side, a larger one shares the shots between
            the threads. From two shots on, a larger count that is named stays within ``OMP_NUM_THREADS`` too. The
            result is the same, except with ``member_cutoff='arrival'``. CUDA ignores it.
        details : bool, default=False
            Also return which shots were solved.
        bit_packed : bool, default=False
            Take and return rows of eight bits a byte, the first one lowest, as Stim's
            ``sample(..., bit_packed=True)`` gives them: ``uint8`` syndromes of shape
            ``(shots, ceil(detectors / 8))``.

        Returns
        -------
        rows : ndarray of uint8, shape (shots, observables) or (shots, faults)
            The observable flips, or the corrections where the problem has no observables. With ``bit_packed=True`` a
            row of n values has ``ceil(n / 8)`` bytes.
        details : BatchDetails
            Only with ``details=True``. ``converged`` is True for each solved shot. ``route`` holds an index into
            ``ldpc.sector.SECTOR_ROUTES``, the step that solved the shot. The other fields are None.
        """
        return self._batch(syndromes, num_threads, self._observed, details, bit_packed)

    def batch_decode_correction(self, syndromes: Any, *, num_threads: int = 0, details: bool = False) -> Any:
        """Decode many shots and return their corrections, also where the problem has observables.

        Where it converged it explains every detector and flips what the other calls predict. On CUDA the default decoder
        solves only what decides the flips and refuses; build it with ``proof='syndrome'`` there.

        Parameters
        ----------
        syndromes : array_like of uint8, shape (shots, detectors)
            One syndrome per row.
        num_threads : int, default=0
            CPU threads, as in :meth:`batch_decode`.
        details : bool, default=False
            Also return which shots were solved, as in :meth:`batch_decode`.

        Returns
        -------
        corrections : ndarray of uint8, shape (shots, faults)
            1 for each fault of a correction.
        details : BatchDetails
            Only with ``details=True``.
        """
        return self._batch(syndromes, num_threads, False, details)


_SectorDecoder.__module__ = "ldpc.sector"
