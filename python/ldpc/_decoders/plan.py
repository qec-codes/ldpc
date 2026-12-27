"""Check options and build a whole-matrix, sector-passing or windowed decoder from a plan.

``DecodingPlan`` holds the options that affect the decoded result (method, repair, precision and window).
``ExecutionProfile`` holds the options that only affect execution (backend and thread count).
``DecodingPlan.compile`` builds a decoder from both for one problem. ``ldpc.Vibe`` and the other public classes build
windowed decoders through this private module.

The native decoder controls every loop, thread budget and kernel choice. Nothing here runs during decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from types import MappingProxyType
from typing import Any, Mapping, cast, get_args

import numpy as np

from .plan_decoder import ComposedDecoder
from .plan_options import (_CENTRAL_FAMILIES, _CUDA_WINDOW_INNER_CHUNK, _FAMILIES, _PLAN_FAMILIES, _ROUTE_KEYS,
                           ExecutionProfile, PlanPrecision, RepairOptions, WindowOptions, _acceptors, _freeze,
                           _inference_keys, _native_options, _options, _owner_table, _owner_word, _resolve_repair,
                           _resolved_backend, _vibe_stage)
from .repair import cuda_integer_history_refusal


def _profile(execution: Any) -> ExecutionProfile:
    """Return ``execution``, or the default profile."""
    if execution is None:
        return ExecutionProfile()
    if not isinstance(execution, ExecutionProfile):
        raise TypeError("execution must be an ExecutionProfile")
    return execution


@dataclass(frozen=True)
class DecodingPlan:
    """Store immutable decoding options.

    Parameters
    ----------
    family : str
        Decoder family: ``'bp'``, ``'vibe'``, ``'osd'`` or ``'lsd'``. ``'vibe'``
        selects the schedule ensemble (:class:`ldpc.Vibe`), where
        ``options['method']`` selects sector passing with ``'sector_passing'``
        or the whole-matrix ensemble when omitted or ``'full'``.
        ``DecodingPlan('bp', repair=RepairOptions('lsd'))`` selects BP with
        whole-matrix LSD-0 repair, and ``'bp'`` without ``repair`` runs BP
        without repair.
    precision : {'f32', 'f64', 'i16', 'i8'}, optional
        Message precision. Defaults to ``'f32'``, except in sector passing,
        where an omitted value stays ``None`` on the plan and is chosen by the
        sector-passing decoder (on the CPU, soft paths use int16 and hard paths
        use float). The compiled plan records the chosen precision. ``'i16'``
        and ``'i8'`` apply to ``'bp'`` and ``'vibe'``. ``'lsd'`` and ``'osd'``
        accept ``'f32'`` and ``'f64'``, and ``validate`` rejects other values.
    options : mapping, default {}
        Constructor keywords for the native decoder, plus ``'method'`` when
        ``family='vibe'``.
    window : WindowOptions, optional
        Configure sliding windows over detector rounds.
    repair : RepairOptions, optional
        Configure terminal repair after BP.

    Notes
    -----
    ``family`` (and ``options['method']`` for ``'vibe'``) selects one native
    decoder. In sector passing, that decoder runs all passes of each path.
    ``options`` uses the native constructor's keyword names. Decoding choices
    such as precision, schedules, layering, pass and iteration limits, path or
    member counts and cutoff, stopping rules, proof and repair all belong on
    ``DecodingPlan``. ``options['proof'] = 'logical_sector'`` requires a problem
    with observables. With a window or on CUDA, the compiled decoder supports
    only logical predictions, so ``decode_correction`` and
    ``batch_decode_correction`` raise ``ValueError``. A sector-passing window
    accepts ``proof='logical_sector'`` and passes ``publish_corrections=False``
    to its stream.

    When ``layered`` is omitted, ``compile`` resolves it. CUDA uses layered
    updates wherever the decoder supports them, CPU whole-matrix decoders default to ``False``, and
    sector passing records ``True``. Explicit ``layered`` or ``layers`` values
    are preserved. Uncompiled whole-matrix plans keep only the options that were
    given, so copies preserve an omitted ``layered``, and the compiled plan
    records the value that ran. Explicit ``members`` define their own update
    orders. The native constructors validate which option combinations are
    supported.

    Terminal repair is always represented by ``repair`` (:class:`RepairOptions`)
    so equivalent plans compare equal and share one form in Sinter recipes. A
    BP-plus-repair decoder is represented by its first stage with
    ``RepairOptions(method)``. In sector passing, omitting ``repair`` defaults
    to ``RepairOptions('lsd')``, while ``RepairOptions('none')`` disables
    repair (cost selection and ``correction_limit`` repair every unconverged
    path, whereas first-valid selection repairs shots where no path converged
    using the ``failure_aggregate`` posteriors). Repair keys in ``options``
    (``repair``, ``fallback``, ``osd_order`` and the LSD-0 options) raise
    ``ValueError``, with two exceptions. Sector passing moves
    ``options['llr_history']`` and ``options['refinement']`` into ``repair``
    (raising ``ValueError`` if ``repair`` sets a different value), so a window's
    sector-passing recipe can be passed in ``options`` beside
    ``method='sector_passing'``. A plan with OSD-0 repair keeps
    ``options['refinement']`` in ``options``.

    ``options['fractional_bits']`` sets the fixed-point fraction width across
    all plans: an integer ``>= 0`` (booleans are rejected), ``'auto'``, or
    omitted or ``None`` for the decoder's default. It remains in ``options`` for
    recipes and configuration records, and ``compile`` maps it to each native
    decoder's keyword. ``'auto'`` is opt-in. Each decoder (and each inner
    decoder of a window) resolves it on its problem from calibrated headroom
    rules. A CUDA decoder uses its CPU counterpart's rule, except a CUDA
    ensemble with mixed axes (unsupported on the CPU), which keeps its defaults.
    ``validate`` checks explicit counts against the decoder's allowed range and
    rejects ``fractional_bits`` with floating-point precisions or on ``'lsd'``
    and ``'osd'``. ``ComposedDecoder`` reports the resolved format. Compiling an
    integer plan emits at most one ``ldpc.QuantizationWarning`` listing any
    distinct outcomes of its decoders not yet reported in this process.
    """

    family: str
    # ``None`` only on the sector route: ``__post_init__`` sets every other route's (``'f32'`` when omitted),
    # so the call sites that serve those routes read it through ``cast(str, ...)``.
    precision: PlanPrecision | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    window: WindowOptions | None = None
    repair: RepairOptions | None = None

    def __post_init__(self) -> None:
        if self.family not in _PLAN_FAMILIES:
            raise ValueError(f"family must be one of {_PLAN_FAMILIES}")
        if self.family != "vibe" and isinstance(self.options, Mapping) and _ROUTE_KEYS & set(self.options):
            raise ValueError(f"options {sorted(_ROUTE_KEYS & set(self.options))} choose the route of "
                             f"DecodingPlan('vibe'), not of family {self.family!r}")
        # The stage one this plan runs: the family itself, or the route a 'vibe' plan's options choose.
        object.__setattr__(self, "_stage", _vibe_stage(self.options) if self.family == "vibe" else self.family)
        if self._stage == "sector" and isinstance(self.options, Mapping) and "precision" in self.options:
            # A sector recipe names its precision: it is the plan's precision field.
            named = self.options["precision"]
            if self.precision is not None and self.precision != named:
                raise ValueError(f"options['precision'] = {named!r} conflicts with DecodingPlan(precision="
                                 f"{self.precision!r}): a sector-route plan takes one precision")
            object.__setattr__(self, "precision", named)
            object.__setattr__(self, "options", {key: value for key, value in self.options.items()
                                                 if key != "precision"})
        if self.precision is None and self._stage != "sector":
            object.__setattr__(self, "precision", "f32")
        if self._stage == "sector" and isinstance(self.precision, (list, tuple, np.ndarray)):
            object.__setattr__(self, "precision", tuple(self.precision))
        elif self.precision is not None and self.precision not in get_args(PlanPrecision):
            raise ValueError("precision must be f32, f64, i8 or i16")
        if self.window is not None and not isinstance(self.window, WindowOptions):
            raise TypeError("window must be WindowOptions or None")
        if self.repair is not None and not isinstance(self.repair, RepairOptions):
            raise TypeError("repair must be RepairOptions or None")
        options = dict(_options(self.options, execution=False))
        if isinstance(options.get("proof"), str):
            # The proof is the sector's word in any case and with or without underscores, as the sector decoder
            # reads it; the plan keeps that word, so every reader of its proof compares one spelling.
            from .resolve import enum_member
            from .._sector.keywords import _WORDS
            try:
                options["proof"] = enum_member(_WORDS["proof"], options["proof"], "proof").value
            except ValueError:
                pass  # a word naming no proof reaches the owner, which refuses it in its own sentence
        if "fractional_bits" in options and not (self._stage == "sector" and isinstance(options["fractional_bits"], tuple)):
            from . import integer_formats as _integer_formats
            _integer_formats.checked_option("DecodingPlan", options["fractional_bits"])
        _, repair = _resolve_repair(self._stage, options, self.repair)
        object.__setattr__(self, "repair", repair)
        if self._stage == "sector":
            # The recipe records its defaults, so a saved recipe reads back the method it ran.
            from .._sector.keywords import _recipe_defaults
            options.update(_recipe_defaults(options))
        else:
            if options.get("members") is not None:
                if set(options) & {"layered", "layers", "seed", "axes", "ensemble_size", "schedule"}:
                    from .. import _core
                    raise ValueError(_core._EXPLICIT_MEMBERS_REFUSAL)
            else:
                if options.get("layered", False) is None:
                    raise ValueError("plan layered must be explicit True or False")
                # A BP or ensemble plan's omitted order stays omitted: compile()
                # answers it per problem, so copying a plan's options copies the omission.
                if options.get("layers") is not None or self._stage not in ("lsd", "osd", "bp", "ensemble_bp"):
                    options.setdefault("layered", options.get("layers") is not None)
        object.__setattr__(self, "options", _freeze(options))

    @property
    def _named_precision(self) -> str:
        """Return the precision name for admission checks, defaulting to float."""
        if isinstance(self.precision, tuple):
            return "f64" if "f64" in self.precision else "f32"
        return self.precision or "f32"

    def validate(self, execution: ExecutionProfile | None = None, *,
                 problem: Any = None) -> dict[str, Any]:
        """Check the plan against an execution profile before allocating native decoders.

        ``execution.backend`` is resolved once through the native backend
        registry. ``'auto'`` selects the best available CPU backend. A named CPU
        backend sets an upper limit and raises the same ``ValueError`` across
        all families if the host CPU or process cap cannot provide it. Next, the
        repair admission table runs, and ``execution.backend`` and
        ``execution.options`` are checked against the native decoder table entry
        for the target decoder.

        Parameters
        ----------
        execution : ExecutionProfile, optional
            Execution profile to validate against. Defaults to
            ``ExecutionProfile()``.
        problem : PCM-like, SectorModel or str, optional
            Problem to compile for, or its kind (``'pcm'`` or
            ``'sector_model'``). When ``None``, only repairs unsupported for
            every problem kind on the requested backend are rejected.

        Returns
        -------
        dict
            Validation summary with ``owners`` (a one-element tuple naming the
            target key in the native decoder table), ``wrappers``
            (``('window',)`` when windowed, else ``()``), ``backend_request``,
            ``backend_resolved`` and ``_execution_policy``. For a CPU
            whole-matrix ensemble, ``_execution_policy`` is the explicit policy,
            or ``None`` where construction chooses ``ShotParallel`` or
            ``AsyncMemberCohort``.

        Raises
        ------
        ValueError
            If the backend is unavailable on this host, the requested repair has
            no native decoder (naming the first stage, problem, method and
            missing capability), or the target decoder rejects the backend
            (``'<family>: backend 'x' is not accepted (accepted by: ...)'``) or
            an execution key (``'<family>: <key> is not accepted (accepted by:
            ...)'``). Also raised if ``options['fractional_bits']`` is used with
            floating-point precision (``'fractional_bits=6 needs an integer
            precision'``), on ``'lsd'`` or ``'osd'`` (which have no fixed-point
            decoder), or outside the allowed range in
            ``ldpc._decoders.integer_formats.bands()``.

        Notes
        -----
        ``compile`` calls this first. Native constructors then validate the
        inference options.
        """
        return self._validate(execution, problem)[1]

    def _validate(self, execution: ExecutionProfile | None, problem: Any) -> tuple[Any, dict[str, Any]]:
        """Validate the plan and return ``(resolution, readback)``."""
        execution = _profile(execution)
        if (self._stage == "sector" and execution.backend == "cuda" and self.precision in ("i8", "i16")
                and self.repair is not None and self.repair.llr_history == "round_minimum"
                and (reason := cuda_integer_history_refusal(self.options))):
            raise ValueError(f"CUDA sector: precision={self.precision!r} with llr_history='round_minimum' is CPU "
                             f"only here: {reason}; omit precision")
        backend = _resolved_backend(execution.backend)
        resolution = self._resolve_repair(execution, problem)
        owners = (self._owner_family(resolution),)
        wrappers = ("window",) if self.window is not None else ()
        # A sector-route plan's window certifies the whole model's logical sector
        # (SlidingWindowDecoder._from_sector); every other window refuses the proof.
        if wrappers and self.options.get("proof") == "logical_sector" and not (
                wrappers == ("window",) and self._stage == "sector"):
            from .repair import PROOF_WRAPPER_REFUSAL
            raise ValueError(PROOF_WRAPPER_REFUSAL)
        table = _owner_table()
        label = "/".join(_owner_word(owner) for owner in owners)
        if not any(execution.backend in table[family].backends for family in owners):
            acceptors = [_owner_word(row.family) for row in table.values() if execution.backend in row.backends]
            raise ValueError(f"{label}: backend {execution.backend!r} is not accepted "
                             f"(accepted by: {', '.join(acceptors) or 'none'})")
        for wrapper in wrappers:
            if execution.backend not in table[wrapper].backends:
                raise ValueError(f"{wrapper}: backend {execution.backend!r} is not accepted")
        device = "cuda" if execution.backend == "cuda" else "cpu"
        restricted = _inference_keys(table)
        for scope, keys in (("execution", list(execution.options)),
                            ("inference", [key for key in self.options if key in restricted])):
            for key in keys:
                if not any(table[family].accepts(key, device, self._named_precision, scope)
                           for family in owners + wrappers):
                    raise ValueError(f"{label}: {key} is not accepted (accepted by: "
                                     f"{_acceptors(table, key, scope)})")
        self._check_fractional_bits(execution)
        # After the fractional-bits check, whose sentence names the missing fixed-point owner.
        if self._stage in ("lsd", "osd"):
            import ldpc
            from .construct import resolved_native_class
            resolved_native_class(getattr(ldpc, _FAMILIES[self._stage]), cast(str, self.precision))
        readback = {"owners": owners, "wrappers": wrappers,
                    "backend_request": execution.backend, "backend_resolved": backend,
                    "_execution_policy": self._execution_policy(execution)}
        return resolution, readback

    def _check_fractional_bits(self, execution: ExecutionProfile) -> None:
        """Reject ``options['fractional_bits']`` with floating-point precision,
        without a fixed-point decoder or outside the allowed range.
        """
        count = self.options.get("fractional_bits")
        if count is None or (self._stage == "sector" and isinstance(count, tuple)):
            return
        from . import integer_formats as _integer_formats
        kind = _integer_formats.owner_kind(self._stage, execution.backend)
        if kind is None and self._named_precision in _integer_formats.INTEGER_PRECISIONS:
            raise ValueError(f"fractional_bits has no fixed-point owner in family {self._stage!r}; it applies to "
                             "the 'bp' and 'vibe' families")
        named = self.precision if isinstance(self.precision, tuple) else ()
        stores = [store for store in dict.fromkeys(named) if store in _integer_formats.INTEGER_PRECISIONS]
        for precision in stores or [self._named_precision]:
            _integer_formats.checked_count("DecodingPlan", count, precision, kind or "")

    def _owner_family(self, resolution: Any) -> str:
        """Return the key in ``_owner_table()`` for the decoder this plan builds."""
        from . import repair as _repair
        return self._stage if resolution is None else _repair.native_family(self._stage, self.repair)

    def _execution_policy(self, execution: ExecutionProfile) -> str | None:
        """Return the CPU ensemble policy named in ``execution``, or ``None``."""
        if self._stage != "ensemble_bp" or execution.backend == "cuda":
            return None
        policy = execution.options.get("_execution_policy")
        return None if policy is None else str(getattr(policy, "name", policy))

    def _resolve_repair(self, execution: ExecutionProfile | None, problem: Any) -> Any:
        from . import repair as _repair
        execution = _profile(execution)
        kind = _repair.problem_kind(problem)
        if self.repair is None:
            return None
        return _repair.resolve(self._stage, kind, self.repair,
                               options={**_native_options(self.options),
                                        **execution.options},
                               precision=self._named_precision, backend=execution.backend)

    def compile(self, problem: Any, *, execution: ExecutionProfile | None = None,
                channel_probs: Any = None, channel_llrs: Any = None,
                logical_observables: Any = None,
                detector_rounds: Any = None, _owner: str = "DecodingPlan.compile") -> ComposedDecoder:
        """Build a compiled decoder for a check matrix or ``SectorModel``.

        Parameters
        ----------
        problem : PCM, binary matrix-like or SectorModel
            Problem to decode. A matrix has shape ``(check_count, bit_count)``.
            A ``SectorModel`` includes channel priors and observables.
        execution : ExecutionProfile or None, default=None
            Execution settings. ``None`` uses ``ExecutionProfile()``.
        channel_probs : float or array-like, shape (bit_count,), default=None
            Scalar or per-bit error probabilities for a matrix, checked by the
            selected decoder. Must be ``None`` for a ``SectorModel``.
        channel_llrs : array-like, shape (bit_count,), default=None
            Signed channel LLRs for a matrix decoder that accepts them. Cannot
            be used with a ``SectorModel`` or with ``channel_probs``.
        logical_observables : PCM or binary matrix-like, shape (logical_count, bit_count), default=None
            Observable matrix for a check matrix. Must be ``None`` for a
            ``SectorModel``.
        detector_rounds : sequence of int, shape (check_count,), default=None
            Detector-round label for each check. Required when the plan has
            ``WindowOptions`` and rejected otherwise. Partial windows must
            satisfy the window overlap rule.

        Returns
        -------
        ComposedDecoder
            Compiled decoder with decode methods and configuration diagnostics.

        Raises
        ------
        TypeError
            If ``execution`` is not an ``ExecutionProfile``, a sector-passing
            plan is given anything other than a ``SectorModel``, or the native
            decoder rejects a keyword or argument type.
        ValueError
            If ``proof='logical_sector'`` is used without observables, priors or
            observables are passed alongside a ``SectorModel``,
            ``detector_rounds`` is missing for a window or passed without one, a
            whole-matrix BP or ensemble plan lacks ``max_iterations``, or the
            combination of problem, options, repair, precision, backend and
            window is unsupported. Validation errors from native constructors
            are also raised.
        RuntimeError
            If native decoder setup rejects the configuration.

        Notes
        -----
        Compiling an integer plan emits at most one ``ldpc.QuantizationWarning``
        listing any distinct outcomes of its decoders (including each inner
        decoder of a window) not yet reported in this process. ``explain()`` and
        ``diagnostics`` record it under ``['quantization']['warning']``.

        A ``SectorModel`` also provides its physical priors and logical matrix
        to whole-matrix decoders. Passing replacement priors or observables is
        rejected so that every decoder of the model solves the same parent
        problem. Windowed plans require ``detector_rounds`` and probability
        priors.

        ``decode`` and ``batch_decode`` return observable predictions when the
        matrix or model has observables, and corrections otherwise.
        ``decode_correction`` and ``batch_decode_correction`` always return
        corrections.

        Whole-matrix ``'bp'`` and ``'vibe'`` plans require
        ``options['max_iterations']``. Without it, ``compile`` raises
        ``ValueError('<family>: max_iterations is required')`` before
        constructing any native decoder.
        """
        from .._runtime import path_capacity as _path_capacity
        from . import quantization as _quantization
        from . import resolve as _resolve
        plan = self._answered_for(execution)
        with _quantization.collecting() as outcomes, _path_capacity.collecting() as oversubscribed:
            compiled = plan._compile(problem, execution=execution, channel_probs=channel_probs,
                                     channel_llrs=channel_llrs,
                                     logical_observables=logical_observables,
                                     detector_rounds=detector_rounds)
        # A default store is the library's choice: it warns about nothing.
        compiled._quantization_warning = (None if compiled._precision_default
                                          else _quantization.emit(outcomes))
        # One oversubscription warning for the compile: its worst owner, named by the class door that compiled it.
        _path_capacity.emit_collected(oversubscribed, owner=_owner)
        if plan.options.get("layered") is _resolve.LAYERED_INFERRED:
            compiled._read_back_layered()
        sectors = hasattr(getattr(problem, "partition", None), "evidence")  # a ``SectorModel``: an array has a method
        if sectors:
            compiled._partition = problem.partition
        if self.window is not None:
            # What ``update_channel_probs`` compiles again; ``Vibe`` puts its own construction on the sector route.
            window = compiled._decoder
            compiled._model = problem._without_native() if sectors else None
            compiled._rebuild = partial(self.compile, execution=execution, _owner=_owner,
                                        detector_rounds=window.plan._requested["detector_rounds"],
                                        logical_observables=None if sectors else window._logical)
        return compiled

    def _answered_for(self, execution: ExecutionProfile | None) -> DecodingPlan:
        """Return this plan with backend-dependent defaults filled in.

        When ``layered`` is omitted for whole-matrix BP or an ensemble, CUDA
        sets ``LAYERED_INFERRED`` and records the chosen value after compiling.
        The CPU sets ``layered=False``, even when an axis or schedule is given.
        """
        from . import resolve as _resolve
        backend = "auto" if execution is None else execution.backend
        answers: dict[str, Any] = {}
        if (self._stage in ("bp", "ensemble_bp") and "layered" not in self.options
                and self.options.get("members") is None):
            answers["layered"] = _resolve.LAYERED_INFERRED if backend == "cuda" else False
        if not answers:
            return self
        plan = replace(self)
        object.__setattr__(plan, "options", MappingProxyType({**self.options, **answers}))
        return plan

    def _compile(self, problem: Any, *, execution: ExecutionProfile | None,
                 channel_probs: Any, channel_llrs: Any, logical_observables: Any,
                 detector_rounds: Any) -> ComposedDecoder:
        """Run :meth:`compile` inside the quantisation collector."""
        from .. import _core, sector
        from .._sector import decoder as _sector_decoder
        from . import keywords as _keywords
        from .. import window as window_module
        import ldpc

        from . import repair as _repair

        execution = _profile(execution)
        is_sector_model = isinstance(problem, sector.SectorModel)
        if is_sector_model:
            observable_count = problem.observable_count
        elif logical_observables is not None:
            logical_observables = _core._window_pcm(logical_observables)
            observable_count = logical_observables.check_count
        else:
            observable_count = 0
        # The output rule's one input: decode and batch_decode publish the observable predictions when there are some.
        observed = observable_count > 0
        if self._stage == "sector" and not is_sector_model:
            raise TypeError("the sector route (DecodingPlan('vibe', options={'method': 'sector_passing'})) requires "
                            "a SectorModel")
        if is_sector_model and any(value is not None for value in
                                   (channel_probs, channel_llrs, logical_observables)):
            raise ValueError("SectorModel supplies channel priors and logical observables")
        # Backend, admission table and owner keyword table run before any
        # native allocation.
        resolution, validation = self._validate(execution, problem)
        if not observed and self.options.get("proof") == "logical_sector":
            raise ValueError("proof='logical_sector' solves the sector of the observables: compile it on a problem with "
                             "observables")
        if (execution.backend == "cuda" and "message_bits" in self.options
                and set(validation["owners"]) <= _CENTRAL_FAMILIES):
            # The native message_bits of a central CUDA owner names its message format:
            # the compiled plan runs and explains the precision it names (and only there;
            # every other owner sees the keyword as written).
            from .construct import message_bits_precision

            def refuse(message: str) -> None:
                raise ValueError(message)
            options = dict(self.options)
            bits = options.pop("message_bits")
            precision = message_bits_precision(self._named_precision, bits, refuse)
            if precision != self._named_precision or {"f32": 0, "f64": 0, "i8": 8, "i16": 16}.get(precision) == bits:
                return replace(self, precision=precision, options=options)._compile(
                    problem, execution=execution, channel_probs=channel_probs,
                    channel_llrs=channel_llrs, logical_observables=logical_observables,
                    detector_rounds=detector_rounds)
        if self.window is None and detector_rounds is not None:
            raise ValueError("detector_rounds requires WindowOptions")
        if self.window is not None and detector_rounds is None:
            raise ValueError("window plans require explicit detector_rounds")
        detector_rounds = cast(Any, detector_rounds)  # given exactly when the plan is windowed
        runner = None
        keywords = _native_options(self.options)
        if isinstance(keywords.get("check_update"), str):  # the enum's name, any case or underscores
            members = {name.lower(): value for name, value in _core.BpCheckUpdate.__members__.items()}
            keywords["check_update"] = members.get(_repair.check_update_name(keywords), keywords["check_update"])
        keywords.update(execution.options)
        keywords.update(precision=self.precision, backend=execution.backend)
        if self._stage in _CENTRAL_FAMILIES and keywords.get("max_iterations") is None:
            raise ValueError(f"{self.family}: max_iterations is required")
        # The native constructor family of this (stage one, repair) pair.
        family = _repair.native_family(self._stage, self.repair)
        if self._stage == "sector":
            keywords.update(_repair.sector_keywords(self.repair))
            if self.window is None:
                native = _sector_decoder._SectorDecoder(cast(sector.SectorModel, problem), **keywords)
            else:
                inner_chunk_shots = keywords.pop("chunk_shots", None)
                native = window_module.SlidingWindowDecoder._from_sector(
                    problem, detector_rounds, window=self.window.window,
                    commit=self.window.commit, rounds=self.window.rounds,
                    chunk_shots=self.window.chunk_shots, inner_chunk_shots=inner_chunk_shots,
                    **keywords)
        else:
            if is_sector_model:
                from .._sector.model import original_parent_matrices
                problem, channel_probs, logical_observables = original_parent_matrices(problem)
                if not logical_observables.check_count:
                    logical_observables = None
            if resolution is not None:
                keywords.update(_repair.lsd_keywords(self.repair, resolution.llr_history))
            # An ensemble family's class is the engine the package keeps under its private name.
            constructor = getattr(ldpc, ("_" if family.startswith("ensemble") else "") + _FAMILIES[family])
            constructor = _keywords.with_hooks(constructor)
            inner_chunk = ({"chunk_shots": _CUDA_WINDOW_INNER_CHUNK}
                           if execution.backend == "cuda" and "chunk_shots" not in execution.options
                           and not family.startswith("ensemble") else {})
            if self.window is None:
                # The outer plan owns the output rule (its observables, read at
                # compile). The native window runner reads the owner's physical
                # corrections for original-matrix proof, whatever it carries.
                if channel_probs is not None:
                    keywords["channel_probs"] = channel_probs
                if channel_llrs is not None:
                    keywords["channel_llrs"] = channel_llrs
                native = constructor(problem, logical_observables=logical_observables, **keywords)
                # The identity window: the full-matrix proof and its
                # nonthrowing ordinary failure contract.
                matrix = _core._window_pcm(problem)
                geometry = window_module._SlidingWindowPlan(matrix, [0] * matrix.check_count, window=1)
                runner = window_module.SlidingWindowDecoder.__new__(window_module.SlidingWindowDecoder)
                runner._initialise(geometry, [native], logical_observables)
            else:
                if channel_llrs is not None:
                    raise ValueError("window plans require channel_probs, not channel_llrs")
                prepared = isinstance(problem, window_module._SlidingWindowPlan)  # an update keeps its windows
                geometry = problem if prepared else window_module._SlidingWindowPlan(
                    problem, detector_rounds, window=self.window.window,
                    commit=self.window.commit, rounds=self.window.rounds)
                built = {}

                def window_inner(pcm: Any, p: Any) -> Any:
                    # Windows with the same local matrix and priors share one owner.
                    key = (pcm.check_count, pcm.bit_count, tuple(pcm.csr_ptr), tuple(pcm.csr_ind), p.tobytes())
                    if key not in built:
                        built[key] = constructor(pcm, channel_probs=p,
                                                 **({} if geometry.full_window else inner_chunk),
                                                 **keywords)
                    return built[key]
                native = window_module.SlidingWindowDecoder(
                    geometry, window_inner,
                    channel_probs=channel_probs, logical_observables=logical_observables,
                    chunk_shots=self.window.chunk_shots)
                built.clear()  # the window keeps its decoders; the keys hold every local matrix a second time
        return ComposedDecoder(self, execution, native, runner, resolution=resolution, validation=validation,
                               observed=observed)


DecodingPlan.__init__.__doc__ = DecodingPlan.__doc__
