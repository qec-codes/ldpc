"""Wrap a compiled decoding plan with its decode methods and inspection helpers."""

from __future__ import annotations

import copy
from dataclasses import asdict, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping, cast

import numpy as np
from numpy.typing import NDArray

from .. import _core
from ..window import SlidingWindowDecoder, WindowStream, _integer
from .plan_options import _FAMILIES, ExecutionProfile, PlanPrecision, _flag, _num_threads
from .problems import NO_CORRECTION, refuse_shifted_update
from .records import _configuration, _EXPLAIN_ROUTE, MATRIX_ROUTES, SECTOR_PASSING_ROUTE
from .update import Updatable

if TYPE_CHECKING:
    from .plan import DecodingPlan


def _sector_path(decoder: Any, path: int, window: int | None, entry: str) -> tuple[Any, int]:
    """Return the sector-passing decoder and path index for pass inspection."""
    from .._sector.decoder import _SectorDecoder

    if isinstance(decoder, ComposedDecoder) and decoder._plan._stage == "sector":
        decoder = decoder._decoder
    elif not isinstance(decoder, _SectorDecoder):
        raise ValueError(f"{entry} is available on the sector route (method='sector_passing')")
    path = _integer(path, "path")
    if isinstance(decoder, SlidingWindowDecoder):
        if window is None:
            raise ValueError("windowed plans on the sector route require an explicit window index")
        index = _integer(window, "window")
        if index >= len(decoder._inners):
            raise ValueError("window index is out of range")
        decoder = decoder._inners[index]
    elif window is not None:
        raise ValueError("window index requires a windowed plan on the sector route")
    return decoder, path


class ComposedDecoder(Updatable):
    """Run a windowed decoder from ``ldpc.Vibe`` or another decoder class.

    Do not construct it directly. ``decode`` and ``batch_decode`` return
    observable flips when the problem has observables (a circuit, a detector
    error model or ``logical_observables=``) and corrections otherwise.
    ``decode_correction`` and ``batch_decode_correction`` always return
    corrections. Windowed and CUDA decoders with ``proof='logical_sector'``
    have no corrections and reject both methods. ``converged`` reports whether
    the last shot was solved, and ``batch_decode(..., details=True)`` reports
    which shots in a batch were solved.

    A decoder runs one call at a time. Give each thread a separate decoder.
    """

    def __init__(self, plan: DecodingPlan, execution: ExecutionProfile, decoder: Any,
                 runner: Any = None, resolution: Any = None, validation: Mapping[str, Any] | None = None,
                 observed: bool = False):
        self._precision_default = None
        if plan._stage == "sector":
            store = decoder if plan.window is None else decoder._inners[0]
            self._precision_default = store._precision_note
            if plan.precision is None:
                plan = replace(plan, precision=cast(PlanPrecision, store.precision))
        self._plan, self._execution, self._decoder = plan, execution, decoder
        if plan.window is not None and execution.num_threads > 1 and \
                getattr(decoder if runner is None else runner, "backend", None) == "cuda":
            # The window's own refusal, raised at compile before any decode.
            raise ValueError(f"num_threads={execution.num_threads} is unsupported on a CUDA window: device work "
                             "is sized by chunk_shots and cooperative_threads (pass 0 or 1)")
        # The validation readback of DecodingPlan.validate (resolved backend,
        # owner families) this owner was compiled under.
        self._validation = None if validation is None else MappingProxyType(dict(validation))
        self._runner = decoder if runner is None else runner
        self._last_routes = None
        # The fractional-bit readback is configuration state: built once, on
        # first read (see _quantization_readback). DecodingPlan.compile sets
        # the warning mirror (quantization.WarningMirror), which also holds
        # the owners' problems for the lifetime of this plan.
        self._quantization_cache: dict[str, Any] | None = None
        self._quantization_warning: Any = None
        # The split of the compiled model's detectors (``compile`` sets it on a SectorModel).
        self._partition = None
        self._route = _EXPLAIN_ROUTE.get()  # what the matrix was read from
        self._resolution = resolution
        # The output rule's input, and whether the stage solves the observables' sector alone in a window or on CUDA,
        # which leaves no correction.
        self._observed = observed
        self._logical_calls_only = (plan.options.get("proof") == "logical_sector"
                                    and (plan.window is not None or execution.backend == "cuda"))
        # Fixed at compile, read on every call: the runner's own last-call
        # reset, whether it is a CUDA identity window, and a window runner's
        # native owner, which a single-shot call reaches directly.
        native = (getattr(self._runner, "_native", None)
                  if isinstance(self._runner, SlidingWindowDecoder) else None)
        self._runner_reset = getattr(self._runner, "_reset_call_witness", None)
        self._cuda_identity_window = plan.window is None and native is not None and native.backend == "cuda"
        self._window_native = native

    def _read_back_layered(self) -> None:
        """Store the ``layered`` boolean chosen by the decoder."""
        owner = getattr(self._decoder, "_inners", (self._decoder,))[0]
        self._plan = replace(self._plan, options={**self._plan.options, "layered": bool(owner.layered)})

    def _decode_with(self, method: str, values: NDArray[np.float64]) -> None:
        if method == "update_channel_probs":
            refuse_shifted_update(self._route, values)
        super()._decode_with(method, values)

    def _matrix_columns(self) -> int:
        return int(self._decoder._matrix_columns())

    def _rebuild_matrix(self, probabilities: NDArray[np.float64]) -> ComposedDecoder:
        decoder: ComposedDecoder = self._rebuild(self._decoder.plan, channel_probs=probabilities)
        return decoder

    def _stream_open(self) -> bool:
        return self._plan.window is not None and self._decoder._stream_open()

    def _llr_writer(self, built: bool = False) -> Any:
        return self._decoder._llr_writer(built) if isinstance(self._decoder, Updatable) else None

    def pass_plan(self, path: int = 0, *, window: int | None = None) -> dict[str, Any]:
        """Return the sector and BP iteration limit of each pass of a path.

        Parameters
        ----------
        path : int, default=0
            Path index to inspect.
        window : int, optional
            Zero-based window index. Required for a windowed decoder because
            each window chooses the starting sector of its paths.

        Returns
        -------
        dict
            ``sectors`` and ``iterations_per_pass`` give the sector and maximum
            BP iterations of each pass. Other keys are for debugging.

        Raises
        ------
        ValueError
            If the decoder does not use sector passing, or if ``window`` is
            omitted on a windowed decoder.
        """
        owner, path = _sector_path(self, path, window, "pass_plan")
        result: dict[str, Any] = owner.pass_plan(path)
        return result

    def configuration(self) -> dict[str, Any]:
        """Return the keywords this decoder was built with as plain data, without the problem and its priors."""
        return _configuration(self)

    def explain(self, shots: int = 0, entry_point: str = "batch", num_threads: int = 0,
                *, correction: bool = False) -> dict[str, Any]:
        """Describe what a call would run, without decoding.

        Parameters
        ----------
        shots : int, default=0
            Number of shots in the call. ``0`` describes only the decoder.
        entry_point : {'batch', 'single'}, default='batch'
            Select ``batch_decode`` or ``decode`` (``'single'`` requires
            ``shots=1``).
        num_threads : int, default=0
            CPU threads for the call. ``0`` selects the default.
        correction : bool, default=False
            If ``True``, describe ``decode_correction`` or
            ``batch_decode_correction``.

        Returns
        -------
        dict
            ``inference`` holds the method, precision and options, and
            ``backend_resolved`` names the CPU instruction set or GPU in use.
            ``window`` describes the window span, commit size and window count
            (``None`` without windows). ``repair`` describes the terminal
            repair, and ``quantization`` describes the integer format and its
            warnings (``None`` for floating point). ``proof_scope`` is
            ``'syndrome'`` when a solved shot explains every detector and
            ``'logical_sector'`` when it explains the sector that determines
            the observables. ``partition`` describes how the detectors were
            split. ``print(decoder.explain()['description'])`` prints a readable
            summary. Other keys are for debugging.

        Raises
        ------
        ValueError
            If ``entry_point`` is unknown, ``entry_point='single'`` is used with
            ``shots != 1``, or ``correction=True`` is requested on a decoder
            that returns only predictions.
        """
        shots = _integer(shots, "shots")
        if entry_point not in ("batch", "single"):
            raise ValueError("entry_point must be batch or single")
        if entry_point == "single" and shots != 1:
            raise ValueError("single entry_point requires shots=1")
        correction = _flag(correction, "correction")
        if correction and self._logical_calls_only:
            from . import composed as _composed, repair as _repair
            raise ValueError(_composed.class_words(
                f"stage one {_repair.stage_word(self._plan._stage)}: proof='logical_sector' publishes logical calls "
                "only: decode_correction and batch_decode_correction refuse, so explain(correction=True) has no entry "
                "to price"))
        logical = self._observed and not correction
        readbacks = self._route_readbacks(shots, entry_point, logical, _num_threads(num_threads) or None)
        result = {"executor_revision": "plan-execution-v2", "shots": shots, "correction": correction,
                  "logical": logical,
                  "entry_point": entry_point,
                  "inference": {"family": self._plan.family, "precision": self._plan.precision,
                                "precision_default": self._precision_default,
                                "options": dict(self._plan.options),
                                "resolved_schedule": self._resolved_schedule(readbacks),
                                "resolved_failure_aggregate": self._resolved_failure_aggregate()},
                  "backend_request": self._execution.backend,
                  "backend_resolved": (None if self._validation is None
                                       else self._validation["backend_resolved"])}
        if self._plan._stage == "sector":
            owners = self._decoder._inners if self._plan.window is not None else (self._decoder,)
            if self._plan.window is None or self._full_window_delegates(logical):
                inner_entry = entry_point if self._plan.window is None else "batch"
                result["executors"] = tuple(owner.explain(shots, entry_point=inner_entry) for owner in owners)
                if self._plan.window is not None:
                    result["scope"] = f"full-window {'logical' if logical else 'physical'} delegation"
            else:
                cap = self._decoder.resolved_chunk_shots
                inner_entry = "device" if self._decoder.backend == "cuda" else "batch"
                full, tail = divmod(shots, cap)
                result["outer_chunks"] = {"capacity": cap, "full_chunks": full, "tail_shots": tail}
                result["executors"] = tuple(owner.explain(cap if full else tail, entry_point=inner_entry) for owner in owners)
                result["tail_executors"] = tuple(owner.explain(tail, entry_point=inner_entry) for owner in owners) if tail else ()
        else:
            result["effective_executor"] = None
            result["resolution_owner"] = type(self._decoder).__name__
            result["fallback_reason"] = "diagnostics names the route of the last call"
            if readbacks:
                # The native prepared route readback of the owner (or of each
                # window inner, in window order): the same gates dispatch
                # reads, before any decode. The first record is lifted.
                for key in ("configured_executor", "effective_executor", "effective_executor_reason",
                            "isa", "lane_width", "object_prepared", "routes"):
                    result[key] = readbacks[0][key]
                result["executors"] = readbacks
            result["native"] = self.diagnostics["native"]
            if hasattr(self._decoder, "inference_record") and hasattr(self._decoder, "execution_record"):
                result["inference_record"] = self._decoder.inference_record
                result["execution_record"] = self._decoder.execution_record(shots, logical=logical)
        result["repair"] = self._repair_readback()
        result["quantization"] = self._quantization_readback()
        result["path_capacity"] = self._path_capacity_readback()
        result["proof_scope"] = self._proof_scope()
        result["window"] = self._window_readback()
        if self._partition is not None:
            from .._sector.partition import _partition_readback

            result["partition"] = _partition_readback(self._partition)
        if self._plan._stage == "sector":
            result["route"] = SECTOR_PASSING_ROUTE
        elif self._route is not None:
            result["route"] = MATRIX_ROUTES[self._route]
        result["description"] = self._description()
        return result

    def _description(self) -> str:
        """Format a text summary of the decoder's options and setup.

        Sector-passing details come from the inner decoder's description, and
        window geometry comes from the window plan. Use ``pass_plan`` to inspect
        a path in a specific window. Counters from the last call stay in
        ``diagnostics`` and are not inferred from the profile. An integer plan
        adds a ``quantisation`` line with the format, fraction bits, source,
        ceiling and clipped priors summed across the decoders.

        Returns
        -------
        str
            Summary text, one item per line.
        """
        lines = [f"ComposedDecoder family={self._plan.family} precision={self._plan.precision}",
                 f"  requested execution: backend={self._execution.backend}, "
                 f"num_threads={self._execution.num_threads}"]
        if self._plan._stage == "sector" and self._plan.window is None:
            lines.append(self._decoder.explain()["description"])
        else:
            lines.append(f"  requested inference options: {dict(self._plan.options)}")
            if self._precision_default:
                lines.append(f"  local store: {self._precision_default}")
        if self._resolution is not None:
            resolved = self._repair_readback()["resolved"]
            lines.append(f"  terminal repair: method={resolved['method']}, owner={resolved['owner']}, "
                         f"posterior={resolved['posterior']}")
        from . import quantization as _quantization
        quantization = _quantization.describe_line(self._quantization_readback())
        if quantization is not None:
            lines.append(quantization)
        if self._plan.window is not None:
            lines.append(f"  prepared geometry: {self._decoder.plan!r}")
            if self._plan._stage == "sector":
                lines.append("  inspect a local trajectory with pass_plan(path=0, window=<index>)")
        return "\n".join(lines)

    def _proof_scope(self) -> str:
        """Return what convergence certifies, from the window runner or the plan's ``proof`` option."""
        scope = getattr(self._runner, "proof_scope", None)
        if scope is None:
            scope = self._plan.options.get("proof") or "syndrome"
        return str(scope)

    def _window_readback(self) -> dict[str, Any] | None:
        """Return window geometry, or ``None`` without windows."""
        if self._plan.window is None:
            return None
        geometry = self._decoder.plan
        return {"window": geometry.window, "commit": geometry.commit, "rounds": geometry.rounds,
                "count": geometry.window_count, "full": geometry.full_window}

    def trim(self) -> None:
        """Free temporary GPU memory held by a sector-passing decoder or window.

        The next call allocates what it needs from currently free memory.

        Raises
        ------
        ValueError
            If the decoder uses the whole matrix or runs on the CPU.
        RuntimeError
            If a stream is open on this decoder.
        """
        trim = getattr(self._decoder, "trim", None)
        if trim is None:
            raise ValueError("trim() frees GPU memory of sector passing; this decoder holds none")
        trim()

    def _path_owners(self) -> tuple[Any, ...]:
        """Return the decoder, or the distinct inner decoders of a window."""
        inners = getattr(self._decoder, "_inners", None)
        return (self._decoder,) if inners is None else tuple({id(inner): inner for inner in inners}.values())

    def _path_capacity_readback(self) -> dict[str, Any] | None:
        """Return the worst-case ``path_capacity`` record across compiled decoders.

        Reports ``paths``, ``requested``, ``available``, ``rounds`` and ``unit``
        for one shot against process or device capacity, independent of
        ``ExecutionProfile.num_threads`` (per-call records are in
        ``diagnostics``). Returns ``None`` when no decoder runs paths.
        """
        from .._runtime import path_capacity as _path_capacity
        return _path_capacity.worst(_path_capacity.record_of(owner) for owner in self._path_owners())

    def _quantization_readback(self) -> dict[str, Any] | None:
        """Return the fixed-point format record of every compiled decoder, or ``None`` for float.

        Formats are fixed at construction, so the record and any deferred
        warning summary are built once per compiled plan and rebuilt after
        ``update_llrs``. Each call returns a deep copy so edits by the caller do
        not affect later reads.
        """
        from . import integer_formats as _integer_formats, quantization as _quantization
        if self._plan.precision not in _integer_formats.INTEGER_PRECISIONS:
            return None
        if self._quantization_cache is None or self._model_behind:
            cache = _quantization.readback(
                self, precision=self._plan.precision,
                requested=self._plan.options.get("fractional_bits"))
            assert cache is not None  # an integer precision always reads back
            cache["warning"] = (
                None if self._quantization_warning is None else self._quantization_warning.record())
            self._quantization_cache = cache
        return copy.deepcopy(self._quantization_cache)

    def _full_window_delegates(self, logical: bool) -> bool:
        """Return whether a single all-round window delegates the call to its inner decoder.

        Matches ``WindowInner::proves``. Physical calls always delegate. CPU
        logical calls delegate when the inner decoder proves convergence on the
        observables: sector passing with ``proof='logical_sector'``, float BP
        checking the syndrome with ``max_iterations > 0``, or BP and ensemble
        decoders with LSD or OSD repair.
        """
        if self._plan.window is None or not self._decoder.plan.full_window:
            return False
        if not logical:
            return True
        if self._decoder.backend == "cuda":
            return False
        inner = self._decoder._inners[0]
        if self._plan._stage == "sector":
            return self._logical_calls_only
        name = type(inner).__name__
        if name in ("_BpDecoderF32", "_BpDecoderF64"):
            return (bool(inner._check_syndrome) and int(inner.max_iterations) > 0
                    and bool(inner.has_logical_observables))
        if name.startswith(("_BpLsdDecoder", "_BpOsdDecoder", "_EnsembleBpLsdDecoder", "_EnsembleBpOsdDecoder")):
            return bool(getattr(inner, "has_logical_observables", False))
        return False

    def _route_owners(self) -> tuple[Any, ...]:
        """Return the inner decoders of a window, or ``(self._decoder,)``."""
        if self._plan.window is not None:
            return tuple(self._decoder._inners)
        return (self._decoder,)

    def _route_readbacks(self, shots: int, entry_point: str, logical: bool = False,
                         num_threads: int | None = None) -> tuple[dict[str, Any], ...]:
        """Return ``explain`` records of whole-matrix decoders (empty on CUDA, which reports only options)."""
        if self._plan._stage == "sector" or entry_point not in ("batch", "single"):
            return ()
        if entry_point == "single" and shots != 1:
            return ()
        owners = self._route_owners()
        if not all(hasattr(owner, "explain") for owner in owners):
            return ()
        # A window hands each inner one chunk of the call's shots at a time, as a batch; a full window that
        # delegates the call hands its inner the whole call.
        entry = entry_point if self._plan.window is None else "batch"
        if self._plan.window is not None and not self._full_window_delegates(logical):
            shots = min(shots, self._decoder.resolved_chunk_shots)
        threads = self._threads(num_threads)
        records = tuple(dict(owner.explain(shots, entry_point=entry, num_threads=threads)) for owner in owners)
        return records if all("configured_executor" in record for record in records) else ()

    def _resolved_schedule(self, readbacks: tuple[dict[str, Any], ...]) -> Any:
        """Return the resolved ``BpSchedule`` name or tuple of names.

        Whole-matrix decoders report ``schedule`` directly (an ensemble reports
        its members' axes). Sector-passing decoders update each sector graph
        along the configured axis, which can vary by path.
        """
        if readbacks:
            schedules = tuple(dict.fromkeys(record["schedule"] for record in readbacks))
            return schedules[0] if len(schedules) == 1 else schedules
        if self._plan._stage != "sector":
            return None
        owners = self._decoder._inners if self._plan.window is not None else (self._decoder,)
        # _explicit_axes holds 0 (horizontal) or 1 (vertical) for each (path, sector) pair.
        names = {"horizontal": "SerialHorizontalCheckwise", "vertical": "SerialVerticalBitwise",
                 "HorizontalChecks": "SerialHorizontalCheckwise", "VerticalBits": "SerialVerticalBitwise",
                 "0": "SerialHorizontalCheckwise", "1": "SerialVerticalBitwise"}
        def _as_axes(value: Any) -> list[Any]:
            return value if isinstance(value, list) else [value]

        axes = [axis for owner in owners for axis in (
            owner._public_options.get("_explicit_axes") or _as_axes(owner._public_options["axes"]))]
        resolved = tuple(dict.fromkeys(names.get(str(axis), str(axis)) for axis in axes))
        return resolved[0] if len(resolved) == 1 else resolved

    def _resolved_failure_aggregate(self) -> Any:
        """Return the resolved ``failure_aggregate`` name (or names) of the decoders."""
        words = _core._FAILURE_AGGREGATE_OF_POLICY
        policies = (getattr(owner, "_failure_aggregation_policy", None) for owner in self._route_owners())
        resolved = tuple(dict.fromkeys(words.get(p, p) for p in policies if p is not None))
        return None if not resolved else resolved[0] if len(resolved) == 1 else resolved

    def _owner_name(self) -> str:
        from . import repair as _repair
        resolution = self._resolution
        if resolution.owner == "sector_decoder":
            name = "SectorDecoder"
        else:
            name = _FAMILIES[_repair.native_family(self._plan._stage, self._plan.repair)]
        return name if self._plan.window is None else f"SlidingWindowDecoder[{name}]"

    def _repair_readback(self) -> dict[str, Any]:
        """Return the requested and resolved terminal-repair settings."""
        requested = None if self._plan.repair is None else asdict(self._plan.repair)
        if self._resolution is None:
            return {"requested": requested, "resolved": None}
        resolved = self._resolution.readback()
        policy = getattr(self._route_owners()[0], "_failure_aggregation_policy", None)
        if resolved["owner"] == "full_pipeline" and policy and str(resolved["posterior"]).startswith("aggregate:"):
            # The hand-off its owner runs: the pipeline's resolved failure_aggregate.
            resolved["posterior"] = f"aggregate:{policy}:{resolved['posterior'].rsplit(':', 1)[1]}"
        resolved["owner_route"] = resolved.pop("owner")
        resolved["owner"] = self._owner_name()
        if resolved["owner_route"] == "sector_decoder":
            # The repair the sector selection resolves, per owner (window inners inherit the plan's options).
            forms = tuple(dict.fromkeys(owner._native.repair_form for owner in self._route_owners()))
            resolved["sector_repair"] = forms[0] if len(forms) == 1 else forms
        return {"requested": requested, "resolved": resolved}

    def _threads(self, override: int | None) -> int:
        threads = self._execution.num_threads if override is None else _num_threads(override)
        # A full-matrix CUDA plan's identity window sizes device work by chunk_shots
        # and cooperative_threads: a CPU thread count there is a no-op.
        return 0 if self._cuda_identity_window else threads

    def batch_decode(self, syndromes: Any, *, num_threads: int | None = None, details: bool = False,
                     bit_packed: bool = False) -> Any:
        """Decode many shots.

        Parameters
        ----------
        syndromes : array_like of uint8, shape (shots, checks)
            One syndrome per row.
        num_threads : int, optional
            CPU threads of this call; None or 0 is automatic.
        details : bool, default=False
            Also return which shots were solved.
        bit_packed : bool, default=False
            Accept and return rows packed at eight bits per byte, lowest bit
            first, matching Stim's ``sample(..., bit_packed=True)`` (``uint8``
            syndromes of shape ``(shots, ceil(checks / 8))``).

        Returns
        -------
        rows : ndarray of uint8, shape (shots, observables) or (shots, bits)
            Observable flips, or corrections when the problem has no
            observables. With ``bit_packed=True``, a row of n values has
            ``ceil(n / 8)`` bytes.
        details : BatchDetails
            Returned when ``details=True``. ``converged`` is ``True`` for each
            solved shot. ``route`` identifies the step that solved it in
            unwindowed sector passing. Other fields are ``None``.
        """
        if details is not False or bit_packed is not False:
            _flag(details, "details")
            _flag(bit_packed, "bit_packed")
        rows, status, routes = self._batch(syndromes, num_threads, self._observed, bit_packed)
        return (rows, _core.BatchDetails(converged=status, route=routes)) if details else rows

    def batch_decode_correction(self, syndromes: Any, *, num_threads: int | None = None,
                                details: bool = False) -> Any:
        """Decode many shots and return their corrections.

        Parameters
        ----------
        syndromes : array_like of uint8, shape (shots, checks)
            One syndrome per row.
        num_threads : int, optional
            CPU threads of this call; None or 0 is automatic.
        details : bool, default=False
            Also return which shots were solved, as in :meth:`batch_decode`.

        Returns
        -------
        corrections : ndarray of uint8, shape (shots, bits)
            1 for each fault in a correction. Windowed and CUDA decoders with
            ``proof='logical_sector'`` compute none and reject this call.
        details : BatchDetails
            Returned when ``details=True``.
        """
        details = _flag(details, "details")
        rows, status, routes = self._batch(syndromes, num_threads, False)
        return (rows, _core.BatchDetails(converged=status, route=routes)) if details else rows

    def start_stream(self, shots: int, *, num_threads: int | None = None) -> WindowStream:
        """Start decoding shots round by round on a windowed decoder.

        With ``proof='logical_sector'``, the stream returns only predictions.

        Parameters
        ----------
        shots : int
            Number of shots in the stream. The CPU accepts up to 1,024 shots, or
            256 per core above four cores while buffers stay below about 64 MiB.
            CUDA accepts up to ``diagnostics['native']['resolved_chunk_shots']``
            shots, and a larger ``chunk_shots`` can raise that limit.
        num_threads : int, optional
            CPU threads, as in ``batch_decode``. A CUDA window accepts 0 or 1.

        Returns
        -------
        ldpc.window.WindowStream
            Open stream. Batch calls are rejected until it is closed.

        Raises
        ------
        ValueError
            If the decoder has no window, or if ``shots`` exceeds the CUDA
            limit.
        RuntimeError
            If ``shots`` exceeds the CPU limit.
        """
        if self._plan.window is None:
            raise ValueError("start_stream needs a windowed decoder (window=)")
        logical_sector = getattr(self._decoder, "proof_scope", None) == "logical_sector"
        withheld = {"publish_corrections": False} if logical_sector else {}
        stream: WindowStream = self._decoder.start_stream(shots, num_threads=self._threads(num_threads), **withheld)
        return stream

    def _reset_call_witness(self) -> None:
        # Last-call witnesses describe the most recent call, including one
        # rejected here before the native owner is reached.
        if self._runner_reset is not None:
            self._runner_reset()

    def _call_threads(self, num_threads: int | None, logical: bool) -> int:
        """Return the call's thread count, rejecting correction calls when unavailable."""
        threads = self._threads(num_threads)
        if self._logical_calls_only and not logical:
            raise ValueError(NO_CORRECTION)
        return threads

    def _batch(self, syndromes: Any, num_threads: int | None, logical: bool, bit_packed: bool = False
               ) -> tuple[NDArray[np.uint8], NDArray[np.bool_], NDArray[np.uint8] | None]:
        self._last_routes = None
        self._reset_call_witness()
        threads = self._call_threads(num_threads, logical)
        # The runner, a sector-passing or window decoder, answers with its rows and flags through its pair entry.
        bits, status = self._runner._batch_pair(syndromes, threads, logical, bit_packed)
        if self._plan._stage != "sector" or self._plan.window is not None:
            return bits, status, None
        # SectorRoute::Unresolved is the only non-proving route. Keep the
        # route vocabulary authoritative in the sector module.
        from .._sector.decoder import SECTOR_ROUTES
        self._last_routes = status.copy()
        return bits, status != SECTOR_ROUTES.index("unresolved"), status

    def _decode(self, syndrome: Any, num_threads: int, logical: bool
                ) -> tuple[NDArray[np.uint8], bool]:
        threads = _num_threads(num_threads) or self._execution.num_threads
        if self._logical_calls_only and not logical:
            raise ValueError(NO_CORRECTION)
        if self._window_native is not None:
            # The window's single-shot call is its one-row native batch, which also clears the record of the last call.
            row: tuple[NDArray[np.uint8], bool] = self._window_native._decode_row(
                syndrome, 0 if self._cuda_identity_window else threads, logical)
            return row
        self._last_routes = None
        self._reset_call_witness()
        if np.ndim(syndrome) != 1:
            raise ValueError("syndrome must be a one-dimensional array")
        if self._plan._stage == "sector" and self._plan.window is None:
            # The one-row batch publishes the row and its route from one native call: another call on the owner
            # cannot land between them. It decodes the same bytes as the single-shot entry.
            from .._sector.decoder import SECTOR_ROUTES
            bits, routes = self._runner._batch_pair(np.asarray(syndrome)[None, :], threads, logical)
            return bits[0], bool(routes[0] != SECTOR_ROUTES.index("unresolved"))
        bits, status = self._runner._decode_pair(syndrome, threads, logical)
        return bits, bool(status)

    @property
    def converged(self) -> bool:
        """Return whether BP or repair solved the last single-shot call."""
        return getattr(self, "_converged", False)

    def decode(self, syndrome: Any, *, num_threads: int = 0) -> NDArray[np.uint8]:
        """Decode one shot.

        Parameters
        ----------
        syndrome : array_like of uint8, shape (checks,)
            0 or 1 for each check.
        num_threads : int, optional
            CPU threads of this call; 0 is automatic.

        Returns
        -------
        ndarray of uint8, shape (observables,) or (bits,)
            Observable flips, or the correction when the problem has no
            observables. ``converged`` reports whether the shot was solved.
        """
        row, self._converged = self._decode(syndrome, num_threads, self._observed)
        return row

    def decode_correction(self, syndrome: Any, *, num_threads: int = 0) -> NDArray[np.uint8]:
        """Decode one shot and return its correction.

        Parameters
        ----------
        syndrome : array_like of uint8, shape (checks,)
            0 or 1 for each check.
        num_threads : int, optional
            CPU threads of this call; 0 is automatic.

        Returns
        -------
        ndarray of uint8, shape (bits,)
            1 for each fault in the correction. Windowed and CUDA decoders with
            ``proof='logical_sector'`` compute none and reject this call.
        """
        row, self._converged = self._decode(syndrome, num_threads, False)
        return row

    @property
    def counters(self) -> dict[str, Any]:
        """Return counters from the last decode call."""
        return dict(self._decoder.counters)

    @property
    def diagnostics(self) -> dict[str, Any]:
        """Return settings and counters from the last call, for debugging.

        ``requested`` holds the execution settings, and ``native`` holds
        counters, memory and chunk sizes. A windowed decoder adds ``inners``
        with the record of each window. ``repair`` holds repair counts, and
        ``quantization`` holds the integer format as in :meth:`explain`. Fields
        that a decoder does not record are omitted.
        """
        names = ("counters", "last_result", "pass_plan",
                 "workspace_bytes", "device_bytes_held", "kernel_name", "lane_width",
                 "_last_batch_native_backend", "_last_batch_native_vector_bytes",
                 "_batch_worker_retained_bytes",
                 "chunk_shots", "resolved_chunk_shots", "last_batch_bp_failed_shots",
                 "last_batch_team_narrowing",
                 "_last_flat_batch_used_native", "_last_flat_batch_native_vector_bytes",
                 "device_workspace_bytes", "pinned_workspace_bytes", "graph_captures",
                 "graph_launches", "cached_graph_count", "collect_posteriors")

        def native_witness(owner: Any) -> dict[str, Any]:
            # Private native accessors are read, but published under their
            # public spelling: diagnostics carry no underscore keys.
            result = {}
            for name in names:
                if hasattr(owner, name):
                    value = getattr(owner, name)
                    result[name.lstrip("_")] = value() if name == "pass_plan" else value
            return result

        result: dict[str, Any] = {
            "requested": {"backend": self._execution.backend,
                          "num_threads": self._execution.num_threads,
                          "options": dict(self._execution.options)},
            "native": native_witness(self._decoder),
        }
        if self._plan.window is not None:
            result["inners"] = tuple(native_witness(owner) for owner in self._decoder._inners)
            # Outer totals cover every window/chunk, including work before an
            # exception. Inner witnesses describe each owner's latest call.
            outer = getattr(self._decoder, "counters", {})
            if "lsd_invocations" in outer:
                result["window_repair_invocations"] = {
                    name: outer[name] for name in ("lsd_invocations", "osd_invocations")}
        elif self._runner is not self._decoder:
            result["proof"] = native_witness(self._runner)
        if self._last_routes is not None:
            result["routes"] = self._last_routes.copy()
        result["repair"] = self._repair_counters()
        result["quantization"] = self._quantization_readback()
        # The last call's path capacity record of the owner whose paths ran in the most rounds.
        from .._runtime import path_capacity as _path_capacity
        record = _path_capacity.worst(_path_capacity.call_record_of(owner) for owner in self._path_owners())
        if record is not None:
            result["path_capacity"] = record
        return result

    def _repair_counters(self) -> dict[str, Any] | None:
        """Return last-call repair counters (reset by native decoders at entry)."""
        if self._resolution is None:
            return None
        if self._plan.window is not None or self._runner is not self._decoder:
            # Windowed plans and the full-width identity window both decode
            # through the native window route, which counts repair invocations
            # itself and does not update the inner owner's last-call fields.
            owner = self._decoder if self._plan.window is not None else self._runner
            outer = getattr(owner, "counters", {})
            result = {name: outer[name] for name in ("lsd_invocations", "osd_invocations")
                      if name in outer}
            # A full-matrix ensemble pipeline counts the shots no member proved
            # on its own counters, which the identity window leaves current;
            # they are counted only when the owner collects statistics.
            ensemble = getattr(self._decoder, "counters", None) if self._plan.window is None else None
            if ensemble is not None and getattr(self._decoder, "collect_statistics", False):
                result["all_members_failed_shots"] = ensemble["all_members_failed_shots"]
            return result or None
        if self._plan._stage == "sector":
            counters = self._decoder.counters
            return {name: counters[name] for name in _SECTOR_REPAIR_COUNTERS if name in counters}
        failed = getattr(self._decoder, "last_batch_bp_failed_shots", None)
        return {} if failed is None else {"bp_failed_shots": failed}


_SECTOR_REPAIR_COUNTERS = (
    "sector_repairs", "sector_repair_valid", "repair_lift_infeasible",
    "full_fallbacks", "full_fallback_valid", "sector_repair_routes", "full_fallback_routes",
    "unresolved")


ComposedDecoder.__init__.__doc__ = ComposedDecoder.__doc__
