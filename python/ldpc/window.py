"""Decode a long experiment in overlapping windows, in a batch or round by round.

Use ``ldpc.Vibe(circuit, window=6)`` to build a windowed decoder directly. This module provides
:class:`SlidingWindowDecoder`, which runs a chosen decoder in each window, and :class:`WindowStream`, which decodes
rounds as they arrive.

Example::

    from ldpc import BpLsdDecoder
    from ldpc.window import SlidingWindowDecoder

    decoder = SlidingWindowDecoder(
        H, lambda matrix, p: BpLsdDecoder(matrix, channel_probs=p, max_iterations=20),
        detector_rounds=detector_rounds, window=5, commit=2,
        channel_probs=probabilities, logical_observables=L,
    )
    predictions, details = decoder.batch_decode(syndromes, num_threads=4, details=True)  # details.converged: the flags

How it works
------------
Each fault belongs to the commit region of exactly one window. When a window commits a fault, all of its detectors are
flipped in the remaining syndrome. A window covering all rounds returns the inner decoder's correction directly, with
its column order and priors. Smaller windows can reduce logical accuracy or fail. No repair runs on the whole matrix
afterwards, and posteriors do not become priors for later windows.

What is proved
--------------
``details.converged`` (``satisfied`` in a stream) is True when the result satisfies the original matrix. A sector
window with ``proof='logical_sector'`` checks only the original detectors of the observable sector and returns
predictions only. Unresolved shots still get an output row. Input, model and arithmetic errors raise exceptions.

The inner decoders
------------------
The factory is called with ``(pcm, channel_probs)`` for each window at construction and whenever updating the priors
rebuilds the decoder. It must return a decoder from this package for that matrix and those priors, keeping the row and
column order and returning corrections. Set precision, schedule, ensemble and backend when building each inner decoder.
The window decoder owns its inner decoders, so do not modify them or use them concurrently.
"""

from __future__ import annotations

import weakref
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar, cast

import numpy as np
from numpy.typing import NDArray

from . import _core
from ._decoders.integer_formats import whole_number
from ._decoders.update import Updatable
from ._runtime import path_capacity as _path_capacity

__all__ = ["SlidingWindowDecoder", "WindowStream",
           "detector_rounds_from_coordinates"]

_LIMIT = np.iinfo(np.int32).max


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    result = whole_number(value)
    if result is None:
        raise ValueError(f"{name} must be an integer")
    if not minimum <= result <= _LIMIT:
        raise ValueError(f"{name} must be in [{minimum}, {_LIMIT}]")
    return result


def _round_labels(rounds: Any) -> list[int]:
    """Return ``detector_rounds=`` as integers. A mapping is refused: iterating over it gives its keys."""
    if isinstance(rounds, Mapping):
        raise TypeError(f"detector_rounds takes a list with one round per detector, in detector order; got a "
                        f"{type(rounds).__name__}")
    return [_integer(value, "detector_rounds entry") for value in rounds]


def _window_commit(window: Any, commit: Any) -> int:
    """The rounds a window commits: ``commit`` as given or, omitted (``None``), half the window and at least one, so a
    window of ``2 * d`` rounds commits ``d``. Every window entry resolves an omitted commit region here."""
    if commit is None:
        return max(1, _integer(window, "window", minimum=1) // 2)
    return _integer(commit, "commit", minimum=1)


def detector_rounds_from_coordinates(source: Any, *, time_coordinate: int) -> np.ndarray:
    """Read the round of each detector from one of its Stim coordinates.

    Pass the result as ``detector_rounds=``. Distinct times are sorted and numbered from 0.

    Parameters
    ----------
    source : stim.Circuit or stim.DetectorErrorModel
        Every detector needs a finite value in the chosen coordinate.
    time_coordinate : int
        Zero-based index of the time coordinate (2 in Stim's surface codes).

    Returns
    -------
    numpy.ndarray
        One round per detector.
    """
    axis = _integer(time_coordinate, "time_coordinate")
    coords = source.get_detector_coordinates()
    values = []
    for row in range(source.num_detectors):
        c = coords.get(row, ())
        if len(c) <= axis or not np.isfinite(c[axis]):
            raise ValueError(f"detector {row} lacks a finite time coordinate {axis}: pass the round of each "
                             f"detector from the circuit's generator as detector_rounds=")
        values.append(c[axis])
    return np.unique(np.asarray(values), return_inverse=True)[1].astype(np.int32)


class _SlidingWindowPlan:
    """The windows over a matrix, whatever decoder runs in them: a copy of the matrix and of the round of each check.

    ``detector_rounds`` holds a round from 0 to ``rounds - 1`` for each row, in any order; ``rounds`` omitted, one more than
    the largest. Each window sees ``window`` rounds and keeps ``commit`` of them, half by default and at least 1. The rounds
    that it does not keep have to cover the rounds that one column spans. Columns that look alike inside a window stay
    apart, and the last window keeps all that are left, those without a detector too. A window as wide as the record is the
    whole matrix.
    """

    def __init__(self, pcm: Any, detector_rounds: Iterable[int], *, window: int,
                 commit: int | None = None, rounds: int | None = None):
        matrix = _core._window_pcm(pcm)
        labels = _round_labels(detector_rounds)
        count = _integer(max(labels, default=0) + 1 if rounds is None else rounds, "rounds", minimum=1)
        self._native = _core._WindowPlan(
            matrix, labels, count, _integer(window, "window", minimum=1),
            _window_commit(window, commit),
        )
        self._requested = {"detector_rounds": labels, "window": int(window)}
        if commit is not None:
            self._requested["commit"] = int(commit)
        if rounds is not None:
            self._requested["rounds"] = count

    @property
    def pcm(self) -> _core.PCM:
        return self._native.pcm

    @property
    def rounds(self) -> int:
        return self._native.rounds

    @property
    def window(self) -> int:
        return self._native.window

    @property
    def commit(self) -> int:
        return self._native.commit

    @property
    def full_window(self) -> bool:
        return self._native.full_window

    @property
    def window_count(self) -> int:
        """Number of native windows, without copying audit matrices or maps."""
        return self._native.window_count

    @property
    def windows(self) -> tuple[dict[str, Any], ...]:
        """Copies of local PCMs and global row/column/commit maps, for audit."""
        return tuple(self._native.windows)

    def __repr__(self) -> str:
        return (f"_SlidingWindowPlan(rounds={self.rounds}, window={self.window}, "
                f"commit={self.commit}, windows={self.window_count})")


def _refuse_logical_sector(inners: Sequence[Any]) -> None:
    """Refuse an inner whose proof certifies the whole model's logical sector only."""
    from ._decoders.repair import PROOF_WRAPPER_REFUSAL
    for inner in inners:
        proof = getattr(inner, "proof", None)
        options = getattr(inner, "options", None)
        if proof is None and isinstance(options, dict):
            proof = options.get("proof")
        if proof == "logical_sector":
            raise ValueError(PROOF_WRAPPER_REFUSAL)


def _split_device_budgets(options: dict[str, Any], owners: int) -> None:
    """Give one of a CUDA sector window's ``owners`` distinct inner owners its equal share of the window's
    ``memory_budget``, so a named budget bounds the window decoder. ``'auto'``, an omitted budget and a value the inner
    refuses stay as given; ``repair_workspace_budget_bytes`` stays each local repair owner's own."""
    if owners <= 1 or options.get("backend") != "cuda":
        return
    budget = options.get("memory_budget")
    if isinstance(budget, (float, np.floating)) and 0 < budget <= 1:
        options["memory_budget"] = float(budget) / owners
    elif (whole_number(budget) or 0) > 0:
        options["memory_budget"] = int(budget) // owners


def _prepare_sector_windows(
    model: Any, detector_rounds: Iterable[int], *, window: int, commit: int | None,
    rounds: int | None, commits: list[bytes] | None = None,
) -> tuple[_SlidingWindowPlan, tuple[Any, ...], Any]:
    """Prepare the local model of each window. ``commits`` takes one byte string a partial window, with a byte a column:
    1 for a column that the window commits."""
    from ._sector.model import SectorModel, _DEFAULT_PREPARATION, original_parent_matrices
    from ._sector.partition import _DetectorPartition

    detector_matrix, probabilities, observable_matrix = original_parent_matrices(model)
    plan = _SlidingWindowPlan(detector_matrix, detector_rounds, window=window,
                             commit=commit, rounds=rounds)
    if plan.full_window:
        return plan, (model,), observable_matrix
    model_options = {name: model._source[name] for name in _DEFAULT_PREPARATION}
    locals_ = []
    distinct = {}
    # The whole model determines observable support across truncated windows.
    model_options["logical_sector"] = model.native.logical_sector
    det_ptr, det_ind, obs_ptr, obs_ind = model._targets()

    def targets(ptr: np.ndarray, ind: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Each column's target count and all their targets, in column order.
        counts = ptr[columns + 1] - ptr[columns]
        ends = np.cumsum(counts)
        at = np.arange(int(ends[-1]) if ends.size else 0) + np.repeat(ptr[columns] - (ends - counts), counts)
        return counts, ind[at]

    def pointers(counts: np.ndarray) -> np.ndarray:
        return np.concatenate(([0], np.cumsum(counts)))

    local_row = np.full(model.detector_count, -1, dtype=np.int64)
    for w in plan.windows:
        rows, columns = np.asarray(w["rows"], dtype=np.int64), np.asarray(w["columns"], dtype=np.int64)
        local_row[rows] = np.arange(rows.size)
        counts, detectors = targets(det_ptr, det_ind, columns)
        detectors = local_row[detectors]
        local_row[rows] = -1
        inside = detectors >= 0
        counts = np.bincount(np.repeat(np.arange(columns.size), counts)[inside], minlength=columns.size)
        detectors = detectors[inside]
        flip_counts, flips = targets(obs_ptr, obs_ind, columns)
        labels = model.partition.labels[rows]
        if commits is not None:
            mask = np.zeros(columns.size, dtype=np.uint8)
            mask[np.asarray(w["commit_local_columns"], dtype=np.int64)] = 1
            commits.append(mask.tobytes())
        # Two windows share a model on equal labels, priors, detectors and observables, column by column.
        own = probabilities[columns]
        key = tuple(part.tobytes() for part in (labels, own, counts, detectors, flip_counts, flips))
        if key not in distinct:
            distinct[key] = SectorModel._from_targets(
                (pointers(counts), detectors, pointers(flip_counts), flips), own,
                _DetectorPartition(labels, "explicit", {}), detector_count=rows.size,
                observable_count=model.observable_count,
                source=dict(model._source, kind="window", num_detectors=rows.size), **model_options)
        locals_.append(distinct[key])
    return plan, tuple(locals_), observable_matrix


class SlidingWindowDecoder(Updatable):
    """Decode in overlapping windows with a custom decoder per window.

    ``Vibe(circuit, window=...)`` and the single-decoder classes build one for you. ``decode`` and ``batch_decode``
    return logical flips if ``logical_observables`` is given, and corrections otherwise. ``decode_correction`` and
    ``batch_decode_correction`` always return corrections.

    ``batch_decode(..., details=True)`` also returns ``BatchDetails``, where ``converged`` is True for shots that
    satisfy every detector. A sector-passing window with ``proof='logical_sector'`` checks only the observable sector
    and returns no corrections. ``proof_scope`` indicates which check is used. An unresolved shot still gets a
    best-effort result, so count it as a failure.

    Parameters
    ----------
    problem : matrix_like
        Check matrix for all rounds.
    decoder_factory : callable
        Called with ``(pcm, channel_probs)`` for each window at construction and whenever ``update_channel_probs`` or
        ``update_llrs`` rebuilds the decoder. Must return a decoder from this package for that matrix and those
        probabilities that returns corrections. When ``update_llrs`` updates priors in place, the inner decoders keep
        their settings. All windows must use the same backend. The window decoder owns these decoders, so build a
        separate instance for other uses.
    detector_rounds : iterable of int
        The round of each check.
    window : int
        Rounds in each window.
    commit : int, optional
        Rounds committed per window, or half the window if omitted.
    rounds : int, optional
        Total rounds, when trailing rounds have no detectors.
    channel_probs : sequence of float
        The probability of each column, from 0 to 1.
    logical_observables : matrix_like, optional
        One row per observable and one column per fault.
    chunk_shots : int, optional
        Shots in memory at once, chosen automatically if omitted. See ``resolved_chunk_shots``. On CUDA see
        ``docs/gpu.md``, Chunk size.
    """

    def __init__(self, problem: Any, decoder_factory: Callable, *,
                 detector_rounds: Iterable[int] | None = None, window: int | None = None,
                 commit: int | None = None, rounds: int | None = None,
                 channel_probs: Sequence[float], logical_observables: Any = None,
                 chunk_shots: int | None = None):
        if isinstance(problem, _SlidingWindowPlan):
            if any(value is not None for value in (detector_rounds, window, commit, rounds)):
                raise TypeError("a prepared plan already specifies the window geometry")
            plan = problem
        else:
            if detector_rounds is None or window is None:
                raise TypeError("SlidingWindowDecoder needs detector_rounds= and window=")
            plan = _SlidingWindowPlan(problem, detector_rounds, window=window, commit=commit, rounds=rounds)
        chunk_shots = 0 if chunk_shots is None else _integer(chunk_shots, "chunk_shots", minimum=1)
        probabilities = np.array(channel_probs, dtype=np.float64)
        if (probabilities.shape != (plan._native.bit_count,) or
                not np.all(np.isfinite(probabilities)) or
                np.any((probabilities < 0) | (probabilities > 1))):
            raise ValueError("channel_probs must contain one finite probability in [0, 1] per column")
        with _path_capacity.collecting() as oversubscribed:
            inners = [decoder_factory(w["pcm"], probabilities[w["columns"]]) for w in plan.windows]
        self._factory, self._probabilities = decoder_factory, probabilities
        self._initialise(plan, inners, logical_observables, chunk_shots)
        _path_capacity.emit_collected(oversubscribed, owner="SlidingWindowDecoder")

    def _initialise(self, plan: _SlidingWindowPlan, inners: Sequence[Any], logical_observables: Any,
                    chunk_shots: int = 0, *,
                    proof_model: Any = None) -> None:
        # Only the sector window (_from_sector) certifies a logical-sector window, natively on its whole model; every
        # other inner keeps the refusal.
        if proof_model is None:
            _refuse_logical_sector(inners)
        self._plan = plan
        self._construction = {"decoder_class": "SlidingWindowDecoder", **plan._requested}
        if chunk_shots:
            self._construction["chunk_shots"] = chunk_shots
        self._inners = tuple(inners)
        self._round_rows: dict[int | None, np.ndarray] = {}  # the detectors of each round that a stream has asked for
        logical = None if logical_observables is None else _core._window_pcm(logical_observables)
        # What decode and batch_decode return: the predictions when an observable matrix with rows was given.
        self._observed = logical is not None and logical.check_count > 0
        self._logical = logical
        self._stream: Callable[[], Any] = lambda: None  # the last stream, for as long as its caller holds it
        self._native = _core._WindowDecoder(plan._native, [getattr(d, "_native", d) for d in self._inners], logical,
                                            chunk_shots, proof_model)

    @classmethod
    def _from_sector(cls, model: Any, detector_rounds: Iterable[int], *, window: int, commit: int | None = None,
                    rounds: int | None = None, precision: str | None = None,
                    chunk_shots: int | None = None, inner_chunk_shots: int | None = None,
                    **sector_options: Any) -> SlidingWindowDecoder:
        """The windows of a sector model, each with the sector-passing decoder of its own part.

        A window as wide as the record takes ``model`` itself. A narrower one keeps the identity and the probability of every
        parent, restricts its detectors and the split, and shares its decoder with the windows whose own model is the same.
        The passes between the sectors stay inside a window, and each window starts from the probabilities of ``model``.
        ``sector_options`` are the keywords of the sector-passing decoder. Under ``proof='logical_sector'`` the native
        window certifies on ``model`` the sector that its observables factor through; its flags then prove that sector's
        rows alone (``proof_scope``), and it publishes predictions only.
        """
        from ._sector.decoder import _SectorDecoder
        from ._sector.model import SectorModel
        if not isinstance(model, SectorModel):
            raise TypeError("model must be a SectorModel")
        proof_sector = None
        if sector_options.get("proof") == "logical_sector":
            # The window's certificate: the sector the whole model's observables factor through, which no truncated
            # window can show; every window then proves that sector's rows and publishes predictions only.
            if model._source.get("kind") == "window":
                raise ValueError("proof='logical_sector' windows a whole SectorModel only: a window's model "
                                 "cannot show the logical support")
            proof_sector = int(model.native.logical_sector)
            if proof_sector not in (0, 1):
                raise ValueError("sector: proof = logical_sector requires the observables to factor through "
                                 "exactly one sector")
        chunk_shots = 0 if chunk_shots is None else _integer(chunk_shots, "chunk_shots", minimum=1)
        if inner_chunk_shots is not None:
            if sector_options.get("backend") != "cuda":
                raise ValueError("inner_chunk_shots requires backend='cuda'")
            sector_options["chunk_shots"] = _integer(inner_chunk_shots, "inner_chunk_shots", minimum=1)
        commits: list[bytes] = []
        plan, local_models, logical = _prepare_sector_windows(model, detector_rounds, window=window, commit=commit,
                                                              rounds=rounds, commits=commits)
        prepared = []
        for index, local in enumerate(local_models):
            options = dict(sector_options)
            if commits:
                # A partial window publishes its committed columns alone. Its inner knows them, so that a shot's paths
                # end once two of them agree there (SectorOptions::commit_votes).
                options["_commit_columns"] = commits[index]
            if proof_sector is not None and local is not model:
                # The enclosing whole model certifies each window's model's proof sector natively.
                options["_window_proof_model"] = model.native
            prepared.append((local, options, (id(local), options.get("_commit_columns"))))
        # A named memory_budget bounds the window: its distinct inners share it equally.
        owners = len({key for *_, key in prepared})
        for _, options, _ in prepared:
            _split_device_budgets(options, owners)
        built = {}  # windows with one local model share one decoder
        # The inners' path capacity records warn once, for the window (its worst inner).
        with _path_capacity.collecting() as oversubscribed:
            for local, options, key in prepared:
                if key not in built:
                    # SectorDecoder validates the precision (window cannot import plan's alias).
                    built[key] = _SectorDecoder(local, precision=cast(Any, precision), **options)
        inners = [built[key] for *_, key in prepared]
        obj = cls.__new__(cls)
        obj._initialise(plan, inners, logical, chunk_shots,
                        proof_model=None if proof_sector is None else model.native)
        _path_capacity.emit_collected(oversubscribed, owner="SlidingWindowDecoder")
        return obj

    def _matrix_columns(self) -> int:
        return int(self._plan._native.bit_count)

    def _rebuild_matrix(self, probabilities: NDArray[np.float64]) -> SlidingWindowDecoder:
        fresh = type(self).__new__(type(self))
        SlidingWindowDecoder.__init__(fresh, self._plan, self._factory, channel_probs=cast(Any, probabilities),
                                      logical_observables=self._logical, chunk_shots=self.chunk_shots)
        return fresh

    def _stream_open(self) -> bool:
        return getattr(self._stream(), "_decoder", None) is not None

    def _llr_writer(self, built: bool = False) -> Any:
        """Each window's decoder takes the numbers of its own faults. Windows that share a decoder share its numbers, so
        where theirs differ the windows are built again. Windows ``built`` for the numbers of the first call share a
        decoder where the probabilities agree, and take the first window's ratios. A matrix decoder with integer
        messages can refuse its numbers: the windows then take back those of the last update, or their probabilities."""
        from ._sector.decoder import _SectorDecoder

        if self._native.backend == "cuda" or not all(hasattr(inner, "update_llrs") for inner in self._inners):
            return None
        columns: dict[Any, Any] = {}  # of each decoder, a row for each of its windows
        for window, inner in zip(self._plan.windows, self._inners, strict=True):
            columns.setdefault(inner, []).append(window["columns"])
        columns = {inner: np.array(rows, np.intp) for inner, rows in columns.items()}
        probabilities = getattr(self, "_probabilities", None)  # the writer holds no name of this decoder
        held: Any = None  # the ratios of the last update

        def put(own: Any) -> None:
            for inner, rows in own:
                if isinstance(inner, _SectorDecoder):
                    inner._native.update_llrs(rows[0])
                    inner._model_behind = True
                else:
                    inner.update_llrs(rows[0])

        def write(values: Any) -> bool:
            nonlocal built, held
            if not values.size:
                return True
            own = [(inner, values.take(rows, mode="clip")) for inner, rows in columns.items()]
            if not built and any(len(rows) > 1 and (rows[1:] != rows[0]).any() for _, rows in own):
                return False
            built = False
            try:
                put(own)
            except Exception:
                if held is None:
                    for inner, rows in columns.items():
                        inner.update_channel_probs(probabilities[rows[0]])
                else:
                    put(held)
                raise
            held = own
            return True

        return write

    @property
    def plan(self) -> _SlidingWindowPlan:
        """Prepared window plan. ``windows`` lists the matrix, rows and columns of each window."""
        return self._plan

    @property
    def counters(self) -> dict[str, Any]:
        """Named counters from the last call.

        On CUDA, ``shots`` and ``unresolved`` come from the last batch call
        even after a stream, and ``graph_launches`` and ``graph_captures``
        accumulate across calls.

        ``path_capacity`` (``paths``, ``requested``, ``available``,
        ``rounds``, ``unit``) comes from the window whose paths needed the
        most rounds. It is omitted when no window runs paths.
        """
        counters = dict(self._native.counters)
        record = _path_capacity.worst(_path_capacity.call_record_of(inner) for inner in self._distinct_inners())
        if record is not None:
            counters["path_capacity"] = record
        return counters

    @property
    def path_capacity(self) -> dict[str, Any] | None:
        """How many paths of one shot can run at once.

        Returns
        -------
        dict or None
            ``paths``, ``requested``, ``available``, ``rounds`` and ``unit``
            for the window whose paths (or ensemble members) need the most
            rounds. Above 1 round, one shot's paths cannot all run at once,
            emitting :class:`ldpc.PathOversubscriptionWarning` once at
            construction. ``None`` when no window runs paths.
            ``counters['path_capacity']`` records the last call.
        """
        return _path_capacity.worst(_path_capacity.record_of(inner) for inner in self._distinct_inners())

    def _distinct_inners(self) -> list[Any]:
        return list({id(inner): inner for inner in self._inners}.values())

    @property
    def workspace_bytes(self) -> int:
        """Working memory in bytes that is kept between calls.

        The prepared windows, your arrays and the memory of the decoders
        inside the windows are not counted.
        """
        return self._native.workspace_bytes

    @property
    def device_bytes_held(self) -> int:
        """GPU memory in bytes used by the windows and inner decoders, or 0 on the CPU.

        It is 0 after :meth:`trim`. Constant tables are not counted.
        """
        return self._native.device_bytes_held

    def trim(self) -> None:
        """Release GPU memory for sector-passing windows and their inner decoders.

        The next call chooses a new chunk size from the free memory.
        Raises ValueError for other windows and RuntimeError while a stream
        is open.
        """
        self._native.trim()

    @property
    def chunk_shots(self) -> int | None:
        """The ``chunk_shots`` passed at construction, or None when chosen automatically."""
        return self._native.chunk_shots or None

    @property
    def resolved_chunk_shots(self) -> int:
        """Number of shots held in memory at once.

        On the CPU this is ``chunk_shots``, or 1,024 if omitted. Multi-core
        batches can use up to 256 shots per core within 64 MiB. On CUDA it is
        at most the smallest chunk size of the inner decoders, unless a single
        window covers all rounds and keeps its inner decoder's chunk size.
        """
        return self._native.resolved_chunk_shots

    @property
    def backend(self) -> str:
        """``'cpu'`` or ``'cuda'``."""
        return self._native.backend

    @property
    def proof_scope(self) -> str:
        """Which detectors ``converged`` checks.

        ``'syndrome'`` checks all detectors. ``'logical_sector'`` checks only
        the sector containing the observables, so detectors in the other
        sector may remain unsatisfied.
        """
        return self._native.proof_scope

    def configuration(self) -> dict[str, Any]:
        """Return the window settings, excluding the factory, matrix and probabilities."""
        from ._decoders.records import _configuration

        return _configuration(self)

    def explain(self, shots: int = 0, entry_point: str = "batch", num_threads: int = 0) -> dict[str, Any]:
        """Return the window sizes, backend and proof scope for ``shots`` shots."""
        if entry_point not in ("single", "batch"):
            raise ValueError("entry_point must be 'single' or 'batch'")
        return dict(route="window", backend=self.backend, proof=self.proof_scope,
                    shots=_integer(shots, "shots"), entry_point=entry_point,
                    num_threads=_integer(num_threads, "num_threads"), chunk_shots=self.resolved_chunk_shots,
                    window=self.plan.window, commit=self.plan.commit, rounds=self.plan.rounds)

    def start_stream(self, shots: int, *, num_threads: int = 0,
                     publish_corrections: bool = True) -> WindowStream:
        """Open a stream that decodes ``shots`` shots round by round.

        Parameters
        ----------
        shots : int
            Number of shots in the stream. On the CPU, the default limit is 1,024 shots, or up to 256 shots per
            core on more than four cores while buffers stay below about 64 MiB. ``chunk_shots`` overrides this
            limit. On CUDA, the limit is ``resolved_chunk_shots``, which a larger ``chunk_shots`` can raise.
        num_threads : int, default 0
            Number of CPU threads, or 0 to choose automatically. CUDA accepts only 0 or 1.
        publish_corrections : bool, default True
            Return corrections with each commit. False leaves ``corrections`` empty with shape
            ``(0, len(columns))`` and changes nothing else. Must be False when ``proof='logical_sector'``.

        Returns
        -------
        WindowStream
            Open stream. The decoder rejects ``batch_decode`` and new streams until it is closed.

        Raises
        ------
        RuntimeError
            If ``shots`` exceeds the CPU limit.
        ValueError
            If ``shots`` exceeds the CUDA limit.
        """
        return WindowStream(self, shots, num_threads, publish_corrections)

    def _refuse_correction(self) -> None:
        """Raise where the windows solve the observables' sector alone, which leaves no correction to return."""
        if self.proof_scope == "logical_sector":
            from ._decoders.problems import NO_CORRECTION
            raise ValueError(NO_CORRECTION)

    def _batch_pair(self, syndromes: Any, num_threads: int, logical: bool, bit_packed: bool = False
                    ) -> tuple[NDArray[np.uint8], NDArray[np.bool_]]:
        """The rows of one native batch call and each shot's proof flag."""
        rows: tuple[NDArray[np.uint8], NDArray[np.bool_]]
        rows = self._native.batch_decode(syndromes, num_threads, logical, bit_packed)
        return rows

    def _decode_pair(self, syndrome: Any, num_threads: int, logical: bool) -> tuple[NDArray[np.uint8], bool]:
        """One shot through the compiled one-row entry: its row and its proof flag."""
        return cast("tuple[NDArray[np.uint8], bool]", self._native._decode_row(syndrome, num_threads, logical))

    def _batch(self, syndromes: Any, num_threads: int, logical: bool, details: bool, bit_packed: bool = False) -> Any:
        if not (isinstance(details, bool) and isinstance(bit_packed, bool)):
            raise TypeError(f"{'bit_packed' if isinstance(details, bool) else 'details'} must be a bool")
        if not logical:
            self._refuse_correction()
        rows, satisfied = self._native.batch_decode(syndromes, num_threads, logical, bit_packed)
        return (rows, _core.BatchDetails(converged=satisfied)) if details else rows

    def batch_decode(self, syndromes: Any, *, num_threads: int = 0, details: bool = False,
                     bit_packed: bool = False) -> Any:
        """Decode a batch of shots.

        Parameters
        ----------
        syndromes : array_like of uint8, shape (shots, checks)
            Binary syndromes of the original matrix, one shot per row.
        num_threads : int, default 0
            CPU threads, or ``0`` to choose automatically. On CUDA only 0
            and 1 are accepted.
        details : bool, default False
            Also return per-shot details.
        bit_packed : bool, default False
            Accept and return ``uint8`` rows of eight bits per byte, lowest bit first,
            matching Stim's ``sample(..., bit_packed=True)`` with shape
            ``(shots, ceil(checks / 8))``.

        Returns
        -------
        rows : ndarray of uint8, shape (shots, observables) or (shots, bits)
            Logical flips if ``logical_observables`` was given, or corrections in
            matrix column order otherwise. With ``bit_packed=True``, a row of n
            values uses ``ceil(n / 8)`` bytes.
        details : BatchDetails
            Returned as the second tuple element when ``details=True``.
            ``converged`` is a boolean array indicating whether each shot
            satisfies the detectors in ``proof_scope``. Other fields are
            ``None``.
        """
        return self._batch(syndromes, num_threads, self._observed, details, bit_packed)

    def batch_decode_correction(self, syndromes: Any, *, num_threads: int = 0, details: bool = False) -> Any:
        """Decode a batch of shots to corrections.

        Parameters
        ----------
        syndromes : array_like of uint8, shape (shots, checks)
            Binary syndromes of the original matrix, one shot per row.
        num_threads : int, default 0
            CPU threads, or ``0`` to choose automatically. On CUDA only 0
            and 1 are accepted.
        details : bool, default False
            Also return per-shot details, as in :meth:`batch_decode`.

        Returns
        -------
        corrections : ndarray of uint8, shape (shots, bits)
            Corrections in the column order of the matrix. Rejected when
            ``proof_scope`` is ``'logical_sector'``.
        details : BatchDetails
            Returned as the second tuple element when ``details=True``.
            ``converged`` indicates whether each correction satisfies the
            original syndrome.
        """
        return self._batch(syndromes, num_threads, False, details)

    @property
    def converged(self) -> bool:
        """Whether the last single shot satisfied the detectors in ``proof_scope``."""
        return getattr(self, "_converged", False)

    def decode(self, syndrome: Any, *, num_threads: int = 0) -> NDArray[np.uint8]:
        """Decode one shot.

        Parameters
        ----------
        syndrome : array_like of uint8, shape (checks,)
            One binary syndrome of the original matrix.
        num_threads : int, default 0
            CPU threads, or ``0`` to choose automatically.

        Returns
        -------
        ndarray of uint8, shape (observables,) or (bits,)
            Logical flips with ``logical_observables``, or the correction
            otherwise. Later calls do not change the array.

        Notes
        -----
        With ``num_threads=1``, paths or members in a window run sequentially
        on the calling thread. Otherwise they share multiple threads.
        :attr:`converged` then holds the shot's convergence flag.
        """
        row, self._converged = self._decode_pair(syndrome, num_threads, self._observed)
        return row

    def decode_correction(self, syndrome: Any, *, num_threads: int = 0) -> NDArray[np.uint8]:
        """Decode one shot to its correction.

        Parameters
        ----------
        syndrome : array_like of uint8, shape (checks,)
            One binary syndrome of the original matrix.
        num_threads : int, default 0
            CPU threads, as in :meth:`decode`.

        Returns
        -------
        ndarray of uint8, shape (bits,)
            Physical correction. Later calls do not change the array. Rejected
            when ``proof_scope`` is ``'logical_sector'``.
        """
        self._refuse_correction()
        row, self._converged = self._decode_pair(syndrome, num_threads, False)
        return row


_Session = TypeVar("_Session", bound="_StreamSession")


class _StreamSession:
    """The lifetime of one native live window session, shared by the window owners' sessions.

    A subclass opens the session on its decoder's native owner, then sets
    ``_generation`` and ``_decoder``. Every call names the generation, so a
    call of a closed session never reaches its successor. ``_native`` is the
    open session's native owner when a subclass caches it, None once closed.
    """

    # Reserve the fields before opening the native session. A first write
    # to an instance dictionary can allocate after start_stream succeeds.
    __slots__ = ("_decoder", "_native", "_generation")
    _decoder: Any
    _native: Any
    _generation: int

    def _owner(self) -> Any:
        if self._decoder is None:
            raise RuntimeError("window stream is closed")
        return self._decoder._native

    def close(self) -> None:
        """Close the session and release its decoder; calling close again has no effect."""
        decoder = getattr(self, "_decoder", None)  # construction can fail before the session opens
        if decoder is not None:
            decoder._native.stream_close(self._generation)
            self._decoder = self._native = None

    def __enter__(self: _Session) -> _Session:
        self._owner()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class WindowStream(_StreamSession):
    """Decode detector rounds incrementally and read results as windows complete.

    Call ``start_stream`` on a window decoder to open a stream for a fixed number of shots. ``next_rows`` lists the
    detectors of the next round, skipping empty rounds. ``push`` accepts their values, decodes any completed windows
    and returns their results. ``finish`` returns the final predictions::

        with decoder.start_stream(len(dets)) as stream:
            while stream.next_round is not None:
                for commit in stream.push(dets[:, stream.next_rows]):
                    ...  # commit["logical_delta"] holds the flips that this window adds
            predicted, satisfied = stream.finish()

    To time or schedule each step separately, use ``push_round``, ``decode_ready`` and ``pop_committed`` instead of
    ``push``. After each round, while ``decode_ready`` returns True, call ``pop_committed`` before pushing or decoding
    again.

    Rounds with the wrong shape, wrong order or values other than 0 and 1 are rejected and can be pushed again. Close
    the stream if decoding a window raises an error. On the CPU, ``decode_ready`` can instead be retried.
    Results stay valid after the stream is closed.
    """

    def __init__(self, decoder: SlidingWindowDecoder, shots: int, num_threads: int = 0,
                 publish_corrections: bool = True):
        if not isinstance(decoder, SlidingWindowDecoder):
            raise TypeError("decoder must be a SlidingWindowDecoder")
        # The binding closes the session again if the generation cannot be returned.
        shots = _integer(shots, "shots", minimum=1)
        try:
            self._generation = decoder._native.start_stream(shots, _integer(num_threads, "num_threads"),
                                                            bool(publish_corrections))
        except (RuntimeError, ValueError) as error:  # the CPU's refusal of too many shots, and CUDA's
            if not str(error).endswith(("exceeds the resolved chunk", "must be between 1 and chunk_shots")):
                raise
            automatic = decoder.chunk_shots is None and decoder._native.backend != "cuda"
            more = " (on more than four cores up to 256 for each)" if automatic else ""
            raise type(error)(f"a stream of {shots:,} shots is more than this decoder takes: open a stream for at most "
                              f"{decoder.resolved_chunk_shots:,} shots{more}, or decode the record "
                              f"with batch_decode") from None
        self._decoder = decoder
        # The open session's native owner, read directly by the per-round calls; None once closed, when
        # `_owner()` raises.
        self._native = decoder._native
        decoder._stream = weakref.ref(self)

    @property
    def shots(self) -> int:
        """Number of shots in the stream."""
        return cast(int, self._owner().stream_shots(self._generation))

    @property
    def next_round(self) -> int | None:
        """Next round to push, or None once all rounds are pushed."""
        return cast("int | None", (self._native or self._owner()).stream_next_round(self._generation))

    @property
    def next_rows(self) -> np.ndarray:
        """Detector indices expected by the next push, as ``int32``."""
        native = self._native or self._owner()
        number = native.stream_next_round(self._generation)
        rows: np.ndarray | None = self._decoder._round_rows.get(number)
        if rows is None:
            rows = self._decoder._round_rows[number] = native.stream_next_rows(self._generation)
        return rows.copy()

    @property
    def workspace_bytes(self) -> int:
        """Working memory of the stream in bytes, including GPU and transfer buffers on CUDA.

        The prepared windows and the decoders inside them are not counted.
        """
        return cast(int, self._owner().stream_workspace_bytes(self._generation))

    @property
    def row_capacity(self) -> int:
        """The number of detectors that the stream can hold at a time."""
        return cast(int, self._owner().stream_row_capacity(self._generation))

    def push(self, rows: Any) -> list[dict[str, Any]]:
        """Push detector values for ``next_round`` and decode any completed windows.

        Parameters
        ----------
        rows : array_like of uint8 or bool, shape (shots, len(next_rows))
            Detector values (0 or 1) for ``next_rows``, one row per shot.

        Returns
        -------
        list of dict
            Commit records for the decoded windows in order, in the format of
            ``pop_committed``. Empty when no window completed.

        Raises
        ------
        ValueError
            If all rounds were already pushed, or if ``rows`` has the wrong
            shape or values other than 0 and 1. Rejected rounds are ignored,
            so you can push the round again.

        Notes
        -----
        Close the stream if decoding a window raises an error.
        """
        commits: list[dict[str, Any]] = (self._native or self._owner()).stream_push(self._generation, rows)
        return commits

    def push_round(self, round: int, syndromes: Any) -> None:
        """Supply one detector round.

        Parameters
        ----------
        round : int
            Must match ``next_round``.
        syndromes : array_like of uint8, shape (shots, len(next_rows))
            Binary values for this round, one row per shot.
        """
        (self._native or self._owner()).stream_push_round(self._generation, _integer(round, "round"), syndromes)

    def decode_ready(self) -> bool:
        """Decode the next ready window. Return False if more rounds are needed."""
        ready: bool = (self._native or self._owner()).stream_decode_ready(self._generation)
        return ready

    def pop_committed(self) -> dict[str, Any]:
        """Pop and return the result of the window decoded by ``decode_ready``.

        Returns a dict with ``window`` (window index), ``columns`` (committed
        faults), ``corrections`` (shape ``(shots, len(columns))``, or 0 rows
        when ``publish_corrections=False``), ``logical_delta`` (added flips,
        shape ``(shots, observables)``), ``satisfied`` (one flag per shot) and
        ``final`` (True on the last window). ``satisfied`` stays True while all
        completed detectors in ``proof_scope`` are satisfied. ``finish``
        returns the final flags across all rounds.
        """
        commit: dict[str, Any] = (self._native or self._owner()).stream_pop_committed(self._generation)
        return commit

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the total logical flips and one satisfaction flag per shot.

        Each flag is True when all detectors in ``proof_scope`` are satisfied.
        Push all rounds and pop all window results first. The
        stream stays open until ``close``, and each call returns new arrays.
        """
        return cast("tuple[np.ndarray, np.ndarray]", self._owner().stream_finish(self._generation))


# Each constructor documents itself with its class docstring (one source).
_SlidingWindowPlan.__init__.__doc__ = _SlidingWindowPlan.__doc__
SlidingWindowDecoder.__init__.__doc__ = SlidingWindowDecoder.__doc__
WindowStream.__init__.__doc__ = WindowStream.__doc__
