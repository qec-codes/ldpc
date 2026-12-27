"""Wrap this package's decoder classes as a ``sinter`` adapter in ``SinterDecoder``.

Private module. :mod:`ldpc.sinter_decoder` re-exports and documents :class:`SinterDecoder`.

``SinterDecoder(Cls, **keywords)`` decodes each task with ``Cls`` and ``keywords``. From the task's detector error
model, each worker extracts the input required by the route (parity-check matrix, ``SectorModel``, or the model itself
when ``Vibe`` selects the route) and constructs ``Cls`` with its normal validation. Split errors in a model are joined
first. The parent validates transport keywords and problem-independent class keywords (``composed.check_keywords``).
Problem-dependent errors are raised in the worker when constructing ``Cls``.

The three BP classes and ``Vibe`` with ``method='full'`` decode on a matrix.
When ``method`` is omitted, ``Vibe`` selects its route from each task's model. Sector-passing configurations with
``passes`` register by pass count. ``SinterDecoder`` lists these names and the configurations that need an alias.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import pickle
from collections.abc import Mapping
from typing import Any

import numpy as np
import sinter

from .._decoders import composed as _composed, integer_formats as _integer_formats, quantization as _quantization
from .._sector.decoder import _note_worker_processes
from .compiled import _CompiledEnsembleDecoder, _EmptyLogicalDecoder, _memory_request, _repair_options, _task_matrices
from .join import join_errors

#: The decoder classes the adapter takes, by the name that its pickle and its metadata carry.
CLASS_NAMES = ("BpDecoder", "BpOsdDecoder", "BpLsdDecoder", "OsdDecoder", "LsdDecoder", "Vibe")
#: The registered names of the matrix routes: the three BP classes on a matrix, and ``Vibe``'s matrix ensemble by repair.
PLAIN_NAMES = {"BpLsdDecoder": "ldpc_bp_lsd", "BpOsdDecoder": "ldpc_bp_osd", "BpDecoder": "ldpc_bp"}
FULL_NAMES = {"lsd": "ldpc_vibe_full", "osd": "ldpc_vibe_full_osd", None: "ldpc_vibe_full_bp"}
#: The transport controls, private hooks: the shots of a call and, on the matrix routes alone, the task's matrix
#: (``compile_dem``'s merge) and a repair's share of an explicit memory allowance.
_MATRIX_TRANSPORT = ("_merge_duplicate_mechanisms", "_process_count", "_total_budget_bytes")
_HOOKS = ("_max_batch_shots", *_MATRIX_TRANSPORT)
#: A window, including the adapter's alternative source of round labels.
_COMPOSED = frozenset(_composed.WINDOW_KEYWORDS)
#: The deferred form of a sector model's door: the task's split, built in each worker.
_SPLIT = ("partition", "circuit")
#: The registered names of ``Vibe`` with its route left to the task's model, by repair. The route is the model's, so
#: the names carry none; the matrix route's own are ``ldpc_vibe_full``, ``ldpc_vibe_full_osd`` and
#: ``ldpc_vibe_full_bp``.
VIBE_NAMES = {"lsd": "ldpc_vibe", "osd": "ldpc_vibe_osd", None: "ldpc_vibe_bp"}


def _classes() -> dict[str, Any]:
    import ldpc

    return {name: getattr(ldpc, name) for name in CLASS_NAMES}


def _class_name(decoder_class: Any) -> str:
    """Return the name of a supported decoder class, or raise ``TypeError`` listing ``CLASS_NAMES``."""
    for name, cls in _classes().items():
        if decoder_class is cls:
            return name
    raise TypeError(f"SinterDecoder: the first argument must be one of the package's decoder classes "
                    f"({', '.join(CLASS_NAMES)}); got {decoder_class!r}")


def _matrix_route(name: str, keywords: dict[str, Any]) -> bool:
    """Return whether the configuration uses ``Vibe`` with ``method='full'`` or a BP class on a matrix, without a
    window, ``backend`` or split."""
    if "backend" in keywords or not _COMPOSED.isdisjoint(keywords):
        return False
    if name == "Vibe":
        return keywords.get("method") == "full"
    return (name in PLAIN_NAMES and keywords.get("method") in (None, "full")
            and not any(key in keywords for key in _SPLIT))


def _passes(keywords: dict[str, Any]) -> int:
    """Return ``keywords['passes']`` as an integer if set, or the default pass count of the sector recipe."""
    from ..recommended import _SECTOR_RECIPE

    passes = _integer_formats.whole_number(keywords.get("passes"))
    return len(_SECTOR_RECIPE["iterations_per_pass"]) if passes is None else passes


def _canonical(name: str, keywords: dict[str, Any]) -> dict[str, Any]:
    """Normalise ``keywords`` so equivalent configurations share one representation.

    Convert serialisable values to plain data (enums to names, tuples to lists) and ``backend='cpu'`` to ``'auto'``.
    Drop ``None`` values for window or split options and for parameters defaulting to ``None`` (including ``Vibe``
    route options). Name lookup, worker transport and ``configuration()`` all use the result."""
    from .._decoders import records as _records, vibe as _vibe

    absent = _COMPOSED | frozenset(_SPLIT) | (
        _vibe._none_defaults() if name == "Vibe" else
        frozenset(key for key, parameter in inspect.signature(_classes()[name]).parameters.items()
                  if parameter.default is None))
    if keywords.get("backend") == "cpu":
        keywords["backend"] = "auto"
    canonical = {}
    for key, value in keywords.items():
        if value is None and key in absent:
            continue
        try:
            canonical[key] = _records._plain(value)
        except TypeError:
            canonical[key] = value
    return canonical


def _registered_name(name: str, keywords: dict[str, Any], matrix: bool) -> str | None:
    """Return the built-in Sinter decoder name for a configuration, or ``None`` if it requires an alias.

    Matrix configurations without higher-order search are named by class and repair. Without windows,
    ``method='sector_passing'`` (for BP classes, or ``Vibe`` with LSD) is named by class and pass count, and ``Vibe``
    with ``method``, ``backend`` and split options omitted is named by repair."""
    repair = keywords.get("repair", "lsd")
    repair = repair if repair is None or isinstance(repair, str) else ""  # another value is refused by the class
    if matrix:
        from .._decoders.keywords import ORDER_KEYWORDS

        if not keywords.keys().isdisjoint(ORDER_KEYWORDS.get(name, ())):  # a positive order: the constructor drops 0
            return None
        return FULL_NAMES.get(repair) if name == "Vibe" else PLAIN_NAMES[name]
    family = "ldpc_vibe" if name == "Vibe" else PLAIN_NAMES.get(name)
    if family is None or not _COMPOSED.isdisjoint(keywords):
        return None
    method = keywords.get("method")
    if method == "sector_passing":
        if name == "Vibe" and repair != "lsd":
            return None
        if "passes" not in keywords:
            return f"{family}_sector"
        return f"{family}_{_passes(keywords)}_pass"
    if name != "Vibe" or method is not None or "backend" in keywords or any(key in keywords for key in _SPLIT):
        return None
    return VIBE_NAMES.get(repair)


def _checked_batch_cap_value(max_batch_shots: Any) -> int | None:
    """Return a validated ``_max_batch_shots``."""
    if max_batch_shots is None:
        return None
    value = _integer_formats.whole_number(max_batch_shots)
    if value is None:
        raise ValueError("_max_batch_shots must be an integer or None")
    if value < 1:
        raise ValueError("_max_batch_shots must be at least 1, or None")
    return value


def _data(value: Any) -> Any:
    """Snapshot keywords as plain data, retaining native enum types."""
    if isinstance(value, Mapping):
        return {key: _data(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_data(item) for item in value]
    if isinstance(value, np.generic):
        return _data(value.item())
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if type(value).__module__ == "ldpc._core" and hasattr(value, "name"):
        return {"_ldpc_enum": type(value).__name__, "name": value.name}
    raise TypeError("a keyword that is not plain data")


def _enum(record: dict[str, Any]) -> Any:
    """Restore encoded extension enums, leaving other mappings unchanged."""
    if set(record) != {"_ldpc_enum", "name"}:
        return record
    from .. import _core
    kind = getattr(_core, record["_ldpc_enum"], None)
    if kind is None or not hasattr(kind, "__members__"):
        raise ValueError("Sinter record names an unknown native enum")
    try:
        return kind.__members__[record["name"]]
    except KeyError as error:
        raise ValueError("Sinter record names an unknown native enum value") from error


def _sinter_partition(partition: Any, owner: str) -> Any:
    """Validate ``partition`` in the parent process for Sinter workers.

    Convert label sequences, mappings or ``_DetectorPartition`` instances to a list of ``0`` and ``1`` in detector
    order, or check that a callable rule is valid and picklable."""
    from .._sector.partition import _DetectorPartition, _binary_array, _check_rule

    if isinstance(partition, _DetectorPartition):
        partition = partition.labels
    if not callable(partition):
        if isinstance(partition, Mapping):
            if set(partition) != set(range(len(partition))):
                raise ValueError(f"{owner}: a partition mapping must cover exactly the detector ids 0..n-1")
            partition = [partition[detector] for detector in range(len(partition))]
        return _binary_array(partition, "partition labels", 1).tolist()
    try:
        pickle.loads(pickle.dumps(partition))
    except Exception:  # noqa: BLE001 - every pickling failure is the one refusal
        raise ValueError(f"{owner}: a partition rule must pickle for the sinter workers: pass a module-level "
                         f"function (a lambda or a local function does not pickle)") from None
    _check_rule(partition, f"{owner}: ")  # the model's own check, here in the parent, before any worker calls it
    return partition


class SinterDecoder(sinter.Decoder):
    """Wrap a decoder class for Sinter so each task is decoded with ``decoder_class(problem, **keywords)``.

    >>> from ldpc import Vibe
    >>> from ldpc.sinter_decoder import SinterDecoder, sinter_decoders
    >>> custom_decoders = sinter_decoders(SinterDecoder(Vibe))
    >>> sorted(custom_decoders)
    ['ldpc_vibe']

    Pass the dictionary to ``sinter.collect``. If Sinter splits errors in a task's detector error model, the
    decoder rejoins them.

    Parameters
    ----------
    decoder_class : class
        ``Vibe``, ``BpDecoder``, ``BpOsdDecoder``, ``BpLsdDecoder``,
        ``OsdDecoder`` or ``LsdDecoder``.
    num_threads : int, default=1
        Decoding threads per worker. Sinter already runs one process per worker.
    partition : optional
        Custom two-sector partition, in any form accepted by ``SectorModel.from_dem``.
        A callable must be defined at module level so workers can import it.
    circuit : stim.Circuit, optional
        Reference circuit for the task (only detector and observable counts are
        checked). Its gates identify X and Z checks when the model does not. Error
        probabilities still come from the task, so one circuit serves every noise rate.
    **keywords
        Keyword arguments for ``decoder_class``. Sliding-window decoding reads rounds
        from the third detector coordinate or from ``detector_rounds``.

    Raises
    ------
    TypeError
        If ``decoder_class`` is not a supported class, or receives an unknown keyword.
    ValueError
        If a keyword has a value that the class or Sinter's workers cannot use.

    Notes
    -----
    ``name`` is the standard Sinter decoder name, or ``None`` if you must supply an
    alias in ``sinter_decoders(aliases=...)``.

    ``Vibe`` selects its method from each task's model, just like ``Vibe(dem)``. It
    defaults to ``member_cutoff='complete_round'`` unless overridden, keeping runs
    reproducible. For unresolved shots, Sinter still scores the returned predictions
    as usual.

    Invalid keywords are rejected at construction when they can be checked without a
    model, and in the worker otherwise.
    """

    def __init__(self, decoder_class: Any, /, **keywords: Any) -> None:
        from .._decoders import vibe as _vibe

        name = _class_name(decoder_class)
        if "time_coordinate" in keywords:
            raise TypeError("SinterDecoder takes detector_rounds= for window labels, got time_coordinate=")
        self.decoder_class: str = name
        self._record: dict[str, Any] | None = None
        if name == "Vibe":
            _vibe.refuse_ensemble_enums(keywords)
        else:
            from .._decoders.keywords import drop_ldpc2_order_zero, refuse_unknown_keywords

            drop_ldpc2_order_zero(keywords, decoder_class._ldpc_spec.kind)
            refuse_unknown_keywords(name, keywords)
        keywords = _canonical(name, keywords)
        self._route = _ClassRoute(name, keywords)
        if name == "Vibe":
            # A sector model's split is the task's, not a keyword of Vibe: the record names it by a digest of the labels
            # or the circuit, and a rule by its name.
            split = self._route.configuration()
            self._record = _vibe._snapshot({**keywords, **{key: split[key] for key in _SPLIT if key in keywords}})

    @property
    def name(self) -> str | None:
        """Standard Sinter name, or ``None`` if an alias is required in ``sinter_decoders(aliases=...)``."""
        return self._route.name

    def configuration(self) -> dict[str, Any]:
        """Return the class and keywords of this decoder as a JSON-serialisable dict.

        :meth:`from_configuration` reconstructs the decoder from this dictionary. A
        sector split is recorded by digest (``partition`` labels or ``circuit``) or by
        function name.

        Returns
        -------
        dict
            Recorded class and keywords, plus ``'decoder'`` with the Sinter name if present.

        Raises
        ------
        ValueError
            If a keyword value is not plain data.
        """
        if self._record is None:
            record: dict[str, Any] = self._route.configuration()
            return record
        from .._decoders import records as _records

        keywords = _records._record_of(self._record)
        if keywords.get("backend") == "cuda" and "member_cutoff" not in keywords:
            keywords["member_cutoff"] = "complete_round"
        return keywords if self.name is None else {"decoder": self.name, **keywords}

    @classmethod
    def from_configuration(cls, configuration: Any) -> SinterDecoder:
        """Rebuild a Sinter decoder from a :meth:`configuration` dictionary or JSON file.

        Parameters
        ----------
        configuration : dict or str or os.PathLike
            Configuration dictionary, or path to a JSON file containing it. Records
            created with ``partition`` or ``circuit`` store only a digest or function
            name and are rejected. Pass the split to :class:`SinterDecoder` directly.

        Returns
        -------
        SinterDecoder
            A decoder with the recorded class and keywords.

        Raises
        ------
        TypeError
            If ``configuration`` is neither a dictionary with string keys nor a path.
        ValueError
            If the record is for another decoder or contains an invalid keyword.
        OSError, json.JSONDecodeError
            If the file cannot be read or is not valid JSON.
        """
        from .._decoders import records as _records

        record, declared = _records.load_configuration(configuration, sinter=True)
        name = record.pop("decoder_class", "Vibe")
        if not isinstance(name, str) or name not in CLASS_NAMES:
            raise ValueError(f"unknown decoder_class {name!r}")
        if name == "Vibe":
            keywords = record
        else:
            nested = record.pop("keywords", {})  # a class's own record holds its keywords beside its name
            if not isinstance(nested, Mapping) or not all(isinstance(key, str) for key in nested):
                raise ValueError(f"{name} configuration needs a keywords mapping with string keys")
            keywords = dict(nested)
            for key, value in record.items():
                if key in keywords:
                    raise ValueError(f"duplicate configuration keyword {key!r}")
                if value is not None:
                    keywords[key] = value
        _records.refuse_named_split("", f"SinterDecoder({name}, ...)", keywords, _SPLIT)
        decoder = cls(_classes()[name], **keywords)
        built = decoder.name or decoder.decoder_class
        if declared not in (None, built, decoder.decoder_class):
            raise ValueError(f"the record names the decoder {declared!r}, but its keywords build {built!r}")
        return decoder

    def __repr__(self) -> str:
        if "_route" not in self.__dict__:  # a construction that raised
            return "<SinterDecoder, not constructed>"
        record = self._route.configuration()  # what the route runs, which every decoder can describe
        body = ", ".join(f"{key}={value!r}" for key, value in sorted(record.items()) if key != "decoder_class")
        return f"SinterDecoder({self.decoder_class}, {body})"

    def __eq__(self, other: Any) -> bool:
        # Two adapters are one decoder when they build the same route and keep the same record.
        if not isinstance(other, SinterDecoder):
            return NotImplemented
        return (self.decoder_class == other.decoder_class and bool(self._route == other._route)
                and self.configuration() == other.configuration())

    def __hash__(self) -> int:
        return hash((self.decoder_class, hash(self._route)))

    def compile_decoder_for_dem(self, *, dem: Any) -> sinter.CompiledDecoder:
        """Compile a decoder for ``dem``, once per task inside a worker."""
        return self._route.compile_decoder_for_dem(dem=dem)


class _ClassRoute(sinter.Decoder):
    """Hold validated ``SinterDecoder`` settings and build ``decoder_class`` for each task in the worker process."""

    def __init__(self, name: str, keywords: dict[str, Any]) -> None:
        from ..window import _round_labels

        owner = f"SinterDecoder({name})"
        keywords = dict(keywords)
        for key in keywords:
            if "_" + key in _HOOKS:
                raise TypeError(f"SinterDecoder() got an unexpected keyword {key!r}")
        matrix = _matrix_route(name, keywords)
        self._matrix = matrix
        self.name = _registered_name(name, keywords, matrix)
        threads = keywords.pop("num_threads", 1)
        if (_integer_formats.whole_number(threads) or 0) < 1:
            raise ValueError(f"{owner}: num_threads must be a positive integer; got {threads!r}")
        cap = _checked_batch_cap_value(keywords.pop("_max_batch_shots", None))
        transport = {key: keywords.pop(key) for key in _MATRIX_TRANSPORT if key in keywords}
        if transport and not matrix:
            raise ValueError(f"{owner}: {', '.join(f'{key}=' for key in transport)} configure a matrix route's "
                             f"transport (Vibe with method='full', and BpLsdDecoder, BpOsdDecoder and BpDecoder on the "
                             f"task's matrix, each with no window or backend); omit them")
        if not isinstance(transport.get("_merge_duplicate_mechanisms", True), (bool, np.bool_)):
            raise ValueError("_merge_duplicate_mechanisms must be a boolean")
        rounds = keywords.pop("detector_rounds", None)
        if rounds is not None:
            if keywords.get("window") is None:
                raise ValueError(f"{owner}: detector_rounds= labels a window's rounds, so name window=")
            rounds = _round_labels(rounds)
        partition, circuit = (keywords.pop(key, None) for key in _SPLIT)
        named = [f"{key}=" for key, value in zip(_SPLIT, (partition, circuit)) if value is not None]
        cls = _classes()[name]
        kind = _composed.route_problem(cls, keywords)
        if kind == "pcm" and named:
            raise ValueError(f"{owner}: partition= and circuit= split a sector model, and this route takes "
                             f"the task's matrix; omit them")
        problem = [key for key in _composed.PROBLEM_FIELDS if key in keywords]
        if kind == "pcm" and problem:
            raise ValueError(f"{owner}: {', '.join(f'{key}=' for key in problem)}: each task's detector error model "
                             f"supplies its matrix's priors and observables; omit them")
        rule = None
        if callable(partition):
            rule, partition = _sinter_partition(partition, owner), None
        elif partition is not None:
            partition = _sinter_partition(partition, owner)
        # The class's refusals that read no problem, raised here by its door's own helpers in its own words; those
        # that read the task's model come from the worker that builds the class on it, each naming the spelling the
        # caller typed.
        _composed.check_keywords(cls, keywords, kind, rounds_supplied=keywords.get("window") is not None)
        bits = keywords.get("fractional_bits")
        for count in bits if isinstance(bits, (list, tuple)) else [bits]:
            _integer_formats.checked_option(owner, count)
        if matrix:
            # A repair's share of an explicit allowance, which each worker resolves at compilation.
            repairs = name != "BpDecoder" and keywords.get("repair", "lsd") is not None
            memory = _memory_request(repairs, transport.pop("_process_count", None),
                                     transport.pop("_total_budget_bytes", None))
        if name == "Vibe" and "member_cutoff" not in keywords:
            # Sinter collections are reproducible: an omitted member_cutoff is the complete round.
            keywords["member_cutoff"] = "complete_round"
        try:
            data = _data(keywords)
        except TypeError:
            raise ValueError(f"{owner}: every keyword travels to the sinter workers as plain data (numbers, strings, "
                             f"sequences and the package's enums)") from None
        self.decoder_class = name
        state = dict(decoder_class=name, keywords=data, num_threads=int(threads),
                     detector_rounds=rounds, partition=partition,
                     circuit=None if circuit is None else str(circuit))
        # A record names a hook only where the call does.
        if cap is not None:
            state["_max_batch_shots"] = cap
        if matrix:
            state.update({key: False for key, value in transport.items() if not value}, **memory)
        self._state = json.dumps(state, allow_nan=False, sort_keys=True)
        self._partition_rule = rule  # by reference: the pickled adapter carries the module-level function
        precision = keywords.get("precision")
        if precision in _integer_formats.INTEGER_PRECISIONS:
            _quantization.sinter_parent_line(owner, precision, keywords.get("fractional_bits"))

    def configuration(self) -> dict[str, Any]:
        state = json.loads(self._state)
        if self.name is not None:
            state["decoder"] = self.name
        split = state["partition"] if self._partition_rule is None else self._partition_rule
        if split is not None:
            from .._decoders.records import split_entry

            state["partition"] = split_entry(split)
        if state["circuit"] is not None:
            state["circuit"] = "sha256:" + hashlib.sha256(state["circuit"].encode()).hexdigest()
        return state

    def __repr__(self) -> str:
        return f"<route: {self._state}>"

    def __eq__(self, other: Any) -> bool:
        return (isinstance(other, _ClassRoute) and self._state == other._state
                and self._partition_rule is other._partition_rule)

    def __hash__(self) -> int:
        return hash(self._state)

    def compile_decoder_for_dem(self, *, dem: Any) -> sinter.CompiledDecoder:
        _note_worker_processes()
        with _quantization.worker_scope():
            return self._compile_for_dem(dem)

    def _compile_for_dem(self, dem: Any) -> sinter.CompiledDecoder:
        from ..window import detector_rounds_from_coordinates

        dem = join_errors(dem)
        state = json.loads(self._state, object_hook=_enum)
        cls = _classes()[state["decoder_class"]]
        keywords = dict(state["keywords"])
        rounds = state["detector_rounds"]
        if rounds is None and keywords.get("window") is not None:
            rounds = detector_rounds_from_coordinates(dem, time_coordinate=2)
        if rounds is not None:
            keywords["detector_rounds"] = rounds
        kind = _composed.route_problem(cls, keywords)
        partition = state["partition"] if self._partition_rule is None else self._partition_rule
        left = kind is None  # Vibe with its route left to the task's model
        if kind is None:
            kind = "dem" if partition is None and state["circuit"] is None else "sector"
        model = None
        task_split: dict[str, Any] = {}  # the split Vibe reads the task's model with (problems.task_split)
        if kind not in ("pcm", "dem"):
            from .._decoders import problems as _problems

            split: dict[str, Any] = dict(partition=partition)
            if state["circuit"] is not None:
                import stim

                split["circuit"] = circuit = stim.Circuit(state["circuit"])
                size = circuit.num_detectors, circuit.num_observables
                if size != (dem.num_detectors, dem.num_observables):
                    raise ValueError(f"SinterDecoder({state['decoder_class']}): circuit= has {size[0]} detectors and "
                                     f"{size[1]} observables, and the task's detector error model has "
                                     f"{dem.num_detectors} and {dem.num_observables}: pass the task's own circuit")
            if left and partition is None:
                # Vibe on the task's model read with the split decides its route as Vibe(circuit) does (where the
                # split classifies nothing, the automatic split's rules, docs/sector_passing.md).
                kind, task_split = "dem", {key: value for key, value in split.items() if key != "partition"}
            else:
                # A route word takes its automatic split where the schemas classify nothing, as at the class door.
                model = _problems.worker_model(f"SinterDecoder({state['decoder_class']})", keywords, dem, **split)
        offsets, budget = (None, None), None

        def undecoded(call: Any) -> sinter.CompiledDecoder:
            """Validate keywords via ``call()`` and return an empty-prediction decoder for a task with no observables.

            Any ``TypeError`` from an unsupported keyword propagates, while problem-specific errors are ignored."""
            try:
                call()
            except TypeError:
                raise
            except Exception:  # noqa: BLE001 - whatever else the class raises, it raises about the problem
                pass
            return _EmptyLogicalDecoder()

        if kind == "pcm":
            matrices = _task_matrices(dem, state.get("_merge_duplicate_mechanisms", True))
            observables = matrices.observable_count

            def build() -> tuple[Any, dict[str, Any] | None]:
                options, share = _repair_options(keywords, {key: state[key] for key in ("_process_count",
                                                                                        "_total_budget_bytes")
                                                            if key in state})
                return cls(matrices.check_matrix, channel_probs=matrices.channel_probs,
                           logical_observables=matrices.logical_observables, **options), share
            if observables == 0:
                return undecoded(build)
            owner, budget = build()
            offsets = matrices.detector_offset, matrices.logical_offset
        elif kind == "dem":
            from .._decoders.problems import task_split as reading

            observables = dem.num_observables

            def on_dem() -> Any:
                with reading(dem, task_split):
                    return cls(dem, **keywords)
            if observables == 0:
                return undecoded(on_dem)
            owner = on_dem()
        else:
            observables = model.observable_count
            if observables == 0:
                return undecoded(lambda: cls(model, **keywords))
            owner = cls(model, **keywords)
        # A sector model and a model the class reads whole own their offsets.
        return _CompiledEnsembleDecoder(
            decoder=owner, detector_offset=offsets[0], logical_offset=offsets[1], num_threads=state["num_threads"],
            max_batch_shots=state.get("_max_batch_shots"), memory_budget=budget)


# The constructor documents itself with its class docstring (one source).
SinterDecoder.__init__.__doc__ = SinterDecoder.__doc__


SinterDecoder.__module__ = "ldpc.sinter_decoder"
