"""Build the Python decoder classes from the native registration table.

Each ``(central_name, dtype)`` in ``src_python/module/decoder_specs.inc`` selects one native class. This module installs
the five single decoders by name and the three matrix ensemble engines under private names. ``ldpc.Vibe`` chooses the
engine for a matrix. Circuits and windows can use a composed decoder.

``capabilities`` validates the native rows, ``construct`` builds one native decoder, and ``keywords`` defines the
keyword table shared by validation and generated docstrings.
"""

from __future__ import annotations

import copy
import inspect
import textwrap
from abc import ABCMeta
from functools import cache
from types import ModuleType
from typing import Any, Container, Mapping

from . import ensemble_checks as _ensemble_checks
from .capabilities import DecoderCapability, available_decoder_capabilities
from .construct import _backend_lanes, _construct
from .keywords import (_DUPLICATE_SPELLINGS, _HOOKS, _KEYWORDS, ORDER_KEYWORDS, _PRECISIONS, _PRIVATE_KEYWORDS, _SOLVER_REFUSED,
                       default_budget, named_constructor)
from .resolve import CentralDecoderSpec, _lane_keywords


def _decoder_support_matrix(native_core: ModuleType) -> dict[str, dict[str, Any]]:
    """Return independent capability data for each registered central class.

    ``supported_precisions`` lists the formats the class accepts. See
    ``ldpc.capabilities()`` for the CPU SIMD objects.
    """
    capabilities = available_decoder_capabilities(native_core)
    matrix: dict[str, dict[str, Any]] = {}
    for row in capabilities:
        report = matrix.get(row.central_name)
        if report is None:
            report = {
                "public_name": f"ldpc.{row.central_name}",
                "backend": "cpu",
                "kind": row.kind,
                # Filled in below from the central spec, which is the one
                # place that knows which precisions a class resolves.
                "supported_precisions": [],
                "supported_schedules": list(row.schedules),
                "supported_postprocess_methods": list(row.postprocess_methods),
            }
            if row.report_supported_pairs:
                report["supported_pairs"] = [
                    {"schedule": schedule, "check_updates": list(updates)}
                    for schedule, updates in row.schedule_check_updates
                ]
            if row.ensemble_shape:
                axis_names = {"SerialHorizontalCheckwise": "horizontal",
                              "SerialVerticalBitwise": "vertical"}
                report["supported_axes"] = [axis_names[name] for name in axis_names if name in row.schedules]
                report["supported_message_precisions"] = list(row.ensemble_precision_rules)
                report["int16_axis_rule"] = (
                    "single_axis_only" if row.ensemble_precision_rules["Int16"]["member_axis_rule"] == "uniform"
                    else "mixed_or_uniform")
            matrix[row.central_name] = report
    for spec in central_decoder_specs(native_core):
        matrix[spec.name]["supported_precisions"] = list(spec.precisions)
    for row in capabilities:
        if row.cuda_bound_name:
            report = matrix[row.central_name].setdefault(
                "cuda", {"supported_precisions": [], "selection": "backend='cuda'"}
            )
            report["supported_precisions"].extend(row.cuda_precisions)
            rules = copy.deepcopy(row.cuda_precision_rules)
            report.setdefault("precision_rules", {}).update(rules)
            report["product_sum_requires_approximate_math"] = any(
                rule["product_sum_requires_approximate_math"] for rule in report["precision_rules"].values())
            for precision in ("i16", "i8"):
                report[f"{precision}_schedules"] = [pair["schedule"] for pair in
                    report["precision_rules"].get(precision, {}).get("supported_pairs", ())]
    return matrix


def _named(options: dict[str, Any], **named: Any) -> dict[str, Any]:
    """Copy non-``None`` keyword arguments into ``options``.

    Omitted arguments (``None``) are left out so the underlying default
    applies as if they were absent from the signature.
    """
    options.update((key, value) for key, value in named.items() if value is not None)
    return options


def _single_problem(cls: Any, problem: Any, named: dict[str, Any], options: Mapping[str, Any]) -> Any:
    """Return the matrix that a single decoder class decodes.

    A matrix is returned as given without importing model modules. A circuit, detector error model or ``SectorModel``
    is converted to its whole matrix, and ``named`` receives its priors and observables."""
    from . import problems as _problems, vibe as _vibe

    owner = cls._ldpc_spec.name
    _problems.refuse_split_keywords(owner, options)
    kind = _problems.problem_kind(problem)
    if kind is None:
        return problem
    if kind == "SectorModel":
        _vibe.refuse_model_fields(owner, named)
        _problems.refuse_signed_parent_matrix(owner, problem)
        return _problems.whole_parents(problem, named)
    return _problems.whole_model(owner, kind, problem, named, owner)


def solver_door(owner: str, options: dict[str, Any], words: tuple[Any, ...]) -> Any:
    """Reject ``layered`` on ``LsdDecoder`` and ``OsdDecoder`` before reading the problem, then validate the window
    arguments and return the window."""
    from . import composed as _composed

    if "layered" in options:  # a solver has no BP stage
        raise TypeError(f"{owner}: 'layered' selects nothing on a standalone solver")
    return _composed.window_of(owner, *words)


def _new_bp(
    cls: Any,
    problem: Any,
    *,
    method: str | None = None,
    passes: int | None = None,
    iterations_per_pass: Any = None,
    partition: Any = None,
    prior_policy: Any = None,
    hard_reweight_weight: float | None = None,
    channel_probs: Any = None,
    channel_llrs: Any = None,
    precision: str = "f32",
    schedule: Any = None,
    check_update: Any = None,
    layered: bool | None = None,
    layers: Any = None,
    backend: str = "auto",
    max_iterations: int | None = None,
    logical_observables: Any = None,
    fractional_bits: int | str | None = None,
    detector_rounds: Any = None,
    window: int | None = None,
    commit: int | None = None,
    rounds: int | None = None,
    **options: Any,
) -> Any:
    """Construct a BP decoder on the whole matrix. ``named_constructor`` handles ``method='sector_passing'``."""
    from . import composed as _composed

    owner = cls._ldpc_spec.name
    max_iterations = default_budget(max_iterations)
    detector_rounds = _composed.default_rounds(owner, problem, detector_rounds, window)
    window = _composed.window_of(owner, detector_rounds, window, commit, rounds,
                                 options.pop("_window_chunk_shots", None))
    named = {"channel_probs": channel_probs, "channel_llrs": channel_llrs, "logical_observables": logical_observables}
    problem = _single_problem(cls, problem, named, options)
    if window is not None:
        named.update(precision=precision, schedule=schedule, check_update=check_update,
                     layered=layered,
                     layers=layers, backend=backend, max_iterations=max_iterations, fractional_bits=fractional_bits)
        return _composed.single_window(owner, "bp", None, problem, named, options, window)
    return _construct(
        cls,
        problem,
        channel_probs=named["channel_probs"],
        channel_llrs=named["channel_llrs"],
        precision=precision,
        schedule=schedule,
        layered=layered,
        layers=layers,
        backend=backend,
        max_iterations=max_iterations,
        logical_observables=named["logical_observables"],
        fractional_bits=fractional_bits,
        options=_named(options, check_update=check_update),
    )


def _new_bp_repair(
    cls: Any,
    problem: Any,
    *,
    method: str | None = None,
    passes: int | None = None,
    iterations_per_pass: Any = None,
    partition: Any = None,
    prior_policy: Any = None,
    hard_reweight_weight: float | None = None,
    channel_probs: Any = None,
    channel_llrs: Any = None,
    precision: str | None = None,
    schedule: Any = None,
    check_update: Any = None,
    layered: bool | None = None,
    layers: Any = None,
    backend: str = "auto",
    max_iterations: int | None = None,
    logical_observables: Any = None,
    fractional_bits: int | str | None = None,
    detector_rounds: Any = None,
    window: int | None = None,
    commit: int | None = None,
    rounds: int | None = None,
    **options: Any,
) -> Any:
    """Construct a BP-and-repair decoder on the whole matrix. ``named_constructor`` handles sector passing."""
    from . import composed as _composed, keywords as _keywords, problems as _problems, vibe as _vibe

    owner = cls._ldpc_spec.name
    _keywords.refuse_refinement_value(owner, options, cls._ldpc_spec.pipeline)
    max_iterations = default_budget(max_iterations)
    detector_rounds = _composed.default_rounds(owner, problem, detector_rounds, window)
    window = _composed.window_of(owner, detector_rounds, window, commit, rounds,
                                 options.pop("_window_chunk_shots", None))
    named = {"channel_probs": channel_probs, "channel_llrs": channel_llrs, "logical_observables": logical_observables}
    kind = _problems.problem_kind(problem)
    if kind == "SectorModel":
        _problems.refuse_split_keywords(owner, options)
        _vibe.refuse_model_fields(owner, named)
        _problems.refuse_signed_parent_matrix(owner, problem)
        if window is None:
            problem = _problems.whole_parents(problem, named)
    else:
        problem = _single_problem(cls, problem, named, options)
    if window is not None:
        named.update(precision=precision, schedule=schedule, check_update=check_update,
                     layered=layered,
                     layers=layers, backend=backend, max_iterations=max_iterations, fractional_bits=fractional_bits)
        repair = "lsd" if cls._ldpc_spec.pipeline == "bp_lsd" else "osd"
        return _composed.single_window(owner, "bp", repair, problem, named, options, window)
    return _construct(
        cls,
        problem,
        channel_probs=named["channel_probs"],
        channel_llrs=named["channel_llrs"],
        precision="f32" if precision is None else precision,
        schedule=schedule,
        layered=layered,
        layers=layers,
        backend=backend,
        max_iterations=max_iterations,
        logical_observables=named["logical_observables"],
        fractional_bits=fractional_bits,
        options=_named(options, check_update=check_update),
    )


def _new_ensemble(
    cls: Any,
    problem: Any,
    *,
    channel_probs: Any = None,
    channel_llrs: Any = None,
    precision: str = "f32",
    schedule: Any = None,
    layered: bool | None = None,
    layers: Any = None,
    backend: str = "auto",
    max_iterations: int | None = None,
    logical_observables: Any = None,
    fractional_bits: int | str | None = None,
    members: Any = None,
    ensemble_size: int | None = None,
    correction_limit: int | None = None,
    axes: Any = None,
    seed: int | None = None,
    **options: Any,
) -> Any:
    """Construct an ensemble decoder. See the class documentation."""
    correction_limit = _ensemble_checks.correction_limit(correction_limit, members, ensemble_size, axes)
    max_iterations = default_budget(max_iterations)
    return _construct(
        cls,
        problem,
        channel_probs=channel_probs,
        channel_llrs=channel_llrs,
        precision=precision,
        schedule=schedule,
        layered=layered,
        layers=layers,
        backend=backend,
        max_iterations=max_iterations,
        logical_observables=logical_observables,
        fractional_bits=fractional_bits,
        members=members,
        correction_limit=correction_limit,
        options=_named(options, ensemble_size=ensemble_size,
                       axes=axes, seed=seed),
    )


def _new_post(
    cls: Any,
    problem: Any,
    *,
    channel_probs: Any = None,
    channel_llrs: Any = None,
    precision: str = "f32",
    backend: str = "auto",
    logical_observables: Any = None,
    detector_rounds: Any = None,
    window: int | None = None,
    commit: int | None = None,
    rounds: int | None = None,
    **options: Any,
) -> Any:
    """Construct a standalone order-0 solver. See the class documentation."""
    from . import composed as _composed

    owner = cls._ldpc_spec.name
    # Not keywords of a solver, which has no BP stage and no fixed-point store: one given meets its named refusal
    # (``layers`` in _construct, ``fractional_bits`` in _resolved_precision, or the window's).
    layers = options.pop("layers", None)
    fractional_bits = options.pop("fractional_bits", None)
    detector_rounds = _composed.default_rounds(owner, problem, detector_rounds, window)
    window = solver_door(owner, options, (detector_rounds, window, commit, rounds,
                                 options.pop("_window_chunk_shots", None)))
    named = {"channel_probs": channel_probs, "channel_llrs": channel_llrs, "logical_observables": logical_observables}
    problem = _single_problem(cls, problem, named, options)
    if window is not None:
        named.update(precision=precision, layers=layers, backend=backend, fractional_bits=fractional_bits)
        family = {"LsdDecoder": "lsd", "OsdDecoder": "osd"}[owner]
        return _composed.single_window(owner, family, None, problem, named, options, window)
    return _construct(
        cls,
        problem,
        channel_probs=named["channel_probs"],
        channel_llrs=named["channel_llrs"],
        precision=precision,
        layered=None,
        layers=layers,
        backend=backend,
        logical_observables=named["logical_observables"],
        fractional_bits=fractional_bits,
        options=options,
    )


_SUMMARIES = {
    "bp": "Belief propagation",
    "osd": "Order-0 ordered-statistics decoding",
    "lsd": "Order-0 localised-statistics decoding",
    "bp_osd": "Belief propagation with order-0 OSD repair",
    "bp_lsd": "Belief propagation with order-0 LSD repair",
}

_TAIL_DOC = """Returns
-------
decoder
    ``decode`` takes one syndrome and ``batch_decode`` one per row. They return
    the observable flips where there are observables, corrections otherwise.
    ``converged`` tells whether the last shot was solved, and
    ``batch_decode(..., details=True)`` which shots of a batch were.{soft}

Raises
------
TypeError
    A keyword that this class, precision or backend does not take.
ValueError or RuntimeError
    A value or combination it refuses.

Notes
-----
"""

#: The engines' names of ``repair_memory``, one a backend.
_MEMORY_LIMITS = frozenset({"repair_pool_budget_bytes", "repair_workspace_budget_bytes"})

_Lanes = list[tuple[str, str, Any]]


def _class_keywords(spec: CentralDecoderSpec, constructor: Any) -> tuple[set[str], _Lanes, frozenset[str]]:
    """Return the parameter names of *constructor*, the ``(backend, precision, native_class)`` triples, and all
    public keywords accepted by the class, excluding duplicate spellings and private hooks."""
    lanes = [(label, precision, lane) for cuda, label in ((False, "CPU"), (True, "CUDA"))
             for precision, lane in _backend_lanes(spec, cuda).items()]
    taken = {key for _, _, lane in lanes for key in (_lane_keywords(lane) or {})}
    hidden = {"cls", "options", "pcm", *_DUPLICATE_SPELLINGS, *_PRIVATE_KEYWORDS}
    if not spec.is_ensemble:
        hidden |= _HOOKS
        taken |= {"repair_memory"} if taken & _MEMORY_LIMITS else set()
    if not spec.has_bp:
        hidden.update(_SOLVER_REFUSED)
    named = {*inspect.signature(constructor).parameters, *ORDER_KEYWORDS.get(spec.name, ())}
    return named, lanes, frozenset((named | taken) - hidden)


def _central_docstring(spec: CentralDecoderSpec, named: Container[str], lanes: _Lanes, keywords: Container[str]) -> str:
    """Build a public class docstring from ``_KEYWORDS``, noting any backend or precision limits on forwarded
    keywords."""
    entries: tuple[list[str], list[str]] = ([], [])
    for row in _KEYWORDS:
        if row.name not in keywords:
            continue
        header = f"{row.name} : {row.type.replace('{precisions}', '{' + ', '.join(map(repr, spec.precisions)) + '}')}"
        if row.default is not None:
            header += f", default={row.default}" if row.default else ", optional"
        text = row.text
        if row.name == "problem":
            text += " A SectorModel is decoded as one matrix and needs probabilities of at most 1/2"
            text += "; ``method='sector_passing'`` keeps its split." if spec.has_bp else "."
        if row.name == "precision" and not spec.has_bp:
            text = "Number format of the solver, ``'f32'`` by default."
        native = _MEMORY_LIMITS if row.name == "repair_memory" else {row.name}
        taken = [(label, precision) for label, precision, lane in lanes
                 if not native.isdisjoint(_lane_keywords(lane) or {})]
        if row.name not in named and len(taken) < len(lanes):
            # Per backend: its label alone when every precision there takes it.
            groups = []
            for label in ("CPU", "CUDA"):
                ours = [precision for precision in spec.precisions if (label, precision) in taken]
                every = [precision for name, precision, _ in lanes if name == label]
                if ours:
                    groups.append(label if len(ours) == len(every) else f"{label} {', '.join(ours)}")
            text += " Only on " + " and on ".join(groups) + "."
        entries[row.tier - 1].append(header + "\n" + textwrap.fill(
            text, 79, initial_indent="    ", subsequent_indent="    ",
            break_long_words=False, break_on_hyphens=False))
    inputs = "a parity-check matrix, a Stim circuit, a SectorModel"
    body = [textwrap.fill(f"{_SUMMARIES[spec.kind]} on {inputs} or a detector error model.", 79), "",
            ">>> import ldpc", f">>> decoder = ldpc.{spec.name}([[1, 1, 0], [0, 1, 1]], channel_probs=0.05)",
            ">>> decoder.decode([1, 0])", "array([1, 0, 0], dtype=uint8)", ""]
    entries[0].append("**options\n    Additional keywords appear in the sections below.")
    for title, lines in zip(("Parameters", "Other Parameters"), entries):
        if lines:
            body += [title, "-" * len(title), *lines, ""]
    notes = "``docs/options.md`` explains the options."
    soft = ""
    if not spec.has_bp:
        notes = ("It takes no BP option: ``layered`` is refused, and ``layers`` and ``fractional_bits`` "
                 "other than ``None``. " + notes)
        soft = """
    Pass a shot's own reliabilities as ``decode(syndrome, llrs=row)`` or
    ``batch_decode(syndromes, llrs=rows)``, one log((1 - p) / p) a column.
    Without ``llrs`` the priors are used. ``refinement`` always needs the priors."""
    return "\n".join(body) + "\n" + _TAIL_DOC.replace("{soft}", soft) + textwrap.fill(
        notes, 79, break_long_words=False, break_on_hyphens=False) + "\n"


def _documented_init(doc: str) -> Any:
    """Return an ``__init__`` with the class docstring for ``help()``.

    ``__new__`` returns a native decoder that is not a subclass of the
    central class, so Python never calls ``__init__``.
    """
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        pass

    __init__.__doc__ = doc
    return __init__


def central_decoder_specs(
    native_core: ModuleType,
) -> tuple[CentralDecoderSpec, ...]:
    """Group native lanes by central class in registration order."""
    first: dict[str, DecoderCapability] = {}
    lanes: dict[str, dict[str, type]] = {}
    for row in available_decoder_capabilities(native_core):
        first.setdefault(row.central_name, row)
        lanes.setdefault(row.central_name, {})[row.dtype] = getattr(native_core, row.bound_name)
    return tuple(
        CentralDecoderSpec(
            name=name,
            kind=row.kind,
            pipeline=row.pipeline,
            is_ensemble=row.ensemble_shape,
            has_bp=row.kind not in {"osd", "lsd"},
            lanes=lanes[name],
            native_core=native_core,
            ensemble_precision_rules=row.ensemble_precision_rules,
        )
        for name, row in first.items()
    )


@cache
def central_decoder_classes(native_core: ModuleType) -> dict[str, type]:
    """Build and cache the eight central decoder classes by name. Five are public classes and three are ensemble
    engines used by ``ldpc.Vibe``."""
    constructors = {"bp": _new_bp, "bp_repair": _new_bp_repair, "ensemble": _new_ensemble, "post": _new_post}
    classes: dict[str, type] = {}
    for spec in central_decoder_specs(native_core):
        if spec.is_ensemble:
            shape = "ensemble"
        elif spec.has_bp:
            shape = "bp_repair" if spec.pipeline in ("bp_osd", "bp_lsd") else "bp"
        else:
            shape = "post"
        named, lanes, keywords = _class_keywords(spec, constructors[shape])
        doc = ("A matrix ensemble engine that ``ldpc.Vibe`` builds." if spec.is_ensemble else
               _central_docstring(spec, named, lanes, keywords))
        # ABCMeta so the native classes a call resolves to register as
        # virtual subclasses: `isinstance(decoder, BpDecoder)` is true even
        # though the object is the native one and `type()` says so.
        decoder_class: Any = ABCMeta(
            spec.name,
            (),
            {
                "__new__": named_constructor(constructors[shape]),
                "__doc__": doc,
                "__init__": _documented_init(doc),
                "__module__": "ldpc",
                "_ldpc_spec": spec,
                "_ldpc_keywords": keywords,
                "_ldpc_lane_keywords": frozenset(
                    key for _, _, lane in lanes for key in (_lane_keywords(lane) or {})),
            },
        )
        # Integer member stores can share a native class with the float32 lane.
        for native in dict.fromkeys(lane for _, _, lane in lanes):
            decoder_class.register(native)
        classes[spec.name] = decoder_class
    return classes


def install_public_decoder_exports(
    namespace: dict[str, Any], native_core: ModuleType
) -> tuple[str, ...]:
    """Export the single decoders and give each ensemble engine a private name."""
    names: dict[str, type] = {}
    for name, cls in central_decoder_classes(native_core).items():
        spec: CentralDecoderSpec = getattr(cls, "_ldpc_spec")
        names[("_" if spec.is_ensemble else "") + name] = cls
        cuda = ((None, native) for native in _backend_lanes(spec, True).values())
        for lane, native in (*spec.lanes.items(), *cuda):
            for member, value in _CENTRAL_LANE_MEMBERS.get((name, lane), _ORDER_ZERO_MEMBERS.get(name, {})).items():
                if not hasattr(native, member):
                    doc = getattr(getattr(spec.lanes["f32"], member, None), "__doc__", None)
                    setattr(native, member, property(lambda self, value=value: value, doc=(  # type: ignore[misc]
                        doc or f"Always {value!r}: this class takes no other value at this precision.")))
    namespace.update(names)
    return tuple(names)


#: Readbacks a central class declares that some lanes answer from
#: their configuration: the integer lanes refuse
#: ``layered=True`` and a nonzero ``min_sum_clamp``, so theirs are always
#: False and 0.0 (``refinement`` they take and read back natively). Every
#: lane of ``ldpc._core`` runs order 0, under ldpc2's names.
_INTEGER_LANE_MEMBERS: Mapping[str, Any] = {"layered": False, "min_sum_clamp": 0.0}
_ORDER_ZERO_MEMBERS: Mapping[str, Mapping[str, Any]] = {
    "BpOsdDecoder": {"osd_method": "OSD_0", "osd_order": 0}, "BpLsdDecoder": {"lsd_method": "LSD_0", "lsd_order": 0}}
_CENTRAL_LANE_MEMBERS: Mapping[tuple[str, str], Mapping[str, Any]] = {
    (name, precision): {**_ORDER_ZERO_MEMBERS.get(name, {}),
                        **(_INTEGER_LANE_MEMBERS if precision in ("i16", "i8") else {})}
    for name in ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder") for precision in _PRECISIONS
}
