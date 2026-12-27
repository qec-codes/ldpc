"""Build composed window decoders for the public classes.

Setting a window on any of the five single classes or on ``Vibe`` returns a composed decoder.
The private plan layer compiles the class options. Each local problem uses the same defaults as a call without windows.

``route_problem`` determines from only a class and its keywords which problem the decoder takes. A caller that builds
the problem itself (the Sinter adapter) then builds the one the class would.
"""

from __future__ import annotations

import contextlib
import re
from typing import Any, Iterator, NamedTuple

#: The window keywords: the geometry and staging cap.
WINDOW_KEYWORDS = ("detector_rounds", "window", "commit", "rounds", "_window_chunk_shots")
#: Class keywords passed directly to the private plan's ``RepairOptions``.
_REPAIR_FIELDS = ("bits_per_step", "llr_history", "refinement", "_candidate_tie_shift")
#: The single classes' signature keywords that the plan takes as inference options where they are named.
_INFERENCE_NAMED = ("schedule", "check_update", "layered", "layers", "max_iterations",
                    "fractional_bits")
#: The keywords a model or a circuit carries itself.
PROBLEM_FIELDS = ("channel_probs", "channel_llrs", "logical_observables")


class Window(NamedTuple):
    """Hold the round label of each detector and the window geometry and staging cap."""

    detector_rounds: Any
    window: Any
    commit: Any
    rounds: Any
    chunk_shots: Any

    def options(self) -> Any:
        """Return the ``WindowOptions`` for this window."""
        from .plan_options import WindowOptions

        return WindowOptions(self.window, self.commit, rounds=self.rounds, chunk_shots=self.chunk_shots)


def default_rounds(owner: str, problem: Any, detector_rounds: Any, window: Any) -> Any:
    """Return ``detector_rounds``, or read time coordinate 2 of each detector when omitted on a circuit or detector
    error model (``ldpc.window.detector_rounds_from_coordinates``). Raise ``ValueError`` if a detector lacks that
    coordinate. For a matrix or prepared model, ``detector_rounds`` is returned as given."""
    if detector_rounds is not None or window is None or not hasattr(problem, "get_detector_coordinates"):
        return detector_rounds
    from ..window import detector_rounds_from_coordinates

    try:
        return detector_rounds_from_coordinates(problem, time_coordinate=2)
    except ValueError as error:
        raise ValueError(f"{owner}: window={window!r} with no detector_rounds reads each detector's time coordinate 2, "
                         f"and {error}") from None


def window_of(owner: str, *values: Any) -> Window | None:
    """Build the window from ``values`` in ``WINDOW_KEYWORDS`` order."""
    named = {key: value for key, value in zip(WINDOW_KEYWORDS, values) if value is not None}
    if not named:
        return None
    missing = [key for key in ("detector_rounds", "window") if key not in named]
    if missing:
        labels = (" (a circuit or detector error model whose third detector coordinate holds the round needs only "
                  "window; ldpc.window.detector_rounds_from_coordinates(circuit, time_coordinate=2) reads the labels)"
                  if "detector_rounds" in missing else "")
        raise TypeError(f"{owner}: {', '.join(named)} given without {' and '.join(missing)}: the window decoder takes "
                        f"detector_rounds and window{labels}")
    return Window(named["detector_rounds"], named["window"], named.get("commit"), named.get("rounds"),
                  named.get("_window_chunk_shots"))


# ---------------------------------------------------------------------------------------------------------------------
# The plan's words, as a class caller reads them.
# ---------------------------------------------------------------------------------------------------------------------
#: Each plan spelling a refusal can carry, and the class spelling a class caller reads in its place.
_CLASS_WORDS = (
    (re.compile(r"^DecodingPlan: "), ""),
    (re.compile(r"RepairOptions\('none'\)"), "repair=None"),
    (re.compile(r"use DecodingPlan\(repair=\.\.\.\)"), "the repair is the class (BpLsdDecoder, BpOsdDecoder) or "
                                                       "Vibe's repair="),
    (re.compile(r"\boptions (\[[^\]]*\]) spell repair\b"), r"the keywords \1 spell the repair"),
    (re.compile(r"\boptions (\[[^\]]*\]) belong in ExecutionProfile, compile\(\) or a DecodingPlan field"),
     r"\1 are not keywords of the class: num_threads= goes to the call, and the class names the rest once"),
    (re.compile(r"DecodingPlan\('vibe', options=\{'method': 'sector_passing'\}\)"), "Vibe(model)"),
    (re.compile(r"DecodingPlan\('vibe'\)"), "Vibe"),
    (re.compile(r"compile on a SectorModel \(a bare PCM has no sector partition\)"),
     "pass a SectorModel, a circuit or a detector error model (a matrix has no sector partition)"),
    (re.compile(r"\ba PCM\b"), "a matrix"),
    (re.compile(r"stage one 'vibe' \(method='sector_passing'\)"), "Vibe's sector route"),
    (re.compile(r"stage one 'vibe'"), "Vibe's matrix ensemble"),
    (re.compile(r"stage one 'bp'"), "one BP stage"),
    (re.compile(r"'vibe' stage one"), "Vibe's matrix ensemble"),
    (re.compile(r"^(?:bp|lsd|osd|vibe): max_iterations is required$"), "max_iterations is required"),
    (re.compile(r"when the plan is compiled with observables"), "when the decoder has logical observables"),
    (re.compile(r"WindowOptions"), "a window (detector_rounds= and window=)"),
    (re.compile(r"ExecutionProfile"), "the backend and execution keywords"),
)


def class_words(text: str) -> str:
    """Replace plan-layer terms in ``text`` with the corresponding class terms."""
    for pattern, words in _CLASS_WORDS:
        text = pattern.sub(words, text)
    return text


@contextlib.contextmanager
def translated(owner: str) -> Iterator[None]:
    """Re-raise plan-layer errors in class terms, prefixed with ``owner``. Other errors propagate unchanged."""
    try:
        yield
    except (TypeError, ValueError) as error:
        text = class_words(str(error))
        if text == str(error):  # nothing to translate: the refusal propagates as raised, its type included
            raise
        prefix = "" if text.startswith(f"{owner}:") else f"{owner}: "
        raise (TypeError if isinstance(error, TypeError) else ValueError)(prefix + text) from None


def compile_plan(owner: str, plan: Any, problem: Any, execution: Any, window: Window | None, **arguments: Any) -> Any:
    """Compile ``plan`` with any window round labels. Rewrite plan errors in class terms and label warnings with
    ``owner``."""
    with translated(owner):
        labels = None if window is None else window.detector_rounds
        return plan.compile(problem, execution=execution, detector_rounds=labels, _owner=owner, **arguments)


def execution_parts(options: dict[str, Any]) -> dict[str, Any]:
    """Pop the execution keywords (``chunk_shots``, ``device_id``, ``_simd_mode``, ``_execution_policy`` and the rest of
    the plan table's execution scope) from ``options``."""
    from .plan_options import _option_vocabulary

    keys = _option_vocabulary()[0]
    return {key: options.pop(key) for key in list(options) if key in keys}


def repair_parts(options: dict[str, Any]) -> dict[str, Any]:
    """Pop the plan's repair keywords from ``options``."""
    return {key: options.pop(key) for key in _REPAIR_FIELDS if key in options}


def profile(backend: Any, options: dict[str, Any]) -> Any:
    """Build the plan's ``ExecutionProfile`` from ``backend`` and the execution keywords."""
    from .plan_options import ExecutionProfile

    return ExecutionProfile(backend=backend, options=options)


# ---------------------------------------------------------------------------------------------------------------------
# The single classes.
# ---------------------------------------------------------------------------------------------------------------------
def _single_plan(family: str, repair: str | None, named: dict[str, Any], options: dict[str, Any],
                 window: Window) -> tuple[Any, Any]:
    """Return the plan and execution profile for a windowed single class."""
    from .plan import DecodingPlan
    from .plan_options import RepairOptions

    options = dict(options)
    executions = execution_parts(options)
    fields = repair_parts(options) if repair is not None else {}
    if repair == "osd" and "refinement" in fields:
        # OSD-0's count is the inner class's keyword: the plan's refinement field is LSD-0's.
        options["refinement"] = fields.pop("refinement")
    inference = {key: named[key] for key in _INFERENCE_NAMED if named.get(key) is not None}
    inference.update(options)
    precision = "f32" if named.get("precision") is None else named["precision"]
    plan = DecodingPlan(family, precision=precision, options=inference,
                        window=window.options(),
                        repair=None if repair is None else RepairOptions(repair, **fields))
    return plan, profile(named["backend"], executions)


def window_priors(owner: str, matrix: Any, named: dict[str, Any]) -> Any:
    """Expand ``channel_probs`` to per-column probabilities for window slicing. A scalar applies to every column via
    ``resolve.per_bit_prior``, matching an unwindowed call, and ``None`` stays ``None``."""
    from .resolve import per_bit_prior

    value = named.get("channel_probs")
    return None if value is None else per_bit_prior(owner, "channel_probs", value, matrix)


def _check_window_priors(owner: str, named: dict[str, Any]) -> None:
    if named.get("channel_llrs") is not None:
        raise ValueError(f"{owner}: channel_llrs beside a window: each window takes its columns' probabilities; pass "
                         "channel_probs")


def single_window(owner: str, family: str, repair: str | None, matrix: Any, named: dict[str, Any],
                  options: dict[str, Any], window: Window) -> Any:
    """Build a windowed decoder for a single class on each distinct local problem.

    ``family`` names the plan's first stage and ``repair`` names the BP repair.
    ``named`` holds the priors and observables of the whole matrix.
    """
    from .keywords import take_hooks
    from .resolve import layer_groups

    take_hooks(owner, options)
    _check_window_priors(owner, named)
    if family == "bp" and named.get("layers") is not None:  # each window and each update reads them again
        named = {**named, "layers": layer_groups(owner, named["layers"])}
    with translated(owner):
        plan, execution = _single_plan(family, repair, named, options, window)
    return compile_plan(owner, plan, matrix, execution, window, channel_probs=window_priors(owner, matrix, named),
                        logical_observables=named["logical_observables"])


# ---------------------------------------------------------------------------------------------------------------------
# Vibe.
# ---------------------------------------------------------------------------------------------------------------------
def vibe_matrix(owner: str, problem: Any, repair: str | None, refinement: int | None, backend: str,
                named: dict[str, Any], options: dict[str, Any], window: Window) -> Any:
    """Compile a windowed ``'vibe'`` plan for the matrix ensemble on a matrix or a ``SectorModel``'s parents.
    Pass through every keyword and the repair for the matrix ensemble. ``refinement=None`` keeps the ensemble default
    (order 0)."""
    from .plan import DecodingPlan
    from .plan_options import RepairOptions

    options = dict(options)
    executions = execution_parts(options)
    fields = repair_parts(options) if repair is not None else {}
    if repair is not None and refinement is not None:
        if repair == "osd":
            # OSD-0's count is the inner class's keyword, as on the single classes: the plan's field is LSD-0's.
            options["refinement"] = refinement
        else:
            fields["refinement"] = refinement
    inference = {key: value for key, value in named.items()
                 if value is not None and key not in (*PROBLEM_FIELDS, "precision")}
    inference.update(options)
    _check_window_priors(owner, named)
    with translated(owner):
        plan = DecodingPlan("vibe", precision="f32" if named.get("precision") is None else named["precision"],
                            options=inference, window=window.options(),
                            repair=RepairOptions("none") if repair is None else RepairOptions(repair, **fields))
        execution = profile(backend, executions)
    priors = {key: named[key] for key in PROBLEM_FIELDS if named.get(key) is not None}
    if "channel_probs" in priors:
        priors["channel_probs"] = window_priors(owner, problem, priors)
    return compile_plan(owner, plan, problem, execution, window, **priors)


def vibe_sector_window(owner: str, model: Any, keywords: dict[str, Any], refinement: int, window: Window) -> Any:
    """Compile a windowed ``'vibe'`` plan for sector passing from ``keywords``. ``keywords`` holds the options
    ``Vibe`` merged over the recipe, and ``repair.from_sector_keywords`` converts its repair
    keywords back into the plan's ``RepairOptions`` (inverting the plan's lowering)."""
    from . import repair as _repair
    from .plan import DecodingPlan
    from .._sector.keywords import _recipe_defaults

    keywords = dict(keywords)
    if keywords.get("stop_at_first_valid_path") is False:
        # A named False runs every path: no votes (SectorOptions::commit_votes). The plan records an omitted one alike.
        keywords.setdefault("_commit_votes", 0)
    backend = keywords.pop("backend", "auto")
    precision = keywords.pop("precision", None)
    executions = execution_parts(keywords)
    lowered = {key: keywords.pop(key) for key in ("repair", "_fallback", "llr_history", "bits_per_step",
                                                  "_candidate_tie_shift") if key in keywords}
    if refinement:
        lowered["refinement"] = refinement
    with translated(owner):
        repair = _repair.from_sector_keywords(**lowered)
    # The defaults the decoder answers for the keys a call omits, named for the plan, which reads its own options
    # only: an execution keyword names one of them too (path_refill names first-valid selection).
    keywords.update(_recipe_defaults({**keywords, **executions}))
    with translated(owner):
        plan = DecodingPlan("vibe", precision=precision, options={"method": "sector_passing", **keywords},
                            window=window.options(), repair=repair)
        execution = profile(backend, executions)
    return compile_plan(owner, plan, model, execution, window)


# ---------------------------------------------------------------------------------------------------------------------
# The problem a route takes.
# ---------------------------------------------------------------------------------------------------------------------
def check_keywords(cls: Any, keywords: Any, kind: str | None, *, rounds_supplied: bool = False) -> None:
    """Validate ``keywords`` for ``cls`` before a problem is available, raising the same errors in the same order as
    the constructor. The Sinter adapter runs this in the parent process before workers build the decoder on each task's
    detector error model. ``kind`` is the result of ``route_problem``. Nothing is built or allocated, ``keywords`` is
    not changed, and valid options return without error.

    Validate windows, method, budgets and the method-specific options
    that need no task data. The worker builds the decoder on the actual problem.
    """
    from . import (classes as _classes, ensemble_checks as _ensemble_checks, keywords as _keywords,
                   problems as _problems, vibe as _vibe)

    owner = getattr(cls, "__name__", str(cls))
    options = dict(keywords)
    if _keywords.names_route(owner, options):  # Vibe's refusals of the call the class makes
        with _keywords.in_the_name_of(owner, "Vibe"):
            check_keywords(_vibe.Vibe, _vibe.single_keywords(cls, options), kind,
                           rounds_supplied=rounds_supplied)
        return
    _keywords.refuse_other_numbers(cls, options)
    if owner != "Vibe":
        _keywords.drop_ldpc2_order_zero(options, cls._ldpc_spec.kind)
        _keywords.refuse_unknown_keywords(owner, options)
        # A name of the table or an old spelling has its own sentence in the class, which the worker raises.
        known = {row.name for row in _keywords._KEYWORDS}.union(_keywords._DUPLICATE_SPELLINGS, _keywords._SOLVER_REFUSED)
        for key in options:
            if key[:1] != "_" and key not in known:
                raise TypeError(f"{owner}() got an unexpected keyword {key!r}")
    if options.get("detector_rounds") is None and (rounds_supplied or options.get("window") is not None):
        # Named: the labels come with each task (the task's time coordinate 2 beside
        # ``window``), whose door checks them.
        options["detector_rounds"] = ()
    words = tuple(options.pop(key, None) for key in WINDOW_KEYWORDS)
    dem = "detector error model"  # the problem a worker's door reads
    if owner == "BpDecoder":
        window_of(owner, *words)
    elif owner in ("LsdDecoder", "OsdDecoder"):
        _classes.solver_door(owner, options, words)
    elif owner in ("BpLsdDecoder", "BpOsdDecoder"):
        _problems.refuse_split_keywords(owner, options)
        _keywords.refuse_refinement_value(owner, options, cls._ldpc_spec.pipeline)
        window_of(owner, *words)
    elif owner == "Vibe":
        import inspect

        named = set(inspect.signature(_vibe.Vibe.__new__).parameters) - {"cls", "problem", "route_keywords"}
        named.difference_update(_vibe._route_options())
        route_keywords = {key: value for key, value in options.items() if key not in named}
        _keywords.take_repair_memory(owner, route_keywords, options.get("backend"))
        _keywords.take_hooks(owner, route_keywords)
        options["members"] = route_keywords.pop("members", None)
        _vibe._vibe_prefix(owner, route_keywords, words)
        routed = _problems._method(owner, options.get("method"))
        _ensemble_checks.ensemble_size(owner, options.get("ensemble_size"))
        repair = _ensemble_checks.repair(owner, options.get("repair", "lsd"))
        _vibe.refuse_repair_memory(owner, route_keywords, repair, sector=routed == "sector_passing")
        _keywords.drop_ldpc2_order_zero(route_keywords, repair or "")
        _keywords.refuse_unknown_keywords(owner, route_keywords)
        where = _vibe.vibe_refinement_where(dem, routed, options.get("backend"))
        _ensemble_checks.refinement(owner, repair, options.get("refinement"),
                                    _ensemble_checks.REFINEMENT_MAX if where else
                                    _ensemble_checks.SECTOR_REFINEMENT_MAX, where)
        if routed == "full":
            _problems.refuse_partition(owner, options.get("partition"), "method='full' decodes the whole matrix")
        if routed in ("sector_passing", None):
            # An omitted route is the sector route wherever the task's model has a sector model, which the parent
            # cannot see: it refuses what the sector route refuses.
            _vibe._sector_route_refusals(owner, options)
            _ensemble_checks.sector_budget(owner, options.get("max_iterations"), dict(route_keywords),
                                           "on the sector route")
            from .._sector import keywords as _sector_keywords
            route_keywords = _keywords.sector_hooks(route_keywords)
            _vibe.refuse_named_sector_keywords(owner, route_keywords)  # the replacement named, as the class does
            # The class's named refusals, in its words and its order (Vibe._sector_passing, then
            # SectorDecoder._prepare): the budgets, the CUDA options without backend='cuda' and the team width, then the
            # message-storage spellings, which the sector keyword set still lists.
            _vibe.refuse_flooding_without_budget(owner, options)
            _vibe.refuse_passes_without_budget(owner, options)
            _sector_keywords._check_execution_options(set(route_keywords) - {"cooperative_threads"}, options.get("backend"),
                                                      route_keywords.get("cooperative_threads"))
            if "message_precision" in route_keywords or "message_frac_bits" in route_keywords:
                raise ValueError("use precision and fractional_bits for local message storage")
            unknown = set(route_keywords) - _sector_keywords._keywords() - {"message_precision", "message_frac_bits"}
            if routed is None:
                # An omitted route may be the matrix ensemble on the task's model (a model with no sector model),
                # which takes its own keywords and private hooks (``_tail_solver=``): only a keyword no route takes is
                # refused here; the worker's class refuses the rest where its route is the sector one.
                unknown.difference_update({row.name for row in _keywords._KEYWORDS}, _keywords._HOOKS,
                                          {"_" + key for key in _keywords._PRIVATE_KEYWORDS})
            if unknown:
                raise TypeError(f"{owner}() got an unexpected keyword {sorted(unknown)[0]!r}")
        elif routed == "full" and kind == "pcm":  # the matrix ensemble on the task's matrix, in its words
            _vibe._matrix_options(owner, route_keywords, "the problem is a matrix")
    if words[1] is not None:  # the window's numbers
        with translated(owner):
            Window(*words).options()


def route_problem(cls: Any, keywords: Any) -> str | None:
    """Return which problem ``cls`` takes for ``keywords``.

    The single classes take the whole matrix. ``Vibe`` and a BP class with ``method`` can also take a sector model.
    Return ``None`` to let ``Vibe`` choose on the task's model.
    """
    from . import keywords as _keywords, problems as _problems

    name = getattr(cls, "__name__", str(cls))
    if name != "Vibe" and not _keywords.names_route(name, keywords):
        return "pcm"
    method = _problems._method(name, keywords.get("method"))
    return {"full": "pcm", "sector_passing": "sector_model"}.get(method)
