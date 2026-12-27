"""Validate and lower terminal repair options for a decoding plan.

``DecodingPlan.repair`` (:class:`ldpc._decoders.plan_options.RepairOptions`) is
the single representation of terminal repair. Before any native allocation, the
admission table in this module selects which decoder target runs a requested
``(stage one, problem, method)`` combination, or rejects unsupported ones.
``DecodingPlan.validate`` and ``DecodingPlan.compile`` both check it.

Unsupported combinations raise a ``ValueError`` naming stage one, the problem,
the requested method, and the missing capability.

:func:`sector_keywords` lowers ``RepairOptions`` to the sector-passing
decoder's keywords (``repair``, ``_fallback``, ``llr_history`` and the LSD-0
options) when a ``'vibe'`` plan uses sector passing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, get_args

#: Stage ones that can end in a terminal repair: the plan's ``_stage``, where
#: ``'ensemble_bp'`` and ``'sector'`` are the two routes of a ``'vibe'`` plan.
#: Every message names a stage one by :func:`stage_word`.
STAGE_ONES = ("bp", "ensemble_bp", "sector")


def stage_word(stage_one: str) -> str:
    """Format ``stage_one`` for messages, naming ``'vibe'`` and ``method='sector_passing'``."""
    return {"ensemble_bp": "'vibe'", "sector": "'vibe' (method='sector_passing')"}.get(stage_one, repr(stage_one))
#: Problem kinds a plan compiles on.
PROBLEMS = ("pcm", "sector_model")
#: The ``RepairOptions`` vocabularies, one definition each; ``_central.pyi``
#: re-exports the aliases. ``'none'`` requests no terminal repair: on the
#: sector route it turns the sector-passing decoder's repair off, and it
#: collapses to ``repair=None`` on every other stage one.
RepairMethod = Literal["lsd", "osd", "none"]
RepairFallback = Literal["none", "full"]
METHODS: tuple[str, ...] = get_args(RepairMethod)
FALLBACKS: tuple[str, ...] = get_args(RepairFallback)
#: Which BP posterior row a failed shot hands to the order-0 repair.
LLR_HISTORIES: tuple[str, ...] = ("final", "round_minimum")
#: Option keys that spell repair and therefore belong in ``DecodingPlan.repair``.
RESERVED_OPTION_KEYS = ("repair", "fallback", "osd_order", "llr_history")
#: LSD-0 solver options carried by ``RepairOptions``.
LSD_OPTION_KEYS = ("bits_per_step", "_candidate_tie_shift", "refinement")
_LSD_DEFAULTS = {"bits_per_step": 1, "_candidate_tie_shift": 0, "refinement": 0}

_PROBLEM_LABELS = {"pcm": "a PCM", "sector_model": "a SectorModel", None: "an unspecified problem"}


@dataclass(frozen=True)
class AdmissionRow:
    """One ``(stage one, problem)`` row in the admission table.

    ``methods`` lists valid repair methods and ``owner`` names the lowering
    target across backends. ``variable_domain`` names the columns the repair
    solves over, and ``posterior`` names the row that orders them.
    """

    stage_one: str
    problem: str
    methods: tuple[str, ...]
    owner: str
    variable_domain: str
    posterior: str


_PARENTS = "every stochastic parent of the original matrix"
#: ``proof='logical_sector'`` certifies the whole model's logical sector: a
#: sector window certifies it on its whole model; no other wrapper can.
PROOF_WRAPPER_REFUSAL = ("proof='logical_sector' publishes logical calls on a whole model or a sector window "
                         "only: generic window inners refuse it")
_PROOF_SCOPE = ("the sector route (proof='logical_sector' certifies the logical sector a 'vibe' "
                "(method='sector_passing') stage one proves)")

#: The admission table: one row for every ``(stage one, problem)`` a plan can end in a repair.
#:
#: The ``'aggregate'`` posterior is labelled with the norm of the ensemble's
#: failed-shot aggregate (``aggregate:first_two_normalised:<norm>``; a
#: compiled full pipeline names its owner's ``failure_aggregation_policy``);
#: the ensemble rows read only the order of the reliabilities and keep the
#: configured norm (``L2`` under the default ``Secs``).
ADMISSION: tuple[AdmissionRow, ...] = (
    AdmissionRow("bp", "pcm", ("lsd", "osd"), "full_pipeline", "every PCM column", "bp_posterior"),
    AdmissionRow("bp", "sector_model", ("lsd", "osd"), "full_pipeline", _PARENTS, "bp_posterior"),
    AdmissionRow("ensemble_bp", "pcm", ("lsd", "osd"), "full_pipeline", "every PCM column", "aggregate"),
    AdmissionRow("ensemble_bp", "sector_model", ("lsd", "osd"), "full_pipeline", _PARENTS, "aggregate"),
    AdmissionRow("sector", "sector_model", ("lsd", "osd"), "sector_decoder",
                 "each locally unsatisfied sector's own compact matrix, lifted to the parents",
                 "sector_local_posterior"),
)
_TABLE: dict[tuple[str, str], AdmissionRow] = {(row.stage_one, row.problem): row for row in ADMISSION}


@dataclass(frozen=True)
class Resolution:
    """Describe the resolved terminal repair of a plan."""

    stage_one: str
    problem: str | None
    method: str
    owner: str
    variable_domain: str
    posterior: str
    llr_history: str = "final"

    def readback(self) -> dict[str, Any]:
        return {"stage_one": self.stage_one, "problem": self.problem, "method": self.method,
                "owner": self.owner, "variable_domain": self.variable_domain,
                "posterior": self.posterior, "llr_history": self.llr_history}


def problem_kind(problem: Any) -> str | None:
    """Classify a compile problem, or pass a kind string through."""
    if problem is None or isinstance(problem, str):
        if problem is not None and problem not in PROBLEMS:
            raise ValueError(f"problem kind must be one of {PROBLEMS}")
        return problem
    from .._sector.model import SectorModel
    return "sector_model" if isinstance(problem, SectorModel) else "pcm"


class RepairRefusal(ValueError):
    """Exception for an unsupported repair, with the ``missing`` capability."""

    def __init__(self, message: str, missing: str | None):
        super().__init__(message)
        self.missing = missing


def refusal(stage_one: str, problem: str | None, method: str, missing: str | None) -> ValueError:
    """Build the error for stage one, problem, method and missing capability."""
    return RepairRefusal(
        f"repair is not admitted: stage one {stage_word(stage_one)} on {_PROBLEM_LABELS[problem]}, "
        f"method {method!r} requires {missing}", missing)


def _option_name(value: Any) -> str:
    name = getattr(value, "name", value)
    return str(name)


def check_update_name(options: Mapping[str, Any]) -> str:
    """Normalise a plan's ``check_update`` to ``minsum`` / ``productsum``."""
    value = options.get("check_update")
    if value is None:
        return "minsum"
    return _option_name(value).replace("_", "").lower()


def normalise_llr_history(value: Any) -> str:
    """Normalise a string or native enum to ``'final'`` or ``'round_minimum'``."""
    return _word(value, LLR_HISTORIES, f"repair llr_history must be one of {LLR_HISTORIES}")


def _word(value: Any, words: tuple[str, ...], refusal: str) -> str:
    """Match ``value`` (a string or native enum) to an entry in ``words`` by lexical key."""
    from .resolve import lexical_key
    name = lexical_key(_option_name(value))
    for word in words:
        if lexical_key(word) == name:
            return word
    raise ValueError(refusal)


def _ensemble_member_count(options: Mapping[str, Any]) -> int:
    """Return the ensemble size from ``members``, ``ensemble_size``, ``axes`` (when longer than one), or 2."""
    if options.get("members") is not None:
        return len(options["members"])
    if options.get("ensemble_size") is not None:
        return int(options["ensemble_size"])
    axes = options.get("axes")
    return 2 if axes is None or len(axes) <= 1 else len(axes)


def cuda_integer_history_refusal(options: Mapping[str, Any]) -> str | None:
    """Return why CUDA rejects integer stores with round-minimum history in sector passing, or ``None``.

    CUDA supports soft integer paths, uniform or mixed, whole or windowed.
    Per-path policies and hard-reweight paths require floating-point local
    state on every CUDA path. The sector decoder rejects them, and the plan
    does so before any native allocation.
    """
    def word(value: Any) -> str:
        return str(getattr(value, "name", value)).lower().replace("_", "")

    policies = [options[key] for key in ("prior_policy", "_prior_policy") if key in options]
    if (any(isinstance(options.get(key), (tuple, list)) for key in ("prior_policy", "interface_rule"))
            or "hardreweight" in map(word, policies)):
        return ("CUDA refuses the recipe's integer hard-reweight and per-path paths, which need floating "
                "local state on every path there")
    return None


def stage_rules(stage_one: str, repair: Any, *, options: Mapping[str, Any], precision: str,
                backend: str) -> str | None:
    """Check stage-one rules and return the missing capability, or ``None``.

    Each check is part of the admission contract and names the capability that
    ``stage_one`` lacks for the requested repair.
    """
    method = repair.method
    if options.get("repair_each_member") and not (stage_one == "ensemble_bp" and backend != "cuda"):
        # The full-matrix ensemble pipelines alone repair each member's own row.
        return ("a per-member repair on this owner (repair_each_member=True runs on the CPU "
                "full-matrix ensemble pipelines: ldpc.Vibe on a matrix, with its LSD-0 repair or "
                "repair='osd')")
    if repair.llr_history == "round_minimum":
        # The plane exists on the BP+OSD/BP+LSD pipelines at every precision, the ensemble ones
        # (every store on both backends), the CPU sector decoder at every precision and the CUDA sector
        # decoder on soft paths, homogeneous or mixed, whole or windowed: per-path policies and hard-reweight
        # paths need floating local state on every path there (the CUDA owner refuses those, and floating
        # history beside the row repair, by name).
        if (precision in ("i8", "i16") and stage_one == "sector" and backend == "cuda"
                and cuda_integer_history_refusal(options) is not None):
            return ("an integer history plane outside the BP+OSD-0/BP+LSD-0 pipelines (llr_history="
                    "'round_minimum': use precision='f32' or 'f64')")
    if stage_one == "sector" and backend == "cuda" and repair._fallback == "full":
        return "a CUDA full-matrix fallback after the sector stage"
    if repair._fallback == "full" and stage_one != "sector":
        return "an explicit full-matrix fallback after this stage one's repair owner"
    if options.get("proof") == "logical_sector" and stage_one != "sector":
        return _PROOF_SCOPE
    if method == "osd" and (named := [key for key, value in _LSD_DEFAULTS.items() if getattr(repair, key) != value]):
        return f"an LSD-0 solver for {', '.join(named)}"
    if method == "lsd" and stage_one == "bp" and backend != "cuda" and precision in ("i8", "i16"):
        if repair._candidate_tie_shift != 0:
            return ("candidate_tie_shift with integer messages in BP+LSD "
                    "(it takes bits_per_step only)")
    return None


def resolve(stage_one: str, problem: str | None, repair: Any, *,
            options: Mapping[str, Any] | None = None, precision: str = "f32",
            backend: str = "auto") -> Resolution | None:
    """Check the admission table and return a :class:`Resolution` or raise an error.

    With ``problem=None`` (a Sinter recipe), this raises only when no problem
    kind supports the requested stage one, method, backend and stage rules.
    Otherwise it returns the first matching row with ``problem=None``, and
    ``compile`` resolves again once the problem is known.
    """
    if repair is None:
        return None
    options = {} if options is None else options
    method = repair.method
    if stage_one not in STAGE_ONES:
        raise refusal(stage_one, problem, method,
                      f"a terminal repair stage (family {stage_word(stage_one)} has none)")
    if method == "none":
        return None
    row = (_TABLE.get((stage_one, problem)) if problem is not None
           else next(row for row in ADMISSION if row.stage_one == stage_one))
    if row is None:
        stages = " or ".join(stage_word(s) for s in STAGE_ONES if (s, problem) in _TABLE)
        raise refusal(stage_one, problem, method, f"a {stages} stage one on {_PROBLEM_LABELS[problem]}")
    missing = ("an owner" if method not in row.methods
               else stage_rules(stage_one, repair, options=options, precision=precision, backend=backend))
    if missing:
        raise refusal(stage_one, problem, method, missing)
    posterior = "aggregate:first_two_normalised:l2" if row.posterior == "aggregate" else row.posterior
    history = repair.llr_history
    if history is None:
        # The omitted value is the owner's rule (resolve.history_plane and
        # ensemble_history_plane): the plane where a full-matrix pipeline keeps one, the final
        # row everywhere else.
        from .resolve import ensemble_history_plane, history_plane
        plane = (history_plane(precision, options.get("check_update")) if stage_one == "bp"
                 else stage_one == "ensemble_bp" and ensemble_history_plane(
                     _ensemble_member_count(options), options.get("failure_aggregate")))
        history = "round_minimum" if plane else "final"
    return Resolution(stage_one, problem, method, row.owner, row.variable_domain, posterior, history)


def native_family(stage_one: str, repair: Any) -> str:
    """Return the native constructor family for ``(stage_one, repair)``."""
    if repair is None or repair.method == "none" or stage_one == "sector":
        return stage_one
    return f"{stage_one}_{repair.method}"


def lsd_keywords(repair: Any, history: str) -> dict[str, Any]:
    """Return ``llr_history`` and non-default LSD-0 keywords (defaults 1 or 0) for whole-matrix decoders."""
    result: dict[str, Any] = {"llr_history": history}
    if repair.method != "lsd":
        return result
    if repair.bits_per_step != 1:
        result["bits_per_step"] = repair.bits_per_step
    if repair._candidate_tie_shift != 0:
        result["_candidate_tie_shift"] = repair._candidate_tie_shift
    if repair.refinement != 0:
        result["refinement"] = repair.refinement
    return result


def sector_keywords(repair: Any) -> dict[str, Any]:
    """Convert ``RepairOptions`` into ``SectorDecoder`` keyword arguments."""
    if repair.method == "none":
        return {"repair": None, "_fallback": "none"}
    keywords = {"repair": repair.method,
                "_fallback": "full_" + repair.method if repair._fallback == "full" else "none"}
    if repair.llr_history not in (None, "final"):
        keywords["llr_history"] = repair.llr_history
    for key, default in _LSD_DEFAULTS.items():
        value = getattr(repair, key)
        if value != default:
            keywords[key] = value
    return keywords


def from_sector_keywords(*, repair: str | None = "lsd", _fallback: str = "none",
                         llr_history: str | None = None, **lsd: Any) -> Any:
    """Build ``RepairOptions`` from ``SectorDecoder`` repair keywords.

    Inverts :func:`sector_keywords` for every combination a plan supports,
    where sector repair and any whole-matrix fallback share one method. Other
    combinations raise ``ValueError``.
    """
    from .plan_options import RepairOptions
    methods: dict[str | None, RepairMethod] = {"lsd": "lsd", "osd": "osd", None: "none"}
    fallbacks: dict[str, RepairMethod | None] = {"none": None, "full_lsd": "lsd", "full_osd": "osd"}
    if repair not in methods or _fallback not in fallbacks:
        raise ValueError("unknown sector repair or fallback keyword")
    method, full = methods[repair], fallbacks[_fallback]
    if method == "none":
        if llr_history == "final":  # the default, which a call may name
            llr_history = None
        if full is None:
            return RepairOptions("none", llr_history=llr_history, **lsd)
        raise ValueError("a plan's full-matrix fallback follows a sector repair")
    if full is not None and full != method:
        raise ValueError("a plan's sector repair and full fallback share one method")
    return RepairOptions(method, _fallback="none" if full is None else "full",
                         llr_history=llr_history, **lsd)
