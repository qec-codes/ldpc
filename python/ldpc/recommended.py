"""Tune a decoder on a circuit and find a batch size.

:func:`tune` searches keyword settings for ``Vibe`` or a BP class on your circuit.
:func:`batch_size` times your decoder to find how many shots to pass per call.

>>> import ldpc, stim
>>> circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3,
...                                  after_clifford_depolarization=0.001)
>>> result = ldpc.recommended.tune(circuit, seconds=5)
>>> decoder = ldpc.Vibe(circuit, **result.keywords)

For eight or more threads on a CPU with several chiplets, set ``OMP_PLACES=cores``, ``OMP_PROC_BIND=close`` and
``OMP_NUM_THREADS`` to the count.
"""

from __future__ import annotations

import copy
import types  # noqa: F401  (the annotations of Tuned, TunedSetting and BatchSize are read here)
from collections.abc import Mapping
from typing import Any

from ._decoders.integer_formats import whole_number
from ._decoders import ensemble_checks as _ensemble_checks


# The sector-passing settings of Vibe
# -----------------------------------
# ``docs/sector_passing.md`` says what the recipe does and where its passes and paths change; the values stand here alone.
# A hard path with a pass that reads the sector carrying the observables, as a named ``passes`` above three or
# ``direction`` can give, runs soft unless ``prior_policy`` is named. CUDA takes floating local state.
#
# With two populated sectors, selection uses cost. On a whole model with one populated sector whose observables factor
# through it, the CPU takes the first proven path in path order. If every path fails, it takes the cheaper repair from the
# SECS combination of all paths and the L2-normalised mean of paths 0 and 1. Where no split certifies the observables (two
# mechanisms with one detector set flip different observables), the parents are decoded in one sector on the whole-syndrome
# proof with feedback paths and ``stop_at_first_valid=False``, and the cheapest proven candidate is published on both
# backends.
_SECTOR_RECIPE: dict[str, Any] = {
    "ensemble_size": 8, "layered": True, "min_sum_normalization": 0.875, "prior_policy": ["feedback", "hard_reweight"] * 4,
    "hard_reweight_weight": 0.75, "llr_history": "round_minimum", "proof": "logical_sector", "stop_at_first_valid": True,
    "iterations_per_pass": [1, 2, 4], "precision": "i16", "refinement": 32}
# Where both sectors carry observables, a fourth pass gives each sector one pass on the other's evidence, on the whole
# model and in every window. The count and its limits are one plan: a named count or list replaces both
# (_sector_passing_keywords).
_SECTOR_BOTH_SIDES = {"passes": 4, "iterations_per_pass": [1, 2, 4, 2]}
# From this many paths on, a whole model on the CPU whose observables each factor through one of the two sectors deals
# its paths to two halves instead, each the one-sided recipe on one sector's observables (_sector/halves.py).
_SECTOR_HALVES = {"paths": 5}

# What Vibe names on the whole matrix of a circuit or detector error model without two sectors, where a call omits it.
_UNSPLIT_RECIPE: dict[str, Any] = {"max_iterations": 5, "min_sum_normalization": 0.875, "refinement": 32}


class RefinementWarning(UserWarning):
    """Warning when a repair runs without ``refinement`` because the decoder does not support it on this problem or has too
    little memory."""


def _validate_seed(value: Any) -> int:
    """Return *value* as a ``uint64_t`` member seed, or raise ``ValueError``."""
    number = whole_number(value)
    if number is None:
        raise ValueError("seed must be an integer")
    if not 0 <= number < 2**64:
        raise ValueError(f"seed must be in [0, {2**64 - 1}], got {number}")
    return number


def _colour_only_refusal(owner: str, kind: str, error: ValueError) -> ValueError:
    """Build the ``ValueError`` for a problem whose detector coordinates give only colour and not basis, requiring a
    circuit or an explicit ``partition``."""
    return ValueError(f"{owner}: this {kind} cannot be split into its sectors without the circuit or a partition "
                      f"({error}): build SectorModel.from_dem(dem, circuit=circuit) or with an explicit partition, "
                      f"and pass the model; in Sinter give SinterDecoder(ldpc.Vibe, circuit=circuit)")


#: The note of a model whose observables split over both sectors.
_SPLIT_NOTE = ("sector passing: no one sector decides every observable, so every path is soft and has to satisfy all checks, "
               "and the result of lowest weight wins")

#: The note of such a model on which the caller names first-valid selection (``stop_at_first_valid_path=True``, or
#: ``path_refill=True``, which implies it).
_SPLIT_FIRST_VALID_NOTE = ("sector passing: no one sector decides every observable, so every path is soft and has to "
                           "satisfy all checks, and the first path that does wins")

#: What either note adds where both sectors hold detectors and the recipe's own pass plan runs.
_BOTH_SIDES_NOTE = "; both sectors carry observables, so each path runs four passes"


def _sector_options(model: Any, window: bool, cuda: bool, size: int | None = None) -> tuple[dict[str, Any], str | None]:
    """Build the sector recipe for ``model``, plus an explanatory note when only one sector has detectors or
    observables span both sectors."""
    from ._decoders import problems as _problems

    kwargs = copy.deepcopy(_SECTOR_RECIPE)
    if size is not None:
        kwargs["ensemble_size"] = size
        kwargs["prior_policy"] = (kwargs["prior_policy"][:2] * size)[:size]
    if cuda:
        # CUDA runs the recipe on the float store, because its per-path policies
        # and hard-reweight paths need floating local state on every path there.
        del kwargs["precision"]
    split = _problems.observables_split(model)
    if split:
        # No sector's group parities carry the observables (two mechanisms with one detector set flip them
        # differently): every path proves the whole syndrome, runs soft feedback (hard_reweight and the
        # logical-sector proof read one logical sector), and the cheapest proven candidate is published.
        kwargs.update(proof="syndrome", stop_at_first_valid=False,
                      prior_policy=["feedback"] * kwargs["ensemble_size"])
        if min(model.partition.counts) > 0:
            kwargs.update(copy.deepcopy(_SECTOR_BOTH_SIDES))
    elif int(model._native.logical_sector) < 0:
        kwargs["proof"] = "syndrome"  # nothing flips an observable, so no sector carries one: corrections
    if _problems.model_has_signed_priors(model):
        kwargs["prior_policy"] = ["feedback"] * kwargs["ensemble_size"]  # hard paths need probabilities of at most 1/2
    if window or split or min(model.partition.counts) > 0:
        return kwargs, (_SPLIT_NOTE if split else None)
    # With one populated sector the CPU uses first-valid selection. Only
    # multi-path plans aggregate repair rows. CUDA repairs each path.
    if cuda:
        return kwargs, ("sector passing: every detector is in one sector; on CUDA each path is repaired that BP leaves "
                        "unsolved and the result of lowest weight wins (the CPU takes the first path that works)")
    kwargs["stop_at_first_valid_path"] = True
    if kwargs["ensemble_size"] == 1:
        return kwargs, ("sector passing: every detector is in one sector; one path runs and is repaired if BP leaves it "
                        "unsolved")
    return kwargs, _FIRST_VALID_NOTE + (
        "; if none works, two repairs run, one on the average of paths 0 and 1 and one on the combination of all "
        "paths, and the result of lower weight wins")


_FIRST_VALID_NOTE = "sector passing: every detector is in one sector, so the first path that works wins"


#: The note of a one-sector model on which the caller names ``stop_at_first_valid_path=False``: cost selection.
_SINGLE_SECTOR_COST_NOTE = ("sector passing: every detector is in one sector; stop_at_first_valid_path=False compares "
                            "all paths: each one that BP leaves unsolved is repaired, and the result of lowest "
                            "weight wins")

#: The notes of a one-sector model under ``repair=None``, which repairs no path: the selection alone is described.
_SINGLE_SECTOR_NO_REPAIR_NOTES = {
    "first_valid": _FIRST_VALID_NOTE + "; with repair=None nothing is repaired if none works",
    "cost": ("sector passing: every detector is in one sector; stop_at_first_valid_path=False compares the paths that BP "
             "solves, the lowest weight wins, and with repair=None no path is repaired"),
    "cuda": ("sector passing: every detector is in one sector; CUDA compares the paths that BP solves and the lowest "
             "weight wins (the CPU takes the first), and with repair=None no path is repaired"),
}


def _single_sector_note(note: str | None, options: Mapping[str, Any], repair: Any, backend: str) -> str | None:
    """Adjust the route's note for ``options``, ``repair`` and ``backend``, or return ``None`` when ``note`` is
    ``None``.

    Updates one-sector notes for cost selection, ``repair=None`` or ``failure_aggregate``, and updates split-observable
    notes for first-valid selection or ``repair=None``."""
    if not note:
        return note
    from ._sector import keywords as _sector_keywords

    if note == _SPLIT_NOTE:  # a model whose observables split over both sectors keeps its own selection
        if {**_sector_keywords._recipe_defaults(options), **options}["stop_at_first_valid_path"]:  # named, or by path_refill
            note = _SPLIT_FIRST_VALID_NOTE
        return note + ("; with repair=None no path is repaired" if repair is None else "")
    cost = backend != "cuda" and "stop_at_first_valid_path" in options and not options["stop_at_first_valid_path"]
    if repair is None:
        return _SINGLE_SECTOR_NO_REPAIR_NOTES["cuda" if backend == "cuda" else "cost" if cost else "first_valid"]
    if cost:
        return _SINGLE_SECTOR_COST_NOTE
    if "failure_aggregate" in options:
        aggregate = _sector_keywords._sector_words({"failure_aggregate": options["failure_aggregate"]})["failure_aggregate"]
        if isinstance(aggregate, str) and aggregate in ("first_two", "combined"):
            row = "the average of paths 0 and 1" if aggregate == "first_two" else "the combination of all paths"
            return _FIRST_VALID_NOTE + f"; if none works, one repair runs on {row}"
    return note


def _plan_policies(model: Any, options: Mapping[str, Any], policies: list[str]) -> list[str]:
    """Switch any ``'hard_reweight'`` path in ``policies`` to ``'feedback'`` if a pass reads from the observable sector.

    A hard path solves the sector a pass reads whenever BP fails there, which counts as a proof of that sector. On the
    observable sector that proof would end the path in place of ranked repair. Pass ``i`` visits sector
    ``start ^ (i & 1)``, and passes from the third onward read the opposite sector. Invalid options that the decoder
    rejects leave ``policies`` unchanged.
    """
    from ._sector import keywords as _sector_keywords

    logical, passes = int(model._native.logical_sector), options.get("passes", 3)
    if logical < 0 or whole_number(passes) is None:
        return policies
    direction = _sector_keywords._sector_words({"direction": options.get("direction", "logical_support")})["direction"]
    last = logical ^ ((int(passes) - 1) & 1)  # logical_support: the last pass visits the observables' sector

    def reads_logical(path: int) -> bool:
        start = {"sector_0_first": 0, "sector_1_first": 1, "alternate": path & 1}.get(direction, last)
        return any(start ^ (index & 1) != logical for index in range(2, min(int(passes), 4)))

    return ["feedback" if policy == "hard_reweight" and reads_logical(path) else policy
            for path, policy in enumerate(policies)]


def _sector_passing_keywords(model: Any, *, window: bool = False, size: int | None = None, repair: str | None = "lsd",
                             precision: str | None = None, seed: int | None = None, backend: str = "auto",
                             options: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], str | None]:
    """Merge the sector recipe with the caller's options and return its explanatory note.

    Flooding runs one path. Serial visits take their count from ``size``, a per-path list or the recipe, in that order.
    An LSD recipe supplies its refinement count alongside the other defaults. The caller applies a named count and handles
    any solver refusal.
    """
    from ._sector import keywords as _sector_keywords

    options = dict(options or {})
    limit = options.pop("max_iterations", None)
    size = size or _sector_keywords._recipe_defaults(
        {**options, "precision": precision}, default_size=_SECTOR_RECIPE["ensemble_size"]).get("ensemble_size")
    kwargs: dict[str, Any] = {}
    single_sector = None
    if size is not None:
        kwargs, single_sector = _sector_options(model, window, backend == "cuda", size=size)
    if "passes" in kwargs and any(key in options for key in ("passes", *_ensemble_checks.SECTOR_BUDGETS)):
        # A named pass count or budget is the caller's plan, beside the recipe's limits for three passes.
        del kwargs["passes"]
        kwargs["iterations_per_pass"] = list(_SECTOR_RECIPE["iterations_per_pass"])
    plan_note = _BOTH_SIDES_NOTE if "passes" in kwargs else ""
    if limit is not None:
        options["iterations_per_pass"] = [limit] * kwargs.get("passes", 3)
    if repair != "lsd":
        kwargs["repair"] = repair
        kwargs.pop("refinement", None)
        if repair is None and "llr_history" not in options:
            kwargs.pop("llr_history", None)  # the round-minimum history is read by a repair alone
    kwargs.update({key: value for key, value in (("precision", precision), ("seed", seed)) if value is not None})
    if backend != "auto":
        kwargs["backend"] = backend
    kwargs.update(options)
    if "prior_policy" in kwargs and "prior_policy" not in options:
        kwargs["prior_policy"] = _plan_policies(model, options, kwargs["prior_policy"])
    if (size is not None and single_sector is None and not window
            and options.get("stop_at_first_valid_path") is None):
        # A whole record ends its paths once enough of them agree (SectorOptions::commit_votes; no committed columns: all
        # of them), where the recipe of two sectors runs with the observables in one. A named False runs every path.
        kwargs.setdefault("_commit_columns", b"")
    note = _single_sector_note(single_sector, options, repair, backend)
    return kwargs, note + plan_note if note else note


from ._recommend.batch_size import BatchSize, batch_size  # noqa: E402
from ._recommend.tune import Tuned, TunedSetting, tune  # noqa: E402

__all__ = [
    "BatchSize",
    "RefinementWarning",
    "Tuned",
    "TunedSetting",
    "batch_size",
    "tune",
]
