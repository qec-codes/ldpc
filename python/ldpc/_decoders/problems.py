"""Classify input problems and build a whole matrix or a sector model.

The five single decoders use ``whole_model`` for a circuit's matrix.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import sys
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

#: ``problem_kind``'s words for what is no matrix.
MODEL_KINDS = ("circuit", "detector error model", "SectorModel")
#: The sector model is required for sector passing and skipped for the whole matrix.
_METHODS = {"sector_passing": True, "full": False}
#: The route the sector-model refusal names, by the word that asked for it.
_SECTOR_ROUTE = "the sector route (method='sector_passing')"


#: What ``partition=`` is on the doors that split a problem's detectors, in each refusal of it where nothing is split.
_PARTITION_SPLITS = ("partition= splits the detectors of a circuit or a detector error model into the two sectors "
                     "of a sector route")


def _method(owner: str, method: Any) -> str | None:
    """Check ``method`` when given, or pass ``None`` through."""
    if method is None:
        return None
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError(f"{owner}: method must be 'sector_passing' or 'full'; got {method!r}")
    return method


def _stim_kind(problem: Any) -> str | None:
    """Return ``'circuit'`` or ``'detector error model'`` for a Stim object (if ``stim`` is loaded)."""
    stim = sys.modules.get("stim")
    if stim is not None and isinstance(problem, stim.Circuit):
        return "circuit"
    if stim is not None and isinstance(problem, stim.DetectorErrorModel):
        return "detector error model"
    return None


def circuit_model(circuit: Any) -> Any:
    """Return a circuit's detector error model with parts of a Pauli channel as independent errors, as in Sinter."""
    return circuit.detector_error_model(approximate_disjoint_errors=True)


def warn_split_errors(problem: Any) -> None:
    """Warn if a detector error model has errors split into parts (``dem.iter_mechanisms``).

    Each public class or function that builds a decoder, a sector model or matrices from a model calls this once, and
    reads the model through functions that do not call it."""
    if _stim_kind(problem) != "detector error model" or "^" not in str(problem):
        return

    def split(block: Any) -> bool:  # a tag may hold a '^' as well: the targets decide
        return any(split(instruction.body_copy()) if instruction.type == "repeat" else
                   any(target.is_separator() for target in instruction.targets_copy())
                   for instruction in block if instruction.type in ("error", "repeat"))

    if split(problem):
        from . import quantization as _quantization

        _quantization._warn("this detector error model has its errors split into parts (decompose_errors=True). Each part "
                            "is decoded as an error of its own, so the link between the parts is lost and the decoder "
                            "fails more often, on colour codes many times more often. Pass the stim.Circuit, or "
                            "circuit.detector_error_model().")


def _is_model(problem: Any, module: str, name: str) -> bool:
    """Check if ``problem`` is ``name`` in ``module`` without importing it. Another thread may still be loading it."""
    model = getattr(sys.modules.get(f"ldpc.{module}"), name, None)
    return model is not None and isinstance(problem, model)


def problem_kind(problem: Any) -> str | None:
    """Return the problem kind used in error messages: ``'circuit'``, ``'detector error model'``, ``'SectorModel'``,
    or ``None`` for a matrix. No module is imported because an existing instance already loaded its module."""
    kind = _stim_kind(problem)
    if kind is not None:
        return kind
    if _is_model(problem, "_sector.model", "SectorModel"):
        return "SectorModel"
    return None


def refuse_other_problem(owner: str, problem: Any) -> None:
    """Reject the name of a file, or a compiled model, in place of a problem, and say what to pass."""
    hint = ("Read a file with stim.Circuit.from_file" if isinstance(problem, (str, bytes, os.PathLike)) else
            "Pass the circuit or error model it was compiled from" if _is_model(problem, "dem", "CompiledDem") else "")
    if hint:
        raise TypeError(f"{owner}: the problem must be a stim.Circuit, a stim.DetectorErrorModel, a SectorModel or a check "
                        f"matrix; got {type(problem).__name__}. {hint}")


def refuse_split_keywords(owner: str, options: Any) -> None:
    """Reject ``partition=`` on a constructor without sector passing. A custom detector split belongs on the
    model."""
    if "partition" in options:
        raise TypeError(f"{owner}: partition= is not a keyword of {owner}: a custom split belongs to the model: pass "
                        f"SectorModel.from_circuit(circuit, partition=...) (or SectorModel.from_dem) and decode the model")


def refuse_partition(owner: str, partition: Any, why: str) -> None:
    """Reject ``partition`` with ``why`` when detectors are not split, instead of ignoring it."""
    if partition is not None:
        raise ValueError(f"{owner}: {_PARTITION_SPLITS}, and {why}: omit it")


def unclassified(owner: str, error: Any, word: str, instead: str | None = None, searched: bool = False) -> ValueError:
    """Explain how to supply ``partition=``, and suggest whole-matrix decoding when available."""
    alternative = f" or {instead}" if instead else ""
    search = ", nor any automatic split (ldpc.sector.find_partition) with one logical sector" if searched else ""
    return ValueError(f"{owner}: {word} found no compatible detector annotations (tried: {', '.join(error.tried)})"
                      f"{search}; supply partition= (labels, or a function of the detector id and its coordinates "
                      f"returning 0 or 1){alternative}")


def worker_model(owner: str, keywords: Mapping[str, Any], dem: Any, **split: Any) -> Any:
    """Build a Sinter worker's ``SectorModel`` from ``dem`` and ``split``. If ``partition`` is omitted and schema
    classification fails, try ``_word_model`` as the decoder constructors do, or raise ``unclassified`` for
    ``owner``."""
    from .._sector.model import SectorModel
    from .._sector.partition import _Unclassified
    from .._sector.split import _route_model

    method = keywords.get("method")
    named = split.get("partition") is not None
    try:
        model = SectorModel._from_dem(dem, **split)
        return model if named else _route_model(model)
    except _Unclassified as error:
        model = None if named else _word_model(dem, "dem", error, split)
        if model is not None:
            return model
        word, instead = (f"method={method!r}", "use method='full'") if method else ("the sector problem", None)
        raise unclassified(owner, error, word, instead, searched=not named) from None


#: The Sinter worker's task model and the split keyword (``circuit=``) ``Vibe`` reads it with
#: (``task_split``).
_TASK_SPLIT: contextvars.ContextVar[tuple[Any, dict[str, Any]] | None] = contextvars.ContextVar(
    "ldpc_task_split", default=None)


@contextlib.contextmanager
def task_split(dem: Any, split: dict[str, Any]) -> Iterator[None]:
    """Pass ``split`` to ``SectorModel.from_dem(dem, **split)`` when ``Vibe`` is built on ``dem`` in this block, so it
    chooses sector passing or the whole matrix as ``Vibe(circuit)`` does."""
    token = _TASK_SPLIT.set((dem, split))
    try:
        yield
    finally:
        _TASK_SPLIT.reset(token)


def _periodic_model(problem: Any, kind: str, error: ValueError, split: Mapping[str, Any]) -> Any:
    """Build the periodic-split model (``split.AUTO_SPLIT_PERIOD``) for an unclassified circuit or detector error
    model. Return ``None`` if detector times are missing, a time boundary works, or no residue works."""
    from .._sector.split import _automatic_split

    if kind == "circuit":
        return _automatic_split(problem, str(error), periodic_only=True, word=False)[0]
    try:
        return _automatic_split(split.get("circuit"), str(error), dem=problem, periodic_only=True, word=False)[0]
    except ValueError:
        return None


def _word_model(problem: Any, kind: str, error: ValueError, split: Mapping[str, Any]) -> Any:
    """Run ``split._automatic_split`` on an unclassified circuit or detector error model when sector passing is
    requested. Try the mechanism-class split, then time and periodic splits when detectors have times, then a single
    sector (``one_sector``) when no split can certify the observables, or return ``None``. Both the decoder
    constructors and the Sinter worker use this."""
    from .._sector.split import _automatic_split

    if kind == "circuit":
        return _automatic_split(problem, str(error))[0]
    return _automatic_split(split.get("circuit"), str(error), dem=problem)[0]


def _sector_model(owner: str, problem: Any, sector_passing: bool | None,
                  partition: Any = None) -> tuple[Any, str | None]:
    """Return a sector model or the reason for selecting the whole matrix.

    With ``sector_passing=None``, the detector annotations decide whether to split.
    An unclassified circuit or detector error model follows the automatic-split
    rules (docs/sector_passing.md). A supplied partition takes precedence.
    A detector error model in ``task_split`` uses those split options.
    """
    kind = _stim_kind(problem)
    if _is_model(problem, "_sector.model", "SectorModel"):
        refuse_partition(owner, partition, "a SectorModel carries its own split")
        # method='full' on a model never asks here: it decodes the model's parents as one matrix (the composed forms).
        return problem, None
    if kind is None:
        refuse_partition(owner, partition, "a matrix has no detectors to split")
        if sector_passing:
            raise ValueError(f"{owner}: method='sector_passing' needs a sector model: pass a SectorModel, a detector "
                             f"error model or a circuit with two non-empty sectors")
        return None, "the problem is a matrix"
    if sector_passing is False:
        refuse_partition(owner, partition, "method='full' decodes the whole matrix")
        return None, "method='full'"
    from .._sector.model import SectorModel
    from .._sector.partition import _Unclassified
    from .._sector.split import _route_model

    held = _TASK_SPLIT.get()
    split = dict(held[1]) if held is not None and held[0] is problem else {}
    try:
        model = (SectorModel.from_circuit(problem, partition=partition, **split) if kind == "circuit" else
                 SectorModel._from_dem(problem, partition=partition, **split))
        # A named split is taken as given; an automatic one becomes one sector where no split can certify the
        # observables (split._route_model).
        return (model if partition is not None else _route_model(model)), None
    except ValueError as error:
        if partition is not None:
            raise ValueError(f"{owner}: {error}") from None
        if sector_passing and isinstance(error, _Unclassified):
            model = _word_model(problem, kind, error, split)
            if model is not None:
                return model, None
            raise unclassified(owner, error, "method='sector_passing'", "use method='full'", searched=True) from None
        if not sector_passing and isinstance(error, _Unclassified):
            # With no route word, where the detectors carry times: the periodic split, or one sector for twin
            # mechanisms, where no time boundary serves. Where this gives no model (a time boundary serving
            # included), a colour-only detector error model takes the refusal below and any other problem the
            # whole matrix (the automatic split's rules, docs/sector_passing.md).
            model = _periodic_model(problem, kind, error, split)
            if model is not None:
                return model, None
        if "colour-only coordinates" in str(error):  # the problem's own route reads colours as no basis
            from ..recommended import _colour_only_refusal

            raise _colour_only_refusal(owner, kind, error) from error
        if not sector_passing:
            hint = ("; method='sector_passing' takes an automatic split where one has a single logical sector "
                    "(ldpc.sector.find_partition)" if kind == "circuit" and isinstance(error, _Unclassified) else "")
            return None, f"no sector model ({error}){hint}"
        raise ValueError(f"{owner}: {_SECTOR_ROUTE} needs a sector model, and this {kind} has none ({error})") from error


def observables_split(model: Any) -> bool:
    """Return True if ``model``'s observables factor through neither sector, needing both (native algebraic test)."""
    return int(model._native.logical_sector) == -2


#: A correction asked of a window or a CUDA decoder that solves the observables' sector alone.
NO_CORRECTION = ("with a window or on CUDA this decoder solves only what decides the logical flips, so it has no "
                 'correction to give; build it as ldpc.Vibe(..., proof="syndrome")')


def model_has_signed_priors(model: Any) -> bool:
    """Return whether ``model`` has a negative LLR or a fixed-one parent."""
    census = model.census
    return bool(census["negative_llr_parents"] or census["fixed_one_parents"])


def refuse_signed_parent_matrix(owner: str, model: Any) -> None:
    """Reject signed priors because a parent matrix cannot restore complemented faults."""
    if model_has_signed_priors(model):
        raise _shifted_frame(owner, "SectorModel")


def _shifted_frame(owner: str, kind: str, applier: str = "the decoder") -> ValueError:
    """Build the error for a fault above probability 1/2 in a matrix from ``kind``. It compiles as its complement,
    which shifts the frame."""
    if kind == "SectorModel":
        route = "method='full' on a SectorModel" if owner == "Vibe" else "decoding a SectorModel as one matrix"
        return ValueError(f"{owner}: {route} requires parent probabilities at most 1/2. "
                          "Use Vibe(model, prior_policy='feedback', proof='syndrome') for signed or fixed parents.")
    update = "with these probabilities " if owner == "update_channel_probs" else ""
    return ValueError(f"{owner}: {update}this {kind} has a fault above probability 1/2, which compiles to fixed "
                      f"detector and observable offsets {applier} does not apply; decode "
                      f"compile_dem's matrices, XORing detector_offset into each syndrome and "
                      f"logical_offset into each prediction")


def refuse_shifted_update(kind: str | None, probabilities: Any) -> None:
    """Reject probabilities above 1/2 in ``update_channel_probs`` when the matrix came from ``kind``, as construction
    does. A matrix passed directly treats a probability above 1/2 as just below 1/2."""
    if kind in MODEL_KINDS and (np.asarray(probabilities, dtype=float) > 0.5).any():
        raise _shifted_frame("update_channel_probs", kind)


def whole_parents(model: Any, named: dict[str, Any]) -> Any:
    """Return the parent matrix and store the model's priors and observables."""
    from .._sector.model import original_parent_matrices

    matrix, probabilities, observables = original_parent_matrices(model)
    named.update(channel_probs=probabilities, logical_observables=observables if observables.check_count else None)
    return matrix


def whole_model(owner: str, kind: str, problem: Any, named: dict[str, Any], applier: str) -> Any:
    """Compile a circuit or detector error model and return its whole check matrix.

    ``compile_dem`` supplies the priors and any omitted observables
    in ``named``. Reject explicit priors and probabilities above one half.
    The latter require offsets that ``applier`` cannot apply.
    """
    from ..dem import _compiled

    matrices = _compiled(circuit_model(problem) if kind == "circuit" else problem)
    if matrices.detector_offset.any() or matrices.logical_offset.any():
        raise _shifted_frame(owner, kind, applier)
    for key in ("channel_probs", "channel_llrs"):
        if named[key] is not None:
            raise ValueError(f"{owner}: {key}: a {kind} carries its priors: omit it")
    named["channel_probs"] = matrices.channel_probs
    if named["logical_observables"] is None and matrices.observable_count:  # no observables: the corrections
        named["logical_observables"] = matrices.logical_observables
    return matrices.check_matrix
