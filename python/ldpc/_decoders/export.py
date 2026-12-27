"""Write a decoder to the JSON file that the C++ program ``ldpc-decode`` (``cli/``) reads.

The file holds the decoder's ``configuration()``, the problem fault by fault and the value of every option, so the program
has no default values of its own to choose.
"""

from __future__ import annotations

import json
import re
from typing import Any

#: The names of the ``--decoder`` option for a decoder of the whole check matrix, by the repair in its class name.
_MATRIX_KINDS = {"": "bp", "Osd": "bp_osd", "Lsd": "bp_lsd"}
#: What a CUDA decoder of a matrix reports beside its options.
_CUDA_REPORTS = ("channel_probs", "channel_llrs", "layers", "bit_order", "check_order", "repair_workspace_budget_bytes",
                 "integer_bits", "posterior_integer_bits", "fractional_bits", "small_cluster_enum_max_bits")
#: Private options of sector passing that the program does not have, with the value of each when it is not used.
_UNUSED = {"failure_aggregate": "both", "force_lane_width": 0, "cuda_twin": None, "commit_votes": None, "window_proof_model": None,
           "explicit_orders": None, "explicit_axes": None, "path_visit_options": None}


def exported(decoder: Any, problem: Any) -> str:
    """Return the JSON text for ``decoder``, which was built on ``problem``: a circuit, a detector error model or an object
    with ``check_matrix``, ``channel_probs`` and ``logical_observables``. Raise ``ValueError`` if the program has no such
    decoder."""
    from .. import __version__

    name = type(decoder).__name__
    matrix = re.fullmatch(r"_Bp(Osd|Lsd|)(HigherOrder|Decoder)F32(_cuda|)", name)
    if name in ("_SectorDecoder", "_SectorHalvesDecoder"):
        fields = _sector_fields(decoder)
    elif matrix:
        fields = _matrix_fields(decoder, problem, *matrix.groups())
    elif "window" in decoder.configuration():
        raise _refusal("decoders with windows")
    elif name.startswith("_Ensemble"):
        raise _refusal("Vibe on the whole check matrix. Give the circuit, or add --method sector_passing")
    else:
        precision = decoder.configuration().get("precision")
        raise _refusal(f"precision={precision!r} on the whole check matrix" if precision else name)
    fields = {"version": __version__, "configuration": decoder.configuration(), **fields}
    return json.dumps(fields, default=lambda value: getattr(value, "name", None) or value.tolist(), allow_nan=False) + "\n"


def _refusal(what: str) -> ValueError:
    return ValueError(f"ldpc-decode does not support {what}")


def _sector_fields(decoder: Any) -> dict[str, Any]:
    """The fields of sector passing. ``options`` has two parts where each sector has its own paths and observables."""
    model, halves = decoder.model, getattr(decoder, "_halves", (decoder,))
    # The native options leave out these two when they have the values here.
    options = [{"vote_lead": 0, "joint_repair": True, **half._native.options} for half in halves]
    for name, unused in _UNUSED.items():
        if any(part.get(name, unused) != unused for part in options):
            raise _refusal(f"the private option _{name}")
    if "F64" in type(decoder._native).__name__:
        raise _refusal("precision='f64'")
    if any(getattr(part.pop("layered_colouring", None), "name", "") != "Auto" for part in options):
        raise _refusal("layers of your own with sector passing")
    if options[0]["backend"] == "cuda" and not decoder.configuration().get("chunk_shots"):
        options[0]["chunk_shots"] = 0  # the program fits the chunk to the memory that it finds free
    fields = dict(_faults(model.detector_count, model.observable_count, [fault.detectors for fault in model.parents],
                          [fault.observables for fault in model.parents], [fault.probability for fault in model.parents]),
                  decoder="sector_passing", sectors=model._partition.labels, options=options)
    if len(halves) == 2:
        fields["observable_parts"] = decoder._sectors
    return fields


def _matrix_fields(decoder: Any, problem: Any, repair: str, form: str, cuda: str) -> dict[str, Any]:
    """The fields of BP, BP+OSD or BP+LSD on the whole check matrix."""
    from ..dem import compile_dem

    if not hasattr(problem, "check_matrix"):
        problem = compile_dem(problem)
    checks, observables, repair = problem.check_matrix, problem.logical_observables, repair.lower()
    if (decoder.check_count, decoder.bit_count) != (checks.check_count, checks.bit_count):
        raise ValueError("the decoder was built on another problem")
    given = decoder.configuration()
    if cuda:
        options = dict(decoder._resolved_configuration)
        order = options.pop("serial_schedule_order")
        if options.pop("message_bits") or {"repair_memory", "_repair_workspace_budget_bytes"} & given.keys():
            raise _refusal("precision='i16', precision='i8' or repair_memory with CUDA on the whole check matrix")
        options = {key: value for key, value in options.items() if key not in _CUDA_REPORTS}
        if order and not options["layered"]:
            options["serial_order"] = order
        options["backend"] = "cuda"
    else:
        keywords = ["max_iterations", "schedule", "check_update", "min_sum_offset", "min_sum_normalization", "min_sum_clamp", "layered",
                    *(("llr_history", "refinement", "repair_pool_budget_bytes") if repair else ()),
                    *(("bits_per_step", "candidate_tie_shift", "small_cluster_enum_max_bits") if repair == "lsd" else ())]
        other = set(given) - {*keywords, "decoder_class", "precision", "backend", "layers", "method", "repair_memory", f"{repair}_order",
                              f"{repair}_method"}
        if other:
            raise _refusal(f"the option {min(other)} on the whole check matrix")
        options = {key: getattr(decoder, key if hasattr(decoder, key) else f"_{key}") for key in keywords}
        options["backend"] = decoder._backend_request
        if repair:
            options["order"] = getattr(decoder, f"{repair}_order")
    if given.get("layers"):
        options["layers"] = given["layers"]
    if form == "HigherOrder":
        options["method"] = getattr(decoder, f"{repair}_method").split("_")[1]
    return dict(_faults(checks.check_count, observables.check_count, _columns(checks), _columns(observables), problem.channel_probs),
                decoder=_MATRIX_KINDS[repair.capitalize()], options=[options])


def _faults(detectors: int, observables: int, flipped: list, logical: list, probabilities: Any) -> dict[str, Any]:
    return dict(detectors=detectors, observables=observables, fault_detectors=flipped, fault_observables=logical,
                probabilities=probabilities)


def _columns(matrix: Any) -> list[list[int]]:
    """The rows of the ones in each column of a ``PCM``."""
    columns: list[list[int]] = [[] for _ in range(matrix.bit_count)]
    pointers, indices = matrix.csr_ptr, matrix.csr_ind
    for row in range(matrix.check_count):
        for column in indices[pointers[row]:pointers[row + 1]]:
            columns[column].append(row)
    return columns
