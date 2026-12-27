"""The refusals of the ensemble options, by the words of each.

Every combination of the options that interact must build or refuse with a sentence of ``CONTRACT_MESSAGES``. Options with a
rule of their own are tried one bad value at a time. ``test_ensemble_option_matrix.py`` holds the options and what they read
back.
"""
from __future__ import annotations

import itertools
import re
from typing import Any, Iterator

import numpy as np
import pytest

import ldpc
from _helpers import (
    at_precision, csr_pcm, DecodingPlan, ensemble_native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder,
    fixed_degree_matrix, is_unavailable_isa_refusal, native_class, process_scalar_capped, RepairOptions, WindowOptions)

#: The concrete bindings per width, not the central classes that construct
#: them: the refusals are the C++ ensemble's own, spelled with its keyword
#: names (`message_precision`, `message_frac_bits`).
CLASSES: dict[str, dict[str, Any]] = {
    "SerialScheduleEnsemble": {
        "f32": native_class(EnsembleBpDecoder, "f32"),
        "f64": native_class(EnsembleBpDecoder, "f64"),
    },
    "EnsembleLsdDecoder": {
        "f32": native_class(EnsembleBpLsdDecoder, "f32"),
        "f64": native_class(EnsembleBpLsdDecoder, "f64"),
    },
    "EnsembleOsdDecoder": {
        "f32": native_class(EnsembleBpOsdDecoder, "f32"),
        "f64": native_class(EnsembleBpOsdDecoder, "f64"),
    },
}

#: Every sentence with which a combination of options, or a value, is refused.
CONTRACT_MESSAGES: frozenset[str] = frozenset({
    'AsyncMemberCohort requires a build with OpenMP support',
    'AsyncMemberCohort requires multiple ensemble members',
    'PathParallelLatency requires a build with OpenMP support',
    'PathParallelLatency requires multiple ensemble members',
    "a layered cohort colours one conflict graph, so it needs a uniform axis: every member is a permutation of that one colouring's classes, and a per-member axes list has no single layer set to permute. Pass one axis, not one per member.",
    'axes contains an invalid serial ensemble axis',
    'axes must contain one entry or one entry per member',
    "convergence_check=EveryLayer is not implemented on the int16/int8 member stores on the CPU: their rounds test convergence at round boundaries only, so the policy would decode as RoundBoundary; use convergence_check=RoundBoundary, or precision='f32' or 'f64'",
    'correction_limit must be in [1, ensemble_size]',
    'explicit members cannot be combined with ensemble_size, axes, seed, schedule, a layered request, or layers',
    'forced serial-ensemble SIMD does not implement the EveryLayer checkpoint policy',
    'forced serial-ensemble SIMD is unavailable in this build or CPU',
    'forced serial-ensemble vertical SIMD is unavailable in this build or CPU',
    'int16 message precision requires simd_mode=force',
    'int16 message precision supports a single-axis member set; this one mixes horizontal and vertical members',
    'int8 message precision runs no min_sum_clamp; leave it at 0',
    'int8 message precision supports a single-axis member set; this one mixes horizontal and vertical members',
    'layers= is a layer partition and only the layered family uses one; pass member_family=Layered beside it',
    'fractional_bits must be in [0, 6] for the int8 store, or the per-schedule default',
    'fractional_bits must be in [5, 8]',
    'min_sum_clamp must be finite and non-negative',
    'min_sum_clamp quantises to zero at this message_frac_bits; raise message_frac_bits or the clamp',
    'min_sum_normalization must be finite and positive',
    'min_sum_normalization must not exceed 1',
    'min_sum_normalization quantises to zero in the Q0.15 message scale; raise it or use a float lane',
    'min_sum_offset must be finite and non-negative',
    'min_sum_offset quantises to zero at this frac_bits; raise frac_bits or the offset',
    'min_sum_offset quantises to zero at this message_frac_bits; raise message_frac_bits or the offset',
    'no float64 cross-shot SIMD object is usable on this runtime',
    "no int16 serial-ensemble vector object is reachable under this backend cap on this build/CPU/process: backend='scalar' runs the int16 message store on its scalar oracle; otherwise widen the cap or use a float precision.",
    'require_schedule_diversity requires effective_distinct_schedules == ensemble_size (effective_distinct_schedules=<effective count>, ensemble_size=<requested count>)',
    'serial ensemble max_iterations must be below INT_MAX',
    'serial ensemble max_iterations must be positive',
    'serial ensemble member order contains a duplicate index',
    'serial ensemble member order contains an out-of-range index',
    'serial ensemble member order has the wrong dimension',
    'serial ensemble: ensemble_size must be in [1, 128]',
    "sticky_posterior is the int8 store's posterior freeze; no other message store implements it, so it cannot be switched off there",
    'the int16 scalar member team requires exactly one shot',
    "the int16 serial-ensemble object is unavailable in this build or CPU: backend='scalar' runs the int16 message store on its scalar oracle; otherwise use a float precision.",
    "the int16 vertical serial-ensemble object is unavailable in this build or CPU: backend='scalar' runs the int16 message store on its scalar oracle; otherwise use a float precision.",
    "the int8 cross-shot route is unavailable in this build or CPU: simd_mode=force names the direct family's int8 inter-frame engine and no vector object is reachable under this cap or for this graph; use auto or off",
})


# ---------------------------------------------------------------------------
# The problem the sweep decodes nothing on: constructing is the whole test.
# ---------------------------------------------------------------------------


MATRIX = fixed_degree_matrix(24, 48, 3, seed=4)


PCM = csr_pcm(MATRIX)
PROBABILITIES = [0.05] * MATRIX.shape[1]


# ---------------------------------------------------------------------------
# 1. API shape.
# ---------------------------------------------------------------------------


def _native_keywords(decoder_class: type) -> set[str]:
    """The keyword names off a nanobind constructor's signature line."""
    signature = decoder_class.__init__.__doc__.splitlines()[0]
    inner = signature[signature.index("(") + 1: signature.rindex(")")]
    names: set[str] = set()
    depth = 0
    current = ""
    for character in inner:
        if character in "[({":
            depth += 1
        elif character in "])}":
            depth -= 1
        if character == "," and depth == 0:
            names.add(current)
            current = ""
        else:
            current += character
    names.add(current)
    cleaned = set()
    for name in names:
        name = name.strip()
        if not name or name in {"self", "*", "/"}:
            continue
        cleaned.add(re.split(r"[:=]", name)[0].strip())
    cleaned.discard("self")
    cleaned.discard("*")
    return cleaned


def test_the_three_repair_only_keywords_are_absent_from_the_bare_class() -> None:
    """The bare ensemble has no repair, so a repair option there is a ``TypeError``."""
    bare = _native_keywords(at_precision(EnsembleBpDecoder, "f32"))
    for keyword in ("tail_solver", "bits_per_step", "osd_order"):
        assert keyword not in bare
    with pytest.raises(TypeError):
        EnsembleBpDecoder(
            problem=PCM, channel_probs=PROBABILITIES, ensemble_size=2,
            max_iterations=4, _tail_solver=ensemble_native.SerialEnsembleTailSolver.Auto)


# ---------------------------------------------------------------------------
# 2. The pairwise sweep.
# ---------------------------------------------------------------------------


HORIZONTAL = ensemble_native.SerialEnsembleAxis.HorizontalChecks
VERTICAL = ensemble_native.SerialEnsembleAxis.VerticalBits

#: The axes that interact. Everything crossed here can, in principle, make a
#: combination rule with everything else here; the output-neutral axes that
#: cannot are crossed by the generated cross-table instead.
SWEEP_AXES: dict[str, tuple[Any, ...]] = {
    "simd_mode": tuple(ensemble_native.SerialEnsembleSimdMode.__members__.values()),
    "execution_policy": tuple(
        ensemble_native.SerialEnsembleExecutionPolicy.__members__.values()
    ),
    "message_precision": tuple(
        ensemble_native.SerialEnsembleMessagePrecision.__members__.values()
    ),
    "node_lane_mode": tuple(
        ensemble_native.SerialEnsembleNodeLaneMode.__members__.values()
    ),
    "convergence_check": tuple(
        ensemble_native.SerialEnsembleConvergenceCheck.__members__.values()
    ),
    "member_family": tuple(
        ensemble_native.SerialEnsembleMemberFamily.__members__.values()
    ),
    "member_cutoff": ("complete_round", "arrival"),
}

# : The shapes and axes, and the repair options where the class has them. The
# : integer stores refuse members on both axes and accept vertical ones.
SWEEP_SHAPES: tuple[tuple[int, Any], ...] = (
    (1, HORIZONTAL),
    (4, HORIZONTAL),
    (4, VERTICAL),
    (4, "mixed"),
)
TAIL_SOLVERS = tuple(ensemble_native.SerialEnsembleTailSolver.__members__.values())


def _sweep_cells(class_name: str) -> Iterator[dict[str, Any]]:
    names = tuple(SWEEP_AXES)
    for values in itertools.product(*(SWEEP_AXES[name] for name in names)):
        options = dict(zip(names, values))
        for ensemble_size, axis in SWEEP_SHAPES:
            cell = dict(
                options,
                ensemble_size=ensemble_size,
                axes=(
                    [HORIZONTAL, VERTICAL, HORIZONTAL, HORIZONTAL]
                    if axis == "mixed"
                    else [axis]
                ),
                max_iterations=4,
                message_frac_bits=6,
            )
            if class_name == "SerialScheduleEnsemble":
                yield cell
                continue
            for tail_solver in TAIL_SOLVERS:
                yield dict(cell, tail_solver=tail_solver)


@pytest.mark.parametrize("class_name", sorted(CLASSES))
def test_every_combination_constructs_or_refuses_with_a_documented_message(
    class_name: str,
) -> None:
    """No combination refuses with an unlisted sentence. The sweep must contain accepted and refused ones and reach every
    sentence that it can.
    """
    documented = CONTRACT_MESSAGES
    decoder_class = CLASSES[class_name]["f32"]
    accepted = 0
    seen: dict[str, int] = {}
    for cell in _sweep_cells(class_name):
        try:
            decoder_class(pcm=PCM, channel_probs=PROBABILITIES, **cell)
            accepted += 1
        except (RuntimeError, ValueError) as error:
            message = str(error)
            seen[message] = seen.get(message, 0) + 1
            assert message in documented, (
                f"{class_name} refused a combination with an UNDOCUMENTED "
                f"message:\n  {message}\nconfiguration: "
                f"{ {k: getattr(v, 'name', v) for k, v in cell.items()} }\n"
                "Add it to CONTRACT_MESSAGES, with its reason, or stop "
                "refusing it."
            )
    assert accepted > 0, "the sweep accepted nothing; the fixture is wrong"
    assert seen, "the sweep refused nothing; the rules are not being reached"
    # The sweep's own coverage.
    expected = {
        "int16 message precision requires simd_mode=force",
        "int16 message precision supports a single-axis member set; "
        "this one mixes horizontal and vertical members",
        "PathParallelLatency requires multiple ensemble members",
        "AsyncMemberCohort requires multiple ensemble members",
        # The int8 member store's combination refusal (its Force refusal is a
        # capability sentence, decided at preparation).
        "int8 message precision supports a single-axis member set; "
        "this one mixes horizontal and vertical members",
    }
    # Under a scalar process cap the int16 store decodes on its scalar oracle and
    # does not need Force, so the rule is not reached.
    int16_force = "int16 message precision requires simd_mode=force"
    if process_scalar_capped():
        expected.discard(int16_force)
        assert int16_force not in seen, "the scalar cap did not waive int16's Force rule"
    missing = expected - set(seen)
    assert not missing, (
        f"the sweep never reached {sorted(missing)}; either the rule is gone "
        "or the crossed axes no longer produce the shape that triggers it"
    )


FORCE, PRECISION = ensemble_native.SerialEnsembleSimdMode.Force, ensemble_native.SerialEnsembleMessagePrecision
EVERY_LAYER = ensemble_native.SerialEnsembleConvergenceCheck.EveryLayer
LAYERED = ensemble_native.SerialEnsembleMemberFamily.Layered

#: One bad value, or two whose order the message shows, with the words that name it.
VALUE_CELLS: dict[str, tuple[dict[str, Any], str]] = {
    "member_count": ({"ensemble_size": 129}, "ensemble_size must be in [1, 128]"),
    "correction_limit-high": ({"ensemble_size": 2, "correction_limit": 5}, "correction_limit must be in [1, ensemble_size]"),
    "correction_limit-low": ({"ensemble_size": 2, "correction_limit": 0}, "correction_limit must be in [1, ensemble_size]"),
    "max_iterations": ({"max_iterations": 0}, "max_iterations must be positive"),
    "frac_bits-low": ({"message_frac_bits": 4}, "fractional_bits must be in [5, 8]"),
    "frac_bits-high": ({"message_frac_bits": 9}, "fractional_bits must be in [5, 8]"),
    "offset": ({"min_sum_offset": -1.0}, "min_sum_offset must be finite and non-negative"),
    "normalization-zero": ({"min_sum_normalization": 0.0}, "min_sum_normalization must be finite and positive"),
    "normalization-above-one": ({"min_sum_normalization": 2.0}, "min_sum_normalization must not exceed 1"),
    "clamp": ({"min_sum_clamp": -1.0}, "min_sum_clamp must be finite and non-negative"),
    "axes-length": ({"ensemble_size": 2, "axes": [HORIZONTAL] * 3}, "axes must contain one entry or one entry per member"),
    "int8-clamp": ({"ensemble_size": 4, "message_precision": PRECISION.Int8, "min_sum_clamp": 1.0},
                   "int8 message precision runs no min_sum_clamp"),
    "int8-bits": ({"ensemble_size": 4, "message_precision": PRECISION.Int8, "message_frac_bits": 7},
                  "fractional_bits must be in [0, 6] for the int8 store"),
    "int16-freeze": ({"ensemble_size": 4, "simd_mode": FORCE, "message_precision": PRECISION.Int16,
                      "sticky_posterior": False},
                     "sticky_posterior is the int8 store's posterior freeze"),
    "int16-offset": ({"ensemble_size": 4, "simd_mode": FORCE, "message_precision": PRECISION.Int16, "min_sum_offset": 1e-9},
                     "min_sum_offset quantises to zero"),
    "int16-clamp": ({"ensemble_size": 4, "simd_mode": FORCE, "message_precision": PRECISION.Int16, "min_sum_clamp": 1e-9},
                    "min_sum_clamp quantises to zero"),
    "int16-layer-checks": ({"ensemble_size": 2, "simd_mode": FORCE, "message_precision": PRECISION.Int16,
                            "convergence_check": EVERY_LAYER},
                           "EveryLayer is not implemented on the int16/int8 member stores"),
    "int8-layer-checks": ({"ensemble_size": 2, "message_precision": PRECISION.Int8, "convergence_check": EVERY_LAYER},
                          "EveryLayer is not implemented on the int16/int8 member stores"),
    "force-layer-checks": ({"ensemble_size": 2, "simd_mode": FORCE, "convergence_check": EVERY_LAYER},
                           "SIMD does not implement the EveryLayer checkpoint policy"),
    "members-beside-a-family": ({"members": "EXPLICIT", "member_family": LAYERED},
                                "explicit members cannot be combined with"),
    "layered-on-two-axes": ({"ensemble_size": 2, "member_family": LAYERED, "axes": [HORIZONTAL, VERTICAL]},
                            "a layered cohort colours one conflict graph"),
    "one-member-team": ({"ensemble_size": 1,
                         "execution_policy": ensemble_native.SerialEnsembleExecutionPolicy.PathParallelLatency},
                        "PathParallelLatency requires"),
    "one-member-cohort": ({"ensemble_size": 1,
                           "execution_policy": ensemble_native.SerialEnsembleExecutionPolicy.AsyncMemberCohort},
                          "AsyncMemberCohort requires"),
    "one-member-limit": ({"ensemble_size": 1, "correction_limit": 2}, "correction_limit must be in [1, ensemble_size]"),
    "offset-before-normalization": ({"ensemble_size": 1, "min_sum_offset": -1.0, "min_sum_normalization": 0.0},
                                    "min_sum_offset must"),
    "iterations-before-normalization": ({"ensemble_size": 1, "max_iterations": 0, "min_sum_normalization": 0.0},
                                        "max_iterations must"),
    "limit-before-normalization": ({"ensemble_size": 1, "correction_limit": 2, "min_sum_normalization": 0.0},
                                   "correction_limit must"),
}


@pytest.mark.parametrize("dtype", ("f32", "f64"))
@pytest.mark.parametrize("class_name", sorted(CLASSES))
@pytest.mark.parametrize("cell", VALUE_CELLS)
def test_a_bad_value_is_refused_by_its_name_on_every_class(cell: str, class_name: str, dtype: str) -> None:
    overrides, words = VALUE_CELLS[cell]
    options = dict(pcm=PCM, channel_probs=PROBABILITIES, max_iterations=4) | overrides
    if "members" in options:
        options["members"] = ensemble_native.generate_layered_members(PCM, ensemble_size=2, seed=0)[0]
    with pytest.raises((RuntimeError, ValueError), match=re.escape(words)) as refusal:
        CLASSES[class_name][dtype](**options)
    assert str(refusal.value) in CONTRACT_MESSAGES


def test_what_has_no_repair_of_each_member_says_so():
    """The tiles, the integer stores, CUDA, a window and a decoder of one path. The last names the decoder that has it."""
    options = dict(channel_probs=PROBABILITIES, ensemble_size=2, max_iterations=4, repair_each_member=True)
    for refused, words in ((dict(_simd_mode=FORCE), "simd_mode=Force"), (dict(precision="i16"), "float member store"),
                           (dict(precision="i8"), "float member store"), (dict(backend="cuda"), "CPU option")):
        with pytest.raises((ValueError, RuntimeError)) as refusal:
            EnsembleBpLsdDecoder(PCM, **options, **refused)
        assert words in str(refusal.value) or (process_scalar_capped() and is_unavailable_isa_refusal(str(refusal.value)))
    lsd, own = RepairOptions("lsd"), dict(max_iterations=4, repair_each_member=True)
    window = DecodingPlan("vibe", options=dict(own, ensemble_size=2), window=WindowOptions(window=3, commit=1, rounds=6),
                          repair=lsd)
    with pytest.raises(ValueError, match="repair_each_member"):
        window.compile(np.eye(6, dtype=np.uint8), channel_probs=[0.1] * 6, detector_rounds=range(6))
    with pytest.raises(ValueError, match=re.escape(
            "(repair_each_member=True runs on the CPU full-matrix ensemble pipelines: ldpc.Vibe on a matrix, with its LSD-0 repair "
            "or repair='osd')")):
        DecodingPlan("bp", options=own, repair=lsd).compile(PCM, channel_probs=PROBABILITIES)
    for repair in ("lsd", "osd"):
        built = ldpc.Vibe(PCM, channel_probs=PROBABILITIES, ensemble_size=2, repair=repair, **own)
        assert built.repair_each_member is True
