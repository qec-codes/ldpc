"""The zero-bit parity-check matrix, through every SingleScanFlooding rule.

``PCM`` requires its dimensions to be non-negative and nothing more, so a
matrix with checks but no bits is an ordinary shape. Over such a matrix an
all-zero syndrome is satisfied on arrival and returns from the converged
shortcut, but a nonzero one is unsatisfiable (no bits exist to explain it),
and unsatisfiable is a decoding failure, which is a supported result. The
schedule therefore runs its whole iteration budget with empty posterior buffers,
and each of the three check-update rules owns its own per-iteration reset of the
posterior to the channel priors.

That reset is the reason this module exists: with no bits, both of its
pointers are ``vector::data()`` on an empty vector, which is null, and a null
pointer is one thing ``memcpy`` may not be handed even for a length of zero.
The three bodies skip the copy. Nothing observable changes (a
copy of zero bytes transfers nothing), so these cells pin the *reachability* of
the path: that the shortcut is not what answers, that the full budget runs, and
that both the single-shot and the batch entry point get there.

The integer BP+OSD-0 and BP+LSD-0 cells take the same geometry through the
round-minimum history, their default: its plane has no columns, but each shot
still keeps a written flag, and a failed shot hands repair its empty row. They
must answer as float does: a ``(shots, 0)`` block with converged flags, and an
empty single-shot row.

Notation
--------
``rule``       one of the three check-update rules ``SingleScanFlooding``
               dispatches to: ``MinSum``, ``ProductSum`` and
               ``ProductSumProbabilityRatios``. Each selects a distinct
               schedule body with its own prior reset, so one cell per
               (precision, rule) is the minimum that touches them all.
``budget``     ``max_iterations``: what an unsatisfiable shot spends in full,
               and what separates it from the zero-iteration shortcut.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import decode_info, decoder_named

import ldpc


#: Every check-update rule ``SingleScanFlooding`` supports, at both precisions.
CELLS = [
    (class_name, rule)
    for class_name in ("BpDecoder@f32", "BpDecoder@f64")
    for rule in ("MinSum", "ProductSum", "ProductSumProbabilityRatios")
]

BUDGET = 10


def _zero_bit_decoder(class_name, rule):
    """Three checks, no bits: valid geometry, empty posterior buffers."""
    pcm = ldpc.PCM(3, 0, [0, 0, 0, 0], [])
    return decoder_named(class_name)(
        problem=pcm,
        channel_probs=[],
        max_iterations=BUDGET,
        schedule=ldpc.BpSchedule.SingleScanFlooding,
        check_update=getattr(ldpc.BpCheckUpdate, rule),
    )


def test_a_zero_dimension_matrix_is_accepted_and_a_negative_one_is_not():
    """The premise these cells rest on: the geometry is legal input."""
    assert ldpc.PCM(3, 0, [0, 0, 0, 0], []).bit_count == 0
    assert ldpc.PCM(0, 3, [0], []).check_count == 0
    with pytest.raises(RuntimeError, match="non-negative"):
        ldpc.PCM(-1, 3, [0], [])


@pytest.mark.parametrize("class_name,rule", CELLS)
def test_the_single_shot_schedule_runs_its_budget_over_no_bits(class_name, rule):
    decoder = _zero_bit_decoder(class_name, rule)

    correction, iterations, converged = decode_info(decoder, [1, 0, 0])

    assert np.asarray(correction).shape == (0,)
    # The empty correction alone proves nothing: the converged shortcut
    # returns an empty correction too, without entering the schedule. The
    # iteration count is what separates them.
    assert iterations == BUDGET, "the shortcut answered; the schedule never ran"
    assert converged is False
    assert decoder.iter == BUDGET
    assert decoder.converged is False


@pytest.mark.parametrize("class_name,rule", CELLS)
@pytest.mark.parametrize("as_array", (False, True))
def test_the_batch_route_reaches_the_same_schedule(class_name, rule, as_array):
    decoder = _zero_bit_decoder(class_name, rule)
    syndromes = [[1, 0, 0], [0, 0, 0]]
    if as_array:
        syndromes = np.asarray(syndromes, dtype=np.uint8)

    rows, iterations = decoder.batch_decode(syndromes, num_threads=1, details=True)
    iterations = iterations.iterations

    rows = np.asarray(rows)
    assert rows.shape == (2, 0)
    assert rows.dtype == np.uint8
    # Row 0 is the unsatisfiable shot and spends the full budget; row 1 is
    # all zero and is answered before the schedule starts.
    np.testing.assert_array_equal(
        np.asarray(iterations), np.array([BUDGET, 0], dtype=np.int32))


@pytest.mark.parametrize("class_name,rule", CELLS)
def test_an_all_zero_syndrome_still_takes_the_shortcut(class_name, rule):
    """The control: the same geometry, answered without running the schedule."""
    decoder = _zero_bit_decoder(class_name, rule)

    correction, iterations, converged = decode_info(decoder, [0, 0, 0])

    assert np.asarray(correction).shape == (0,)
    assert iterations == 0
    assert converged is True


#: The integer BP+OSD-0 / BP+LSD-0 pipelines, whose default round-minimum
#: history keeps a written flag per shot even where the plane has no columns.
REPAIR_CELLS = [
    (class_name, precision, schedule)
    for class_name in ("BpOsdDecoder", "BpLsdDecoder")
    for precision in ("i16", "i8")
    for schedule in ("SerialHorizontalCheckwise", "SerialVerticalBitwise", "Flooding")
]


def _zero_bit_repair(class_name, precision, schedule):
    return decoder_named(class_name)(
        ldpc.PCM(3, 0, [0, 0, 0, 0], []), channel_probs=np.zeros(0),
        precision=precision, max_iterations=4, schedule=schedule)


@pytest.mark.parametrize("class_name,precision,schedule", REPAIR_CELLS)
@pytest.mark.parametrize("threads", (1, 4))
def test_an_integer_repair_pipeline_answers_a_matrix_with_no_columns_as_float_does(
        class_name, precision, schedule, threads):
    """A (shots, 0) block for satisfied shots, and float's empty rows and flags for an unsatisfiable one."""
    integer = _zero_bit_repair(class_name, precision, schedule)
    floating = _zero_bit_repair(class_name, "f32", schedule)
    for shots in (1, 3):
        zero = np.zeros((shots, 3), np.uint8)
        rows, iterations = integer.batch_decode(zero, num_threads=threads, details=True)
        iterations = iterations.iterations
        expected_rows, expected_iterations = floating.batch_decode(zero, num_threads=threads, details=True)
        expected_iterations = expected_iterations.iterations
        assert np.asarray(rows).shape == (shots, 0)
        np.testing.assert_array_equal(rows, expected_rows)
        np.testing.assert_array_equal(iterations, expected_iterations)
        unsatisfiable = zero.copy()
        unsatisfiable[:, 0] = 1
        rows, details = integer.batch_decode(unsatisfiable, num_threads=threads, details=True)
        expected_rows, expected_details = floating.batch_decode(unsatisfiable, num_threads=threads, details=True)
        assert np.asarray(rows).shape == (shots, 0)
        np.testing.assert_array_equal(rows, expected_rows)
        assert details.converged.tolist() == expected_details.converged.tolist() == [0] * shots
    one = [1, 0, 0]
    np.testing.assert_array_equal(np.asarray(integer.decode(one)), np.asarray(floating.decode(one)))
    assert np.asarray(integer.decode(one)).shape == (0,)
