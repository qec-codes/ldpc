"""What a repair class reports of its repairs: shots that have no solution, and the state that one call leaves.

``test_ensemble_rules.py`` and ``test_failure_aggregate.py`` hold which shots are repaired and from which rows, and
``test_ensemble_routes.py`` that every route repairs alike.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _helpers import (
    ensemble_native as native, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, hamming74_pcm, is_unavailable_isa_refusal)

H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
POLICY, MODE = native.SerialEnsembleExecutionPolicy, native.SerialEnsembleSimdMode
repairs = pytest.mark.parametrize("cls, kind", ((EnsembleBpLsdDecoder, "lsd"), (EnsembleBpOsdDecoder, "osd")),
                                  ids=("lsd", "osd"))

#: The Hamming code with a row of no bit: a syndrome with that bit set has no solution.
PCM = np.vstack([hamming74_pcm(), np.zeros((1, 7), dtype=np.uint8)])
IMPOSSIBLE = np.array([0, 0, 0, 1], dtype=np.uint8)
OBSERVABLES = np.array([[1, 0, 0, 1, 0, 0, 1], [0, 1, 1, 0, 0, 0, 0]], dtype=np.uint8)


def _build(cls, **options):
    settings = dict(channel_probs=[0.1] * 7, ensemble_size=2, seed=1, max_iterations=3, failure_aggregate="first_two")
    try:
        return cls(PCM, **settings | options)
    except RuntimeError as error:
        if is_unavailable_isa_refusal(str(error)) or "requires a build with OpenMP" in str(error):
            pytest.skip(str(error))
        raise


@repairs
@pytest.mark.parametrize("options", (
    dict(ensemble_size=1), dict(ensemble_size=1, precision="f64"), {}, dict(precision="f64"), dict(precision="i8"),
    dict(axes=[H, V]), dict(axes=[H, V], _execution_policy=POLICY.PathParallelLatency), dict(_simd_mode=MODE.Force)),
                         ids=str)
@pytest.mark.parametrize("observables", (None, OBSERVABLES), ids=("corrections", "flips"))
def test_a_shot_without_a_solution_returns_its_row_and_counts_one_solve(cls, kind, options, observables):
    """It is not converged and no batch ends with it: the solvable shots beside it get the rows that they have alone."""
    decoder = _build(cls, **options, logical_observables=observables)
    possible = np.array([[0, 1, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=np.uint8)
    alone = [np.array(decoder.decode(row)) for row in possible]
    row = np.array(decoder.decode(IMPOSSIBLE))
    used, solves = getattr(decoder, f"last_used_{kind}"), getattr(decoder, f"{kind}_invocations")
    assert (decoder.converged, used, solves) == (False, True, 1)
    for shots in (1, 5, 40):
        for threads in (1, 2):
            batch = np.vstack([np.tile(IMPOSSIBLE, (shots, 1)), possible])
            rows, details = decoder.batch_decode(batch, num_threads=threads, details=True)
            np.testing.assert_array_equal(rows, [row] * shots + alone)
            assert details.converged.tolist() == [0] * shots + [1] * 3
            assert (details.selected_member[:shots] == -1).all()
            assert getattr(decoder, f"{kind}_invocations") == np.count_nonzero(details.selected_member == -1)
            np.testing.assert_array_equal(decoder.batch_decode(batch, num_threads=threads), rows)
            assert getattr(decoder, f"{kind}_invocations") == np.count_nonzero(details.selected_member == -1)


@repairs
def test_a_batch_leaves_the_state_of_the_last_single_shot(cls, kind):
    """``last_used_*`` belongs to ``decode``; a batch of one shot reports its repair in the details and in the count."""
    decoder = _build(cls)
    for row, used in ((np.zeros(4, dtype=np.uint8), False), (IMPOSSIBLE, True), (np.zeros(4, dtype=np.uint8), False)):
        decoder.decode(row)
        assert getattr(decoder, f"last_used_{kind}") is used
        assert getattr(decoder, f"{kind}_invocations") == used
        _rows, details = decoder.batch_decode(IMPOSSIBLE[None], num_threads=1, details=True)
        assert details.selected_member.tolist() == [-1]
        assert getattr(decoder, f"{kind}_invocations") == 1
        assert getattr(decoder, f"last_used_{kind}") is used


@pytest.mark.parametrize("cls, kind", ((ldpc._core._EnsembleBpLsdDecoderF32, "lsd"),
                                       (ldpc._core._EnsembleBpOsdDecoderF32, "osd")),
                         ids=("lsd", "osd"))
def test_a_refused_shot_clears_the_count_of_the_call_before(cls, kind):
    decoder = cls(PCM, channel_probs=[0.1] * 7, ensemble_size=2, seed=1, max_iterations=1, collect_statistics=True,
                  tail_solver=native.SerialEnsembleTailSolver.Parallel)
    decoder.decode(IMPOSSIBLE.tolist())
    assert getattr(decoder, f"{kind}_invocations") == decoder.counters["repair_parallel_budgets_offered"] == 1
    with pytest.raises(ValueError, match="syndrome size does not match check_count"):
        decoder.decode([0])
    assert getattr(decoder, f"{kind}_invocations") == 0
    assert decoder.counters["repair_parallel_budgets_offered"] == decoder.counters["repair_solve_seconds"] == 0
    assert decoder._tail_solver_decline_reason == ""
