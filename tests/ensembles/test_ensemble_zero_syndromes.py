"""A zero syndrome has the zero correction, found without a round of BP or a repair, unless a prior is above one half.

Every route answers so, on its own table in ``test_ensemble_routes.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _helpers import batch_info, ensemble_native as native, EnsembleBpDecoder, is_unavailable_isa_refusal
from test_ensemble_routes import _build, _problem, ALL_CELLS, AXES, BATCH_ROUTES, SHOT_ROUTES

MODE, POLICY = native.SerialEnsembleSimdMode, native.SerialEnsembleExecutionPolicy
ROUTES = {**BATCH_ROUTES, **SHOT_ROUTES}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("kind", ("bare", "lsd", "osd"))
@pytest.mark.parametrize("graph", ("ragged", "layered"))
def test_a_zero_syndrome_runs_no_round_and_no_repair(graph, kind, route):
    """Each shot is classified once. One member runs no ensemble, and leaves the counters at zero."""
    matrix, _probabilities, _observables, syndromes = _problem(graph)
    ordinary = np.full(matrix.shape[1], 0.05)
    for members in (1, 4) if route in ("as built", "shot by shot") else (4,):
        decoder = _build(kind, graph, "f32", "H", members, 1, channel_probs=ordinary, **ROUTES[route])
        for rows in (np.zeros((64, len(matrix)), dtype=np.uint8), syndromes[:64], syndromes[1:2], syndromes[2:3]):
            zero = ~rows.any(axis=1)
            corrections, rounds, converged, member, *repaired = batch_info(decoder, rows, 3, correction=True)
            assert not corrections[zero].any() and not np.asarray(rounds)[zero].any()
            assert np.asarray(converged)[zero].all() and np.asarray(rounds)[~zero].all()
            assert (np.asarray(member)[zero] == 0).all()
            if kind != "bare":
                assert not repaired[0][zero].any()
                assert (getattr(decoder, f"{kind}_invocations") > 0) == repaired[0].any()
            counted = (decoder.counters["zero_syndrome_fastpath_shots"], decoder.counters["zero_classification_shot_scans"])
            assert counted == ((zero.sum(), len(rows)) if members > 1 else (0, 0))
        for row in (syndromes[1], syndromes[2]):
            correction = np.array(decoder.decode_correction(row))
            assert (decoder.iter == 0) == (not row.any()) and (row.any() or (decoder.converged and not correction.any()))
            assert decoder.counters["zero_classification_shot_scans"] == (members > 1)
            if members > 1 and not row.any():  # every member stands for the answer, and its posterior is the prior
                assert (decoder.last_selected_member, decoder.last_candidate_count) == (0, members)
                assert decoder.last_converged_member_mask == (1 << members) - 1
                if kind == "bare":
                    np.testing.assert_allclose(decoder.last_posterior_llrs, np.log(0.95 / 0.05), rtol=1e-6)


@pytest.mark.parametrize("store, axes, route", [cell for cell in ALL_CELLS if cell[1] != "HV"])
def test_a_prior_above_one_half_makes_a_zero_syndrome_run(store, axes, route):
    """The likeliest correction of three pairs and a bit of no check, all at 88 % or more, has every bit set: one round finds
    it, at either end of the fractional bits of an integer store and inside them."""
    matrix = np.zeros((3, 7), dtype=np.uint8)
    matrix[[0, 0, 1, 1, 2, 2], range(6)] = 1
    options = dict(channel_llrs=[-2.0] * 6 + [-3.0], precision=store, max_iterations=3, axes=AXES[axes],
                   collect_statistics=True, logical_observables=np.eye(7, dtype=np.uint8)[6:], **ROUTES[route])
    if store == "i16":
        options["_simd_mode"] = MODE.Force  # its one spelling, whichever route then runs
    several = options.get("_execution_policy") in (POLICY.AsyncMemberCohort, POLICY.PathParallelLatency)
    for bits in {"i16": (5, 6, 8), "i8": (0, 3, 6)}.get(store, (None,)):
        for members in (2, 4) if several else (1, 2, 4):
            try:
                decoder = EnsembleBpDecoder(matrix, ensemble_size=members, correction_limit=members, fractional_bits=bits,
                                            **options)
            except RuntimeError as error:
                if is_unavailable_isa_refusal(str(error)) or "requires a build with OpenMP" in str(error):
                    pytest.skip(str(error))
                raise
            for shots in (33, 1):
                target = np.zeros((shots, 3), dtype=np.uint8)
                rows, rounds, converged, member = batch_info(decoder, target, 4, correction=True)
                assert rows.all() and np.all(converged) and np.all(np.equal(rounds, 1)) and np.all(np.equal(member, 0))
                assert decoder.batch_decode(target, num_threads=4).tolist() == [[1]] * shots
                assert decoder.counters["zero_syndrome_fastpath_shots"] == 0
                assert members == 1 or decoder.counters["zero_classification_shot_scans"] == shots


@pytest.mark.parametrize("store", ("f32", "f64", "i16"))
def test_a_zero_shot_that_runs_counts_for_the_team_of_the_batch(store):
    """One such shot past a tile gives the last tile one more, and the team is sized for that number."""
    matrix = ldpc.PCM(6, 10, [0, 0, 1, 4, 7, 11, 16], [0, 1, 8, 2, 2, 3, 4, 0, 4, 5, 7, 1, 3, 6, 8, 9])
    try:
        decoder = EnsembleBpDecoder(
            matrix, precision=store, channel_llrs=[0., -0., .7, -.7, .7, -.7, 1.2, -1.2, 2., -2.], ensemble_size=8,
            max_iterations=3,
            correction_limit=5, seed=3, collect_statistics=True, _simd_mode=MODE.Force)
    except RuntimeError as error:
        if is_unavailable_isa_refusal(str(error)):
            pytest.skip(str(error))
        raise
    for shots in (9, 17):
        rows = np.tile(np.array([0, 1, 0, 1, 0, 1], dtype=np.uint8), (shots, 1))
        rows[0] = 0
        for left, right in zip(*(batch_info(decoder, rows, threads, correction=True) for threads in (1, 2)), strict=True):
            np.testing.assert_array_equal(left, right)
        assert decoder.counters["zero_syndrome_fastpath_shots"] == 0
        assert decoder.counters["zero_classification_shot_scans"] == shots
