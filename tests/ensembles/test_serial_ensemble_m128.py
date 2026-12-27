"""More than 64 members, up to the 128 that an ensemble can have: the sets of members take two words.

A member is one of two orders of the Hamming code. In one BP proves the syndrome in a round, and in the other never. The rows
are known by hand.
"""

from __future__ import annotations

import numpy as np
import pytest

from _helpers import (
    batch_info, ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder,
    fixed_degree_matrix,
    is_unavailable_isa_refusal, sampled_syndromes)
from test_ensemble_routes import BATCH_ROUTES, SCALAR, SHOT_ROUTES

MODE = native.SerialEnsembleSimdMode
PCM = np.array([[1, 1, 0, 1, 1, 0, 0], [1, 0, 1, 1, 0, 1, 0], [0, 1, 1, 1, 0, 0, 1]], dtype=np.uint8)
OBSERVABLES = np.array([[1, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1]], dtype=np.uint8)
#: Of each axis the order that fails, the order that solves, the syndrome and its correction.
CASES = {
    native.SerialEnsembleAxis.HorizontalChecks: ([2, 0, 1], [0, 1, 2], [0, 0, 1], [0, 0, 0, 0, 0, 0, 1]),
    native.SerialEnsembleAxis.VerticalBits: ([0, 1, 3, 2, 4, 5, 6], list(range(7)), [0, 1, 1], [0, 0, 1, 0, 0, 0, 0])}
ROUTES = dict(scalar=SCALAR, **BATCH_ROUTES, **SHOT_ROUTES)
STORES = ("f32", "f64", "i16", "i8")
axes = pytest.mark.parametrize("axis", CASES, ids=("horizontal", "vertical"))
pytestmark = pytest.mark.filterwarnings("ignore::ldpc.QuantizationWarning")


def _build(axis, count, winners, cls=EnsembleBpDecoder, problem=PCM, **options):
    if options.get("precision") == "i16":
        options["_simd_mode"] = MODE.Force  # its one spelling, under a scalar cap too
    if problem is PCM:
        fails, solves = CASES[axis][:2]
        options["members"] = [native.SerialEnsembleMember(axis, solves if member in winners else fails)
                              for member in range(count)]
    settings = dict(channel_probs=np.full(problem.shape[1], 0.1), max_iterations=2, collect_statistics=True)
    try:
        return cls(problem, **settings | options)
    except RuntimeError as error:
        if is_unavailable_isa_refusal(str(error)) or "requires a build with OpenMP" in str(error):
            pytest.skip(str(error))
        raise


@pytest.mark.parametrize("precision, route", [(store, route) for store in STORES for route in ROUTES
                                              if (store, route) != ("i16", "shot by shot")])  # it has no scalar loop there
@axes
@pytest.mark.parametrize("count, winner", ((65, 64), (128, 127)))
def test_the_last_member_alone_solves_the_shot(axis, precision, route, count, winner):
    """In a batch, alone and as flips, after a call of zero shots and after a refused one."""
    _fails, _solves, syndrome, correction = CASES[axis]
    decoder = _build(axis, count, {winner}, precision=precision, **ROUTES[route])
    flips = _build(axis, count, {winner}, precision=precision, logical_observables=OBSERVABLES, **ROUTES[route])
    for shots in (65, 1, 17):
        rows = np.tile(np.array(syndrome, dtype=np.uint8), (shots, 1))
        rows[4:5] = 0
        solved = rows.any(axis=1)
        expected = np.where(solved[:, None], correction, 0)
        published, rounds, converged, member = batch_info(decoder, rows, 3)
        np.testing.assert_array_equal(published, expected)
        np.testing.assert_array_equal(np.asarray(rounds) > 0, solved)
        np.testing.assert_array_equal(member, np.where(solved, winner, 0))
        assert np.all(converged)
        np.testing.assert_array_equal(flips.batch_decode(rows, num_threads=3), expected @ OBSERVABLES.T % 2)
        with pytest.raises(ValueError, match="syndrome entries must be binary"):
            decoder.batch_decode(rows | 2, num_threads=3)
        assert not decoder.batch_decode(np.zeros_like(rows), num_threads=3).any()
    for row, mask in ((syndrome, 1 << winner), ([0, 0, 0], (1 << count) - 1), (syndrome, 1 << winner)):
        assert decoder.decode(np.array(row, dtype=np.uint8)).tolist() == (correction if any(row) else [0] * 7)
        assert decoder.last_converged_member_mask == mask and decoder.last_candidate_count == mask.bit_count()
        assert decoder.last_selected_member == (winner if any(row) else 0)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("limit", (1, 63, 64, 65, 127, 128))
def test_a_round_keeps_the_proofs_of_both_words(route, limit):
    """All that prove in the round count, however few the limit asks for, and the first of equal corrections is chosen."""
    axis = native.SerialEnsembleAxis.HorizontalChecks
    for winners in (set(range(128)), {63, 64}):
        decoder = _build(axis, 128, winners, correction_limit=limit, **ROUTES[route])
        assert decoder.decode(np.array(CASES[axis][2], dtype=np.uint8)).tolist() == CASES[axis][3]
        assert decoder.last_converged_member_mask == sum(1 << member for member in winners)
        assert (decoder.last_selected_member, decoder.last_candidate_count) == (min(winners), len(winners))
        assert decoder.iter == (1 if len(winners) >= limit else 2)


@pytest.mark.parametrize("precision", STORES)
@axes
@pytest.mark.parametrize("cls, kind", ((EnsembleBpLsdDecoder, "lsd"), (EnsembleBpOsdDecoder, "osd")), ids=("lsd", "osd"))
def test_a_shot_that_no_member_solves_is_repaired_as_with_two(axis, precision, cls, kind):
    """Equal members have the rows of two of them."""
    rows = np.tile(np.array(CASES[axis][2], dtype=np.uint8), (17, 1))
    rows[3] = 0
    few, many = (_build(axis, count, (), cls, precision=precision) for count in (2, 128))
    for threads in (4, 1):
        for left, right in zip(batch_info(many, rows, threads), batch_info(few, rows, 1), strict=True):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(many.batch_decode(rows, num_threads=threads) @ PCM.T % 2, rows)
        assert many.counters["all_members_failed_shots"] == 16 and many.last_converged_member_mask == 0
        many.batch_decode(np.zeros_like(rows), num_threads=threads)
        assert getattr(many, f"{kind}_invocations") == 0


@pytest.mark.parametrize("count", (127, 128))
@pytest.mark.parametrize("precision", ("f32", "i8"))
def test_the_repair_rows_of_as_many_different_members_are_the_scalar_ones(count, precision):
    problem = fixed_degree_matrix(48, 96, 4, seed=5)
    syndromes = sampled_syndromes(problem, 80, rate=0.12, seed=5)
    options = dict(problem=problem, precision=precision, ensemble_size=count, max_iterations=6, seed=11,
                   failure_aggregate="both", llr_history="round_minimum")
    scalar, tiles = (_build(None, count, (), EnsembleBpLsdDecoder, **options, **ROUTES[route])
                     for route in ("scalar", "tiles"))
    expected = scalar.batch_decode(syndromes, num_threads=1)
    np.testing.assert_array_equal(tiles.batch_decode(syndromes, num_threads=4), expected)
    np.testing.assert_array_equal(expected @ problem.T % 2, syndromes)
    assert tiles.lsd_invocations == scalar.lsd_invocations > 0
