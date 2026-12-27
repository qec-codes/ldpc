"""The rules of an ensemble, each against an oracle outside it.

The oracle decodes every member alone with ``BpDecoder`` and forms from the rounds and corrections what the ensemble has to
publish: the shot ends with the round of its K-th proof, every member that proved by then is a candidate, the candidate of
the lowest prior cost wins, and the lower member at equal cost. Where none proves, the mean of the first two members'
normalised posteriors goes to the repair, once a shot.

Here the ensemble runs its scalar loop. ``test_ensemble_routes.py`` holds every other route to it.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
from scipy import sparse

import ldpc
from _helpers import (
    batch_info, decode_info, ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder,
    row_weight_four_pcm)

H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
FORCE = native.SerialEnsembleSimdMode.Force
EVERY_LAYER = native.SerialEnsembleConvergenceCheck.EveryLayer
SCHEDULE = {H: ldpc.BpSchedule.SerialHorizontalCheckwise, V: ldpc.BpSchedule.SerialVerticalBitwise}
AXES = {"H": [H], "V": [V], "HV": [H, V, H, V]}

def _graph():
    """16 rows and 40 bits of two rows each. Its cycles make many corrections of one syndrome, so members disagree."""
    rng = np.random.default_rng(8)
    matrix = np.zeros((16, 40), dtype=np.uint8)
    for bit in range(40):
        matrix[rng.choice(16, size=2, replace=False), bit] = 1
    return matrix


GRAPH = _graph()
GRAPH_PRIORS = 0.001 * 200 ** np.random.default_rng(5).random(GRAPH.shape[1])
#: Twenty-four rows of four bits, on which members of two rounds fail often.
MATRIX = row_weight_four_pcm()
BITS = MATRIX.shape[1]
PRIORS = 0.03 + 0.09 * np.random.default_rng(0xC0FFEE).random(BITS)
OBSERVABLES = (np.random.default_rng(3).random((2, BITS)) < 0.5).astype(np.uint8)


def _syndromes(count, seed, matrix=MATRIX, weights=(2, 3, 4, 5, 6, 7)):
    """The syndromes of errors of these weights in turn."""
    rng = np.random.default_rng(seed)
    errors = np.zeros((count, matrix.shape[1]), dtype=np.uint8)
    for shot, error in enumerate(errors):
        error[rng.choice(len(error), size=weights[shot % len(weights)], replace=False)] = 1
    return np.ascontiguousarray(errors @ matrix.T % 2).astype(np.uint8)


def _ensemble(cls=EnsembleBpDecoder, matrix=MATRIX, priors=PRIORS, precision="f64", **options):
    if precision == "i16":
        options["_simd_mode"] = FORCE  # its one spelling; the backend is the scalar oracle's
    return cls(matrix, **dict(channel_probs=priors, precision=precision, backend="scalar", min_sum_normalization=0.75) |
               options)


class Alone:
    """The oracle: the members of an ensemble, each in a serial decoder of its own. An integer store takes an order, and a
    check at every layer exists, on ensembles only: there it is an ensemble of the one member."""

    def __init__(self, ensemble, matrix, priors, **options):
        common = dict(channel_probs=priors, max_iterations=ensemble.max_iterations, precision=ensemble.precision,
                      min_sum_normalization=0.75, backend="scalar")
        self.limit, self.budget = ensemble.correction_limit, ensemble.max_iterations
        if ensemble.precision.startswith("f") and not options:
            self.members = [ldpc.BpDecoder(matrix, **common, schedule=SCHEDULE[member.axis],
                                           layers=[[unit] for unit in member.order])
                            for member in ensemble.members]
        else:
            self.members = [EnsembleBpDecoder(matrix, **common, **options, members=[member]) for member in ensemble.members]
        lane = ldpc.BpDecoder(matrix, channel_probs=priors, precision="f64" if ensemble.precision == "f64" else "f32")
        llrs = np.asarray(lane.channel_llrs, dtype=np.float64)
        tail = np.log1p(np.exp(-np.abs(llrs)))
        self.cost_of_one, self.cost_of_zero = np.maximum(llrs, 0.0) + tail, np.maximum(-llrs, 0.0) + tail

    def cost(self, row):
        """The prior cost, added in the order of the bits, because the order decides which costs are equal."""
        return np.add.accumulate(np.where(row, self.cost_of_one, self.cost_of_zero))[-1]

    def decode(self, syndrome):
        """The round a shot ends with, its candidates, their costs, and the row of every member."""
        rows = [np.array(member.decode(syndrome), dtype=np.uint8) for member in self.members]
        rounds = [member.iter if member.converged else None for member in self.members]
        proofs = sorted(proof for proof in rounds if proof is not None)
        end = proofs[self.limit - 1] if len(proofs) >= self.limit else self.budget
        candidates = [member for member, proof in enumerate(rounds) if proof is not None and proof <= end]
        return end, candidates, [self.cost(rows[member]) for member in candidates], rows


def _unit(posterior):
    """The posterior over its Euclidean norm: squares in eight sums by the bit's index modulo eight, added in order."""
    squares = np.asarray(posterior, dtype=np.float64) ** 2
    lanes = [np.add.accumulate(squares[lane::8])[-1] if squares[lane::8].size else 0.0 for lane in range(8)]
    norm = np.sqrt(np.add.accumulate(lanes)[-1])
    return np.asarray(posterior, dtype=np.float64) / norm if norm else np.zeros(len(squares))


def _hold_to_the_oracle(ensemble, alone, matrix, syndromes):
    """Compares every shot and returns how often each case occurred."""
    seen = dict(late=0, overshoot=0, short=0, higher_member=0, tie=0, failed=0)
    for syndrome in syndromes:
        correction, rounds, converged, selected, _axis, count = decode_info(ensemble, syndrome, correction=True)
        end, candidates, costs, rows = alone.decode(syndrome)
        assert (rounds, converged, count) == (end, bool(candidates), len(candidates))
        assert ensemble.last_converged_member_mask == sum(1 << member for member in candidates)
        if candidates:
            winner = candidates[int(np.argmin(costs))]  # the first of equal costs
            assert selected == winner
            np.testing.assert_array_equal(correction, rows[winner])
            np.testing.assert_array_equal(matrix @ correction % 2, syndrome)
            seen["higher_member"] += winner != candidates[0]
            seen["tie"] += costs.count(min(costs)) > 1
            seen["overshoot"] += len(candidates) > ensemble.correction_limit
            seen["short"] += len(candidates) < ensemble.correction_limit
            seen["late"] += len(candidates) < sum(member.converged for member in alone.members)
        else:
            seen["failed"] += 1
            assert selected == -1
            np.testing.assert_array_equal(correction, rows[0])
    return seen


CELLS = [(precision, axes, layered, 4, limit) for precision in ("f64", "f32", "i16", "i8") for axes in AXES
         for layered in (False, True) for limit in (1, 2, 4) if axes != "HV" or (precision.startswith("f") and not layered)]


@pytest.mark.parametrize("precision, axes, layered, members, limit", [
    *CELLS, ("f64", "H", False, 8, 3), ("f64", "H", False, 2, 2)])
def test_a_shot_ends_with_its_kth_proof_and_the_likeliest_candidate_wins(precision, axes, layered, members, limit):
    """The sample holds each case of the rule: a member that proves after the end, more candidates than K, fewer, a winner
    that is not the first candidate, equal costs, and shots without a proof."""
    ensemble = _ensemble(matrix=GRAPH, priors=GRAPH_PRIORS, precision=precision, axes=AXES[axes], layered=layered,
                         ensemble_size=members, correction_limit=limit, max_iterations=12, seed=20260831)
    syndromes = _syndromes(400, 3, GRAPH, (1, 2, 3, 4))
    seen = _hold_to_the_oracle(ensemble, Alone(ensemble, GRAPH, GRAPH_PRIORS), GRAPH, syndromes)
    assert seen["failed"] and seen["tie"]
    if limit < members:
        assert seen["overshoot"] and seen["late"]
    else:
        assert seen["short"]
    if limit > 1 and members > 2:
        assert seen["higher_member"]


@pytest.mark.parametrize("axes", AXES)
@pytest.mark.parametrize("limit", (1, 3))
def test_a_check_at_every_layer_keeps_the_rule(axes, limit):
    """A member may then prove inside a round; the candidates are still those of complete rounds."""
    check = dict(convergence_check=EVERY_LAYER)
    ensemble = _ensemble(matrix=GRAPH, priors=GRAPH_PRIORS, axes=AXES[axes], ensemble_size=4, correction_limit=limit,
                         max_iterations=12, seed=20260831, **check)
    syndromes = _syndromes(200, 3, GRAPH, (1, 2, 3, 4))
    seen = _hold_to_the_oracle(ensemble, Alone(ensemble, GRAPH, GRAPH_PRIORS, **check), GRAPH, syndromes)
    assert seen["failed"] and seen["overshoot"]


def _with_cancelling_entries(matrix, rng):
    """The matrix as coordinates, with some absent ones given twice: two ones at one place are a zero."""
    rows, columns = np.nonzero(matrix)
    twice = np.argwhere(matrix == 0)
    twice = np.tile(twice[rng.random(len(twice)) < 0.3], (2, 1))
    rows, columns = np.concatenate([rows, twice[:, 0]]), np.concatenate([columns, twice[:, 1]])
    return sparse.coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, columns)), shape=matrix.shape)


@pytest.mark.parametrize("precision", ("f32", "f64"))
def test_the_rule_holds_on_small_random_matrices(precision):
    """With empty rows and rows of one bit, one round to six, and syndromes that no error has. The row of a failed shot is
    member zero's, and the aggregate is the mean of the first two members' unit posteriors, bit for bit."""
    rng = np.random.default_rng(20260728)
    degrees, compared, failed = set(), 0, 0
    for trial in range(60):
        checks = int(rng.integers(2, 6))
        matrix = (rng.random((checks, int(rng.integers(checks, 9)))) < 0.4).astype(np.uint8)
        priors = rng.uniform(0.01, 0.25, matrix.shape[1])
        options = dict(matrix=_with_cancelling_entries(matrix, rng) if trial % 2 else matrix, priors=priors,
                       precision=precision, max_iterations=1 + trial % 6)
        try:
            ensemble = _ensemble(**options, axes=AXES["HV"], ensemble_size=4, correction_limit=2, seed=trial)
        except ValueError as error:
            assert "distinct serial schedules" in str(error)
            continue
        degrees.update(matrix.sum(axis=1).tolist())
        alone = Alone(ensemble, matrix, priors)
        for syndrome in rng.integers(0, 2, (8, checks), dtype=np.uint8):
            failed_before = failed
            failed += _hold_to_the_oracle(ensemble, alone, matrix, [syndrome])["failed"]
            compared += 1
            if failed > failed_before and syndrome.any():
                mean = (_unit(alone.members[0].log_prob_ratios) + _unit(alone.members[1].log_prob_ratios)) * 0.5
                assert ensemble.last_aggregate_llrs.tobytes() == mean.astype(ensemble.last_aggregate_llrs.dtype).tobytes()
    assert compared > 300 and failed > 50 and {0, 1} < degrees


@pytest.mark.parametrize("cls", (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder))
def test_the_flips_are_those_of_the_correction(cls):
    decoder = _ensemble(cls, ensemble_size=4, max_iterations=3, logical_observables=OBSERVABLES)
    syndromes = _syndromes(48, 5)
    corrections = np.asarray(decoder.batch_decode_correction(syndromes, num_threads=1))
    np.testing.assert_array_equal(decoder.batch_decode(syndromes, num_threads=1), corrections @ OBSERVABLES.T % 2)
    np.testing.assert_array_equal([decoder.decode(row) for row in syndromes], corrections @ OBSERVABLES.T % 2)


# ---------------------------------------------------------------------------
# The repair
# ---------------------------------------------------------------------------

REPAIRS = pytest.mark.parametrize("cls, solver, count", [
    (EnsembleBpLsdDecoder, ldpc.LsdDecoder, "lsd_invocations"), (EnsembleBpOsdDecoder, ldpc.OsdDecoder, "osd_invocations")],
    ids=("lsd", "osd"))


@functools.cache
def _round_minimum(member, syndrome):
    """The least posterior of each bit over the two rounds, from decoders that stop after one and after two."""
    return np.minimum(*(np.asarray(_posterior(member, syndrome, rounds), dtype=np.float64) for rounds in (1, 2)))


def _posterior(order, syndrome, rounds):
    decoder = ldpc.BpDecoder(MATRIX, channel_probs=PRIORS, max_iterations=rounds, precision="f64",
                             min_sum_normalization=0.75,
                             schedule=SCHEDULE[H], layers=[[unit] for unit in order], backend="scalar")
    decoder.decode(np.frombuffer(syndrome, dtype=np.uint8))
    return np.array(decoder.log_prob_ratios)


@REPAIRS
@pytest.mark.parametrize("limit", (1, 4))
@pytest.mark.parametrize("history", ("final", "round_minimum"))
def test_the_repair_runs_once_on_a_shot_without_a_proof_and_reads_the_aggregate(cls, solver, count, history, limit):
    """A failed row is that of a solver of its own on the aggregate of the last posteriors, or of the least ones over the
    rounds. A shot with any proof keeps the row of the ensemble without a repair, also below K proofs."""
    options = dict(ensemble_size=4, correction_limit=limit, max_iterations=2, seed=20260831)
    decoder = _ensemble(cls, **options, llr_history=history, failure_aggregate="first_two")
    bare, alone = _ensemble(**options), solver(MATRIX, channel_probs=PRIORS, precision="f64")
    syndromes = _syndromes(64, 20260834)
    repaired = []
    for threads in (1, 3):
        rows, _rounds, converged, selected, used = map(np.asarray, batch_info(decoder, syndromes, threads))
        np.testing.assert_array_equal(used == 1, converged == 0)
        np.testing.assert_array_equal(used == 1, selected == -1)
        assert getattr(decoder, count) == used.sum()
        for row, syndrome, failed in zip(rows, syndromes, used, strict=True):
            expected = np.asarray(bare.decode(syndrome))
            assert bare.converged != failed
            if failed:
                units = [bare.last_aggregate_llrs] if history == "final" else [
                    _unit(_round_minimum(tuple(member.order), syndrome.tobytes())) for member in bare.members[:2]]
                expected = np.asarray(alone.decode(syndrome, llrs=sum(units) / len(units)))
                last = np.asarray(alone.decode(syndrome, llrs=np.asarray(bare.last_aggregate_llrs, dtype=np.float64)))
                repaired.append(np.array_equal(expected, last))
            np.testing.assert_array_equal(row, expected)
            np.testing.assert_array_equal(MATRIX @ row % 2, syndrome)
    assert 10 <= len(repaired) < 2 * len(syndromes) - 10
    assert history == "final" or not all(repaired), "the least posteriors never changed a repair"


@REPAIRS
@pytest.mark.parametrize("members, options", [
    (1, {}), (4, {}), (4, dict(axes=[V])), (4, dict(axes=AXES["HV"])), (4, dict(layered=True)),
    (4, dict(convergence_check=EVERY_LAYER))],
    ids=("one", "horizontal", "vertical", "both axes", "layered", "every layer"))
def test_the_counter_is_the_number_of_failed_shots(cls, solver, count, members, options):
    """In a batch, for one shot, and at zero for a batch of zero syndromes. With one member it is what ``BpDecoder``
    fails."""
    options = dict(max_iterations=2, seed=20260808, ensemble_size=members, failure_aggregate="first_two",
                   collect_statistics=True) | options
    decoder = _ensemble(cls, **options)
    syndromes = _syndromes(96, 20260844)
    rows, _rounds, converged, _selected, used = map(np.asarray, batch_info(decoder, syndromes, 3))
    failures = int((converged == 0).sum())
    assert 0 < failures == used.sum() == getattr(decoder, count) < len(syndromes)
    np.testing.assert_array_equal(rows @ MATRIX.T % 2, syndromes)
    if members == 1:
        single = ldpc.BpDecoder(MATRIX, channel_probs=PRIORS, max_iterations=2, schedule=SCHEDULE[H], precision="f64",
                                min_sum_normalization=0.75)
        assert failures == sum(not (single.decode(row) is None or single.converged) for row in syndromes)
    else:
        assert decoder.counters["all_members_failed_shots"] == failures
    for shot in (int(np.argmin(converged)), int(np.argmax(converged))):
        decoder.decode(syndromes[shot])
        assert getattr(decoder, count) == 1 - converged[shot]
    assert not np.asarray(decoder.batch_decode(np.zeros((32, len(MATRIX)), dtype=np.uint8), num_threads=3)).any()
    assert getattr(decoder, count) == 0
