"""``member_cutoff='arrival'``: the candidates of a shot are the first K members that prove, whichever they are.

With several threads the winner depends on the timing, so the tests hold what is true of every outcome. The references are
decoders of one member each.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from _circuits import node_lane_sample
from _helpers import (
    batch_info, ensemble_native as native, EnsembleBpDecoder, is_unavailable_isa_refusal, omp_worker_budget,
    process_scalar_capped, runtime_worker_ceiling)

MODE, POLICY = native.SerialEnsembleSimdMode, native.SerialEnsembleExecutionPolicy
H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
ITERATIONS = 3

#: Policy, store, axes and threads. A set on both axes runs the cohort only with fewer threads than members.
EXECUTORS = {
    "cohort, horizontal": (POLICY.AsyncMemberCohort, "f32", [H] * 4, 3),
    "cohort, vertical": (POLICY.AsyncMemberCohort, "f32", [V] * 4, 3),
    "cohort, both axes": (POLICY.AsyncMemberCohort, "f32", [H, V] * 2, 2),
    "cohort, f64": (POLICY.AsyncMemberCohort, "f64", [H] * 4, 3),
    "cohort, i16": (POLICY.AsyncMemberCohort, "i16", [H] * 4, 3),
    "cohort, i8": (POLICY.AsyncMemberCohort, "i8", [H] * 4, 3),
    "team, both axes": (POLICY.PathParallelLatency, "f32", [H, H, V, V], 3),
    "team, i16": (POLICY.PathParallelLatency, "i16", [H] * 4, 2),
    "team, node lanes": (POLICY.PathParallelLatency, "f32", None, 3),
}


@functools.cache
def _rows():
    rows = node_lane_sample()[2]
    return np.ascontiguousarray(rows[rows.any(axis=1)][:96])


def _decoder(policy, store, axes, **options):
    """Four members of the d7 surface code: random ones on the named axes, or the layered ones that node lanes take."""
    pcm, probs, _rows_, members = node_lane_sample()
    if store == "i16" or policy is POLICY.AsyncMemberCohort:
        options.setdefault("_simd_mode", MODE.Force)
    if store == "i16" and process_scalar_capped():
        pytest.skip("the process cap runs the int16 scalar oracle, not this executor")
    shape = dict(ensemble_size=4, axes=axes, seed=7) if axes else dict(members=members)
    try:
        return EnsembleBpDecoder(pcm, **dict(channel_probs=probs, max_iterations=ITERATIONS, precision=store,
                                             correction_limit=1,
                                             _execution_policy=policy, collect_statistics=True) | shape | options)
    except RuntimeError as error:
        if is_unavailable_isa_refusal(str(error)) or "requires a build with OpenMP" in str(error):
            pytest.skip(str(error))
        raise


@functools.cache
def _alone(store, axes):
    """What each member publishes on its own: its rows, rounds and proofs, by member and shot."""
    pcm, probs, _rows_, _members = node_lane_sample()
    members = _decoder(POLICY.ShotParallel, store, list(axes) if axes else None).members
    solo = [batch_info(EnsembleBpDecoder(pcm, channel_probs=probs, members=[member], max_iterations=ITERATIONS,
                                         precision=store,
                                         **(dict(_simd_mode=MODE.Force) if store == "i16" else {})), _rows(), 1)
            for member in members]
    return tuple(np.stack([np.asarray(part[field]) for part in solo]) for field in range(3))


def _shots(decoder, threads):
    """The rows, rounds, proofs and winners of every shot; one call a shot on the member team, which takes one at a time."""
    if decoder._execution_policy is not POLICY.PathParallelLatency:
        return [np.asarray(part) for part in batch_info(decoder, _rows(), threads)]
    return [np.concatenate(parts) for parts in zip(*(
        [np.asarray(part) for part in batch_info(decoder, row[None, :], threads)] for row in _rows()))]


@pytest.mark.parametrize("limit", (1, 2, 4))
@pytest.mark.parametrize("executor", EXECUTORS)
def test_the_winner_is_a_member_that_proved(executor, limit):
    """A solved shot publishes the winner's own correction, and at K = 1 its own round. A shot fails exactly where every
    member fails, with the failed row of the complete-round rule. With K = M both rules have the same candidates and
    answer."""
    policy, store, axes, threads = EXECUTORS[executor]
    options = dict(correction_limit=limit)
    if min(runtime_worker_ceiling(), omp_worker_budget()) < threads:
        pytest.skip(f"this process has fewer than {threads} workers")
    decoder = _decoder(policy, store, axes, member_cutoff="arrival", **options)
    assert decoder.member_cutoff == "arrival"
    rows, rounds, proved, winners = _shots(decoder, threads)
    assert decoder.counters["selected_execution_policy"] is policy
    complete = _shots(_decoder(policy, store, axes, **options), threads)
    own_rows, own_rounds, own_proofs = _alone(store, tuple(axes) if axes else None)
    solved, shots = proved != 0, np.arange(len(rows))
    np.testing.assert_array_equal(solved, own_proofs.any(axis=0))
    assert solved.any() and not solved.all(), "the sample lacks a case"
    winner = winners[solved]
    assert own_proofs[winner, shots[solved]].all()
    np.testing.assert_array_equal(rows[solved], own_rows[winner, shots[solved]])
    if limit == 1:
        np.testing.assert_array_equal(rounds[solved], own_rounds[winner, shots[solved]])
    assert (winners[~solved] == -1).all()
    for left, right in zip((rows, rounds, proved, winners), complete, strict=True):
        np.testing.assert_array_equal(left[~solved], right[~solved])
        if limit == 4 and left is not rounds:
            np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("policy, mode, threads", [
    (POLICY.ShotParallel, MODE.Off, 1), (POLICY.ShotParallel, MODE.Force, 1), (POLICY.ShotParallel, MODE.Force, 3),
    (POLICY.PathParallelLatency, MODE.Off, 1), (POLICY.AsyncMemberCohort, MODE.Force, 1)],
    ids=("shot by shot", "tiles", "tiles of three workers", "team of one", "cohort of one"))
def test_members_run_in_turn_arrive_in_order_of_round_and_id(policy, mode, threads):
    """Where one thread runs all members of a shot, the candidates are the first K proofs in that order."""
    own_rows, own_rounds, own_proofs = _alone("f32", (H, V, H, V))
    shots = np.arange(len(_rows()))
    keys = np.where(own_proofs != 0, own_rounds * 4 + np.arange(4)[:, None], 1 << 20)
    first = keys.argmin(axis=0)
    solved = own_proofs.any(axis=0)
    decoder = _decoder(policy, "f32", [H, V, H, V], member_cutoff="arrival", _simd_mode=mode)
    rows, rounds, proved, winners = _shots(decoder, threads)
    np.testing.assert_array_equal(proved != 0, solved)
    np.testing.assert_array_equal(winners[solved], first[solved])
    np.testing.assert_array_equal(rounds[solved], own_rounds[first, shots][solved])
    np.testing.assert_array_equal(rows[solved], own_rows[first, shots][solved])
    if threads == 1 and policy is not POLICY.AsyncMemberCohort:  # two candidates, read from single shots
        decoder = _decoder(policy, "f32", [H, V, H, V], member_cutoff="arrival", _simd_mode=mode, correction_limit=2)
        for shot in np.flatnonzero(solved)[:24]:
            decoder.batch_decode(_rows()[shot:shot + 1], num_threads=1) if policy is POLICY.PathParallelLatency else (
                decoder.decode(_rows()[shot]))
            expected = [member for member in np.argsort(keys[:, shot], kind="stable")[:2] if own_proofs[member, shot]]
            assert decoder.last_converged_member_mask == sum(1 << int(member) for member in expected)
