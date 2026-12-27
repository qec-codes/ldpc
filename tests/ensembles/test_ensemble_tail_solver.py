"""How the repairs of a failed shot use threads.

``_tail_solver`` gives one LSD-0 solve a team (``Parallel``) or none. Under ``Auto`` the member team shares a shot's solves.
Neither changes an output, so the counters and the reason of a refusal are what a caller sees of it.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _helpers import (
    ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, fixed_degree_matrix,
    published_state,
    resolved_team_width, runtime_worker_ceiling, sampled_syndromes)

TAIL, POLICY = native.SerialEnsembleTailSolver, native.SerialEnsembleExecutionPolicy
POLICIES = (POLICY.ShotParallel, POLICY.PathParallelLatency, POLICY.AsyncMemberCohort)
NO_TEAM = ("this build has no cluster-parallel tail solve", "the parallel tail solve resolved to one available worker")
NO_OSD_TEAM = "the order-0 OSD tail has no cluster-parallel solve"

MATRIX = fixed_degree_matrix(48, 96, 4, seed=7)
SYNDROMES = sampled_syndromes(MATRIX, 9, rate=0.12, seed=5)
repairs = pytest.mark.parametrize("cls, kind", ((EnsembleBpLsdDecoder, "lsd"), (EnsembleBpOsdDecoder, "osd")),
                                  ids=("lsd", "osd"))
stores = pytest.mark.parametrize("precision", ("f32", "f64"))


def _build(cls, tail=TAIL.Auto, **options):
    """An ensemble with one solve a failed shot, unless the options ask for more rows."""
    settings = dict(channel_probs=[0.08] * 96, ensemble_size=4, seed=91, max_iterations=4, collect_statistics=True,
                    failure_aggregate="first_two")
    return cls(MATRIX, _tail_solver=tail, **settings | options)


def _solves(decoder):
    return getattr(decoder, "lsd_invocations", None) if hasattr(decoder, "lsd_invocations") else decoder.osd_invocations


def _repair_one(decoder):
    """Decode shots until one needs a repair, and return its index."""
    for index, row in enumerate(SYNDROMES):
        decoder.decode(row)
        if _solves(decoder):
            return index
    raise AssertionError("no shot of this problem needs a repair")


def _budgets(decoder):
    """The teams that this call's solves were offered, were granted and opened, and why one was refused."""
    counters = decoder.counters
    return (*(counters[f"repair_parallel_{name}"] for name in ("budgets_offered", "budgets_granted", "teams_opened")),
            decoder._tail_solver_decline_reason)


def _member_team(members=4):
    """The width of the member team here: the library's count of workers knows a CPU quota, and OpenMP its own limit."""
    return min(resolved_team_width(members), max(1, int(ldpc._core._runtime_cpu_budget()[2])))


@repairs
@stores
@pytest.mark.parametrize("policy", POLICIES, ids=lambda policy: policy.name)
def test_the_solver_of_the_tail_changes_no_output(cls, kind, precision, policy):
    decoders = [_build(cls, tail, precision=precision, _execution_policy=policy)
                for tail in (TAIL.Serial, TAIL.Parallel, TAIL.Auto)]
    failed = 0
    for row in SYNDROMES:
        states = [published_state(decoder, decoder.decode(row)) for decoder in decoders]
        assert states[0] == states[1] == states[2]
        np.testing.assert_array_equal(MATRIX @ np.frombuffer(states[0][0], dtype=np.uint8) % 2, row)
        failed += not decoders[0].bp_converged
    assert failed
    rows = [decoder.batch_decode(SYNDROMES, num_threads=4) for decoder in decoders]
    np.testing.assert_array_equal(rows[0] @ MATRIX.T % 2, SYNDROMES)
    np.testing.assert_array_equal(rows[1], rows[0])
    np.testing.assert_array_equal(rows[2], rows[0])


@repairs
@pytest.mark.parametrize("policy", POLICIES, ids=lambda policy: policy.name)
def test_who_is_offered_a_team_for_a_solve(cls, kind, policy):
    """``Parallel`` offers one on every route, ``Auto`` none. A refusal has a reason, as every one for OSD-0 does."""
    decoder = _build(cls, TAIL.Parallel, _execution_policy=policy)
    _repair_one(decoder)
    offered, granted, opened, reason = _budgets(decoder)
    assert offered == 1 and opened <= granted <= 1
    if kind == "osd":
        assert (granted, reason) == (0, NO_OSD_TEAM)
    else:
        assert (reason == "") if granted else (reason in NO_TEAM)
        if resolved_team_width(2) > 1 and ldpc._core._one_worker_a_core(runtime_worker_ceiling()) > 1:
            assert granted == 1
    automatic = _build(cls, _execution_policy=policy)
    _repair_one(automatic)
    assert _budgets(automatic) == (0, 0, 0, "")


@repairs
@pytest.mark.parametrize("statistics", (True, False))
def test_a_batch_refuses_a_team_by_name_in_each_call(cls, kind, statistics):
    """The repairs of several shots run beside each other already. The next call without a repair has no reason."""
    decoder = _build(cls, TAIL.Parallel, collect_statistics=statistics)
    nested = "the parallel tail solve would nest inside the repair stage's shot-parallel region"
    for _ in range(2):
        decoder.batch_decode(SYNDROMES, num_threads=4)
        assert _solves(decoder) > 1
        reason = NO_OSD_TEAM if kind == "osd" else nested if runtime_worker_ceiling() > 1 else NO_TEAM[1]
        assert _budgets(decoder)[1:] == (0, 0, reason)
        decoder.batch_decode(np.zeros_like(SYNDROMES), num_threads=4)
        assert _solves(decoder) == 0 and _budgets(decoder)[1:] == (0, 0, "")


def test_one_member_gives_its_solve_a_team_where_its_repair_has_one():
    lsd, osd = (_build(cls, TAIL.Parallel, ensemble_size=1) for cls in (EnsembleBpLsdDecoder, EnsembleBpOsdDecoder))
    _repair_one(lsd), _repair_one(osd)
    assert _budgets(lsd)[0] == 1 and _budgets(lsd)[3] in ("", *NO_TEAM)
    assert _budgets(osd)[1:] == (0, 0, "a one-member ensemble runs its plain decoder, which owns no ensemble tail")
    with pytest.raises(TypeError):
        EnsembleBpDecoder(MATRIX, channel_probs=[0.08] * 96, ensemble_size=4, _tail_solver=TAIL.Serial)


@repairs
@stores
@pytest.mark.parametrize("observables", (None, MATRIX[:2]), ids=("corrections", "flips"))
@pytest.mark.parametrize("members, options", (
    *((members, dict(llr_history=history, failure_aggregate="both")) for members in (3, 8)
      for history in ("final", "round_minimum")),
    *((members, dict(llr_history="round_minimum", failure_aggregate=rows, repair_each_member=True))
      for members, rows in ((2, "both"), (3, "both"), (4, "first_two"), (8, "both"), (11, "both")))), ids=str)
def test_the_member_team_shares_the_solves_of_a_shot(cls, kind, precision, observables, members, options):
    """In the order of the rows, so that the state is the serial one. A budget for one solver decodes alike, and the record
    names what narrowed the team."""
    options = dict(options, precision=precision, ensemble_size=members, correction_limit=members,
                   logical_observables=observables,
                   _execution_policy=POLICY.PathParallelLatency, **(dict(refinement=32) if kind == "lsd" else {}))
    serial, team, bounded = (_build(cls, tail, **options, **budget) for tail, budget in (
        (TAIL.Serial, {}), (TAIL.Auto, {}), (TAIL.Auto, dict(repair_pool_budget_bytes=1))))
    shared = False
    for row in SYNDROMES:
        expected = published_state(serial, serial.decode(row))
        solves, refined = _solves(serial), getattr(serial, "lsd_refine_counters", None)
        for decoder in (team, bounded):
            assert published_state(decoder, decoder.decode(row)) == expected
            assert (_solves(decoder), getattr(decoder, "lsd_refine_counters", None)) == (solves, refined)
        assert bounded.counters["repair_pool_size"] == serial.counters["repair_pool_size"] == 0
        assert team.last_batch_team_narrowing is None
        width = min(team.counters["effective_workers"], solves, 8)  # eight solvers at most share a shot
        if width < 2:
            continue
        shared = True
        assert team.counters["repair_active_workers"] == width - 1
        if width == solves:
            assert team.counters["repair_parallel_budgets_offered"] == 0
        record = bounded.last_batch_team_narrowing
        assert (record["requested"], record["admitted"], record["budget_bytes"]) == (width, 1, 1)
        assert record["slot_bytes"] > 1
        rows, details = team.batch_decode(row[None], details=True)  # a batch of one shot runs on the same team
        assert published_state(team, rows[0]) == expected and details.converged.tolist() == [serial.converged]
        assert (_solves(team), team.counters["repair_active_workers"]) == (solves, width - 1)
    assert shared or _member_team(members) < 2
    for threads in (1, 3, 8, 0):
        for left, right in ((team, serial), (bounded, serial)):
            published = [decoder.batch_decode(SYNDROMES[:4], num_threads=threads, details=True) for decoder in (left, right)]
            np.testing.assert_array_equal(published[0][0], published[1][0])
            np.testing.assert_array_equal(published[0][1].converged, published[1][1].converged)
            assert _solves(left) == _solves(right)
    retained = team.counters["repair_pool_size"]
    team.decode(np.zeros(48, dtype=np.uint8))
    assert (team.counters["repair_active_workers"], _solves(team), team.counters["repair_pool_size"]) == (0, 0, retained)


@repairs
@pytest.mark.parametrize("each", (False, True))
def test_a_budget_for_one_copy_gives_the_team_two_solvers(cls, kind, each):
    """The decoder's own and the copy, which it keeps for the next shots."""
    options = dict(ensemble_size=8, correction_limit=8, failure_aggregate="both", llr_history="round_minimum",
                   _execution_policy=POLICY.AsyncMemberCohort, repair_each_member=each)
    starved = _build(cls, repair_pool_budget_bytes=1, **options)
    _repair_one(starved)
    record = starved.last_batch_team_narrowing
    if record is None:
        assert _member_team() == 1
        pytest.skip("this process's CPU budget has one worker")
    assert record["requested"] >= 2 and record["admitted"] == 1
    assert starved.counters["repair_budget_decline_reason"] == record["reason"] == (
        "the repair pool byte budget prices fewer clones than the call asked for")
    starved.batch_decode(np.zeros_like(SYNDROMES[:1]))
    assert starved.last_batch_team_narrowing is None and starved.counters["repair_budget_decline_reason"] == ""
    partial = _build(cls, repair_pool_budget_bytes=record["slot_bytes"], **options)
    serial = _build(cls, TAIL.Serial, **options)
    for row in SYNDROMES:
        assert published_state(partial, partial.decode(row)) == published_state(serial, serial.decode(row))
        solves = _solves(partial)
        assert solves == _solves(serial)
        if solves > 1:
            narrowed = partial.last_batch_team_narrowing
            assert partial.counters["repair_active_workers"] == 1
            assert (narrowed["admitted"] == 2) if min(solves,
                                                      partial.counters["effective_workers"]) > 2 else (narrowed is None)
    assert partial.counters["repair_pool_size"] == 1
