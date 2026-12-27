"""The copies of a decoder that the workers of a batch use (``decoders/core/detail/pool_rule.hpp``).

A call uses one copy for each of its threads, and no more than it has shots to give them: failed shots for the repair of an
ensemble, all shots for ``BpDecoder`` and the like. The pool keeps the copies for the next call, never shrinks, and is capped
by the CPUs that the process had at construction, not by ``OMP_NUM_THREADS``.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

import ldpc
from _helpers import (
    ensemble_native as native, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, is_unavailable_isa_refusal, random_bit_rows,
    random_case, sampled_syndromes, skip_below_team_width)
from _subprocess import run_ldpc_python

POLICY, MODE = native.SerialEnsembleExecutionPolicy, native.SerialEnsembleSimdMode
THREADS = min(8, ldpc._core._runtime_cpu_budget()[2])
#: Physical cores of these threads: a batch of ``BpLsdDecoder`` or ``BpOsdDecoder`` runs one worker on each.
CORES = ldpc._core._one_worker_a_core(THREADS)
PCM = random_case(20260816, 10, 24, 0.34)[0]
PRIORS = np.full(24, 0.12)
OBSERVABLES = random_bit_rows(PCM, seed=11)
#: No shot of these is proved in one round.
FAILING = sampled_syndromes(PCM, 8, rate=0.45, seed=13)

repairs = pytest.mark.parametrize("cls, count", (
    (EnsembleBpLsdDecoder, "lsd_invocations"), (EnsembleBpOsdDecoder, "osd_invocations")), ids=("lsd", "osd"))
singles = pytest.mark.parametrize("cls", (
    ldpc.BpDecoder, ldpc.LsdDecoder, ldpc.OsdDecoder, ldpc.BpLsdDecoder, ldpc.BpOsdDecoder), ids=lambda cls: cls.__name__)


def _ensemble(cls, **options):
    settings = dict(channel_probs=PRIORS, ensemble_size=3, seed=2, max_iterations=1, precision="f64",
                    collect_statistics=True, failure_aggregate="first_two", logical_observables=OBSERVABLES)
    try:
        return cls(PCM, **settings | options)
    except RuntimeError as error:
        if is_unavailable_isa_refusal(str(error)) or "requires a build with OpenMP" in str(error):
            pytest.skip(str(error))
        raise


def _need_a_team():
    """Skip without OpenMP or with one CPU."""
    _ensemble(EnsembleBpLsdDecoder, _execution_policy=POLICY.PathParallelLatency)
    if CORES < 2:
        pytest.skip("this process's CPU budget has one worker")


def _calls(workers, least=0):
    """Sizes of calls, with the copies that each uses, the pool's size and the number of its growths after it. A call for
    all workers has a shot for each, and ``least`` shots or more."""
    full = max(workers, least), workers, workers, 2
    return (1, 1, 1, 1), full, (1, 1, workers, 2), (0, 0, workers, 2), full


def _pool(decoder):
    """The copies that the last call used, the pool's size and how often it grew."""
    names = "active_workers", "pool_size", "pool_growth_count"
    if hasattr(decoder, "_batch_worker_pool_size"):
        return tuple(getattr(decoder, f"_batch_worker_{name}") for name in names)
    return tuple(decoder.counters[f"repair_{name}"] for name in names)


def _bytes(decoder):
    return decoder.counters["repair_retained_bytes"]


@repairs  # as many members as threads, since a tile is staffed by one worker a member
@pytest.mark.parametrize("route", ({}, dict(_simd_mode=MODE.Force, precision="f32", ensemble_size=8)),
                         ids=("shot by shot", "tiles"))
def test_the_repairs_of_an_ensemble_grow_one_pool(cls, count, route):
    """The active copies, the growths and the bytes need statistics, and the size of the pool does not."""
    _need_a_team()
    threads = CORES if route else THREADS  # tiles may leave the second thread of a core idle, and take four shots or more
    calls = _calls(threads, 4 if route else 0)
    if route:
        skip_below_team_width(threads, needs="the team of the tiles")
    decoder, quiet = _ensemble(cls, **route), _ensemble(cls, **route, collect_statistics=False)
    assert _pool(decoder) == (0, 0, 0)
    for size, used, pool, grown in calls:
        for owner in (decoder, quiet):
            owner.batch_decode(FAILING[:size], num_threads=threads)
            assert getattr(owner, count) == size
        assert _pool(decoder) == (used, pool, grown)
        assert _pool(quiet) == (0, pool, 0) and _bytes(quiet) == 0
    # Corrections need a row more of each copy, and more threads than cores no more copies.
    decoder.batch_decode_correction(FAILING, num_threads=2 * threads if route else threads)
    (active, pool, grown), held = _pool(decoder), _bytes(decoder)
    assert active == pool == threads
    for entry in (decoder.batch_decode, decoder.batch_decode_correction) * 2:
        for size, used, _pool_size, _grown in calls:
            entry(FAILING[:size], num_threads=threads)
            assert (_pool(decoder), _bytes(decoder)) == ((used, threads, grown), held)
        entry(np.zeros((16, len(PCM)), dtype=np.uint8), num_threads=threads)  # shots without a failure
        assert (_pool(decoder), _bytes(decoder), getattr(decoder, count)) == ((0, threads, grown), held, 0)


@singles
def test_a_batch_of_a_single_decoder_grows_one_pool(cls):
    """A refused call leaves the pool and its counts as they are."""
    _need_a_team()
    decoder, workers = cls(PCM, channel_probs=PRIORS), CORES if cls in (ldpc.BpLsdDecoder, ldpc.BpOsdDecoder) else THREADS
    assert _pool(decoder) == (0, 0, 0)
    for repeat in range(3):
        for size, used, pool, grown in _calls(workers):
            decoder.batch_decode(FAILING[:size], num_threads=THREADS)
            expected = (used, workers, 2) if repeat else (used, pool, grown)
            assert _pool(decoder) == expected
            with pytest.raises(ValueError, match="check_count"):
                decoder.batch_decode([[1]], num_threads=2)
            assert _pool(decoder) == expected


@pytest.mark.parametrize("build", (
    *(lambda cls=cls: _ensemble(cls) for cls in (EnsembleBpLsdDecoder, EnsembleBpOsdDecoder)),
    *(lambda cls=cls: cls(PCM, channel_probs=PRIORS, logical_observables=OBSERVABLES) for cls in (
        ldpc.BpDecoder, ldpc.LsdDecoder, ldpc.OsdDecoder, ldpc.BpLsdDecoder, ldpc.BpOsdDecoder))),
    ids=("ensemble lsd", "ensemble osd", "bp", "lsd", "osd", "bp lsd", "bp osd"))
def test_a_copy_that_was_used_decodes_as_a_new_one(build):
    """Rows, details and work counters, for small calls after large ones and the reverse."""
    shared, history = build(), {"repair_solve_seconds", "repair_pool_growth_count", "repair_pool_size",
                                "repair_retained_bytes",
                                "preparations_performed"}
    for size in (1, 8, 1, 0, 8, 1):
        for name in ("batch_decode", "batch_decode_correction"):
            fresh = build()
            published = [getattr(decoder, name)(FAILING[:size], num_threads=THREADS, details=True)
                         for decoder in (shared, fresh)]
            np.testing.assert_array_equal(published[0][0], published[1][0])
            for field in ("converged", "iterations"):
                np.testing.assert_array_equal(getattr(published[0][1], field), getattr(published[1][1], field))
            if not hasattr(fresh, "_batch_worker_pool_size"):
                left, right = (decoder.counters for decoder in (shared, fresh))
                assert {key: left[key] for key in left if key not in history} == {
                    key: right[key] for key in right if key not in history}


@repairs
def test_a_member_team_repairs_in_the_pool_and_a_single_shot_on_the_decoder_itself(cls, count):
    team = _ensemble(cls, _execution_policy=POLICY.PathParallelLatency)
    team.batch_decode(FAILING[:1], num_threads=THREADS)
    assert _pool(team) == (1, 1, 1) and getattr(team, count) == 1
    single = _ensemble(cls)
    for row in FAILING:
        single.decode(row)
        assert getattr(single, count) == 1 and _pool(single) == (0, 0, 0) and _bytes(single) > 0


@repairs
def test_no_row_of_a_call_outlives_it(cls, count):
    """The bytes that stay do not depend on the number of shots before."""
    zeros, held = np.zeros((4096, len(PCM)), dtype=np.uint8), []
    for shots in (64, 4096):
        decoder = _ensemble(cls)
        decoder.batch_decode(zeros[:shots], num_threads=1)
        decoder.batch_decode(zeros[:1], num_threads=1)
        held.append(_bytes(decoder))
    assert held[0] == held[1]


def _most_lsd_bytes(checks, bits):
    """An upper bound of one LSD-0 solver from the shape alone: every check starts a cluster, and each term is the most that
    one shot can need."""
    row, column = (checks + 63) // 64, (bits + 63) // 64
    solver = 8 * (checks + 2 * row + 2 * column)
    cluster = solver + 4 * (bits + 2 * checks) + 1024 * 24
    return (checks * cluster + 2 * checks * 8 * (row + column) + solver + 4 * bits + bits * 24 + checks * 16
            + bits * 8 + bits + checks)


def _most_osd_bytes(checks, bits):
    """One OSD-0 solver: its working matrix, a packed row and 128 bytes a check, and the order of the bits."""
    column = (bits + 63) // 64
    return 8 * checks * column + 128 * checks + 16 * bits + 8 * column + bits * 8 + bits + checks


@pytest.mark.parametrize("cls, most", ((EnsembleBpLsdDecoder, _most_lsd_bytes), (EnsembleBpOsdDecoder, _most_osd_bytes)),
                         ids=("lsd", "osd"))
def test_the_bytes_that_stay_are_those_of_the_solvers(cls, most):
    """One a copy and the decoder's own, and the rows of the batch. A repair of several rows keeps one correction a solver
    more."""
    held = {}
    for aggregate in ("first_two", "both"):
        decoder = _ensemble(cls, failure_aggregate=aggregate, logical_observables=None)
        decoder.batch_decode(FAILING, num_threads=THREADS)
        active, pool, _growths = _pool(decoder)
        assert active == pool == THREADS
        held[aggregate] = _bytes(decoder)
    assert 0 < held["first_two"] <= (THREADS + 1) * most(*PCM.shape) + len(FAILING) * sum(PCM.shape)
    if cls is EnsembleBpOsdDecoder:  # the memory of an LSD-0 solver depends on the rows
        assert held["both"] - held["first_two"] == (THREADS + 1) * PCM.shape[1]


# ---------------------------------------------------------------------------
# Under a limit of OpenMP, in a process of its own
# ---------------------------------------------------------------------------

_LIMITED = r"""
import json, sys
import numpy as np
import ldpc

name, threads = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(1)
pcm = np.zeros((300, 600), dtype=np.uint8)
for bit in range(600):
    pcm[rng.choice(300, size=3, replace=False), bit] = 1
many = (rng.random((32, 300)) < 0.5).astype(np.uint8)
few = np.vstack([(rng.random((63, 600)) < 0.005).astype(np.uint8) @ pcm.T % 2, many[:1]])
result = {}
for batch, rows in (("few", few), ("many", many)):
    published = []
    for workers in (1, threads):
        if name == "Vibe":
            decoder = ldpc.Vibe(pcm, channel_probs=[0.04] * 600, max_iterations=5, min_sum_normalization=0.875, refinement=32)
            result["policy"] = decoder._execution_policy.name
        else:
            decoder = getattr(ldpc, name)(pcm, channel_probs=[0.04] * 600, ensemble_size=2, max_iterations=20,
                                          collect_statistics=True, failure_aggregate="first_two")
        published.append(decoder.batch_decode(rows, num_threads=workers))
    counters = decoder.counters
    solves = decoder.lsd_invocations if hasattr(decoder, "lsd_invocations") else decoder.osd_invocations
    result[batch] = dict(same=bool(np.array_equal(*published)), active=counters["repair_active_workers"], solves=solves,
                         failed=counters["all_members_failed_shots"],
                         unsatisfied=int((published[1] @ pcm.T % 2 != rows).any(axis=1).sum()))
print(json.dumps(result))
"""


@pytest.mark.parametrize("limit", (dict(OMP_NUM_THREADS="1"), dict(OMP_THREAD_LIMIT="2"), dict(OMP_DYNAMIC="true")), ids=str)
@pytest.mark.parametrize("name", ("_EnsembleBpLsdDecoder", "_EnsembleBpOsdDecoder", "Vibe"))
def test_a_limit_of_openmp_changes_no_row(name, limit):
    """Every failed shot is repaired on a team that the runtime staffs short, with fewer failed shots than threads and with
    more. Under ``OMP_NUM_THREADS=1`` an explicit ``num_threads`` still has its copies, and ``Vibe`` its cohort."""
    _need_a_team()
    environment = {key: value for key, value in os.environ.items() if not key.startswith("OMP_")} | limit
    completed = run_ldpc_python(_LIMITED, args=(name, str(THREADS)), env=environment, timeout=300)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    for batch in ("few", "many"):
        assert result[batch]["same"] and result[batch]["unsatisfied"] == 0, result
    if name == "Vibe":
        assert result["policy"] == "AsyncMemberCohort"
        return
    assert result["few"]["failed"] == 1 and result["many"]["failed"] == 32, result
    assert all(result[batch]["solves"] == result[batch]["failed"] for batch in ("few", "many"))
    if "OMP_NUM_THREADS" in limit:
        assert result["many"]["active"] == THREADS


_HEAP = r"""
import ctypes, json, sys
import numpy as np
import ldpc
from _helpers import batch_info

class Info(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks", "keepcost")]

libc = ctypes.CDLL("libc.so.6")
libc.mallinfo2.restype = Info

def heap():
    info = libc.mallinfo2()
    return info.uordblks + info.hblkhd

rng = np.random.default_rng(7)
pcm = np.zeros((1500, 3000), dtype=np.uint8)
for column in range(3000):
    pcm[rng.choice(1500, 3, replace=False), column] = 1
syndromes = ((rng.random((32, 3000)) < 0.06).astype(np.uint8) @ pcm.T % 2).astype(np.uint8)
decoder = getattr(ldpc, sys.argv[1])(pcm, channel_probs=np.full(3000, 0.06), ensemble_size=1, max_iterations=2)
decoder.batch_decode(syndromes, num_threads=int(sys.argv[2]))
expected = batch_info(decoder, syndromes, num_threads=1)
before = heap()
published = batch_info(decoder, syndromes, num_threads=int(sys.argv[2]))
print(json.dumps(dict(grown=heap() - before, repaired=int(published[4].sum()),
                      same=all(np.array_equal(left, right) for left, right in zip(expected, published)))))
"""


@pytest.mark.parametrize("name", ("_EnsembleBpLsdDecoder", "_EnsembleBpOsdDecoder"))
def test_the_details_of_one_member_need_no_copy_of_their_own(name):
    """A copy holds the matrix twice, far more than the bound."""
    _need_a_team()
    completed = run_ldpc_python(_HEAP, args=(name, str(THREADS)), timeout=300)
    if completed.returncode and ("mallinfo2" in completed.stderr or (
            sys.platform in ("darwin", "win32") and "libc.so.6" in completed.stderr)):
        pytest.skip("the C library exposes no mallinfo2")
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result["same"] and result["repaired"] > THREADS and result["grown"] < 256 * 1024, result
