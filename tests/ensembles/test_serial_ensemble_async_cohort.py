"""The asynchronous member cohort: a worker owns a range of members, and the members of a shot run against one cutoff.

Here: when a call takes it, which executor stands in for it, and what the counters say. ``test_ensemble_routes.py`` holds
that it publishes the scalar bytes, ``test_ensemble_arrival_cutoff.py`` its cutoff by arrival, and
``tests/cpp/serial_ensemble_async_cohort.cpp`` what Python cannot build: an outer OpenMP region, the memory ceiling and
exceptions.
"""

from __future__ import annotations

import os
import textwrap

import numpy as np
import pytest

import ldpc
from _helpers import (
    batch_info, ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, force_or_skip,
    layered_pcm, omp_worker_budget, ragged_matrix, runtime_worker_ceiling,
    simd_width, skip_below_team_width, skip_without_forced_simd)
from _subprocess import run_ldpc_python

MODE, POLICY = native.SerialEnsembleSimdMode, native.SerialEnsembleExecutionPolicy
H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
CLASSES = (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder)
PCM = layered_pcm()


def _rows(shots=192):
    rows = (np.random.default_rng(20260817).random((shots, PCM.shape[1])) < 0.16).astype(np.uint8) @ PCM.T % 2
    rows[5:6] = 0
    return np.ascontiguousarray(rows)


def _cohort(cls=EnsembleBpDecoder, mode=MODE.Force, **options):
    options = dict(problem=PCM, channel_probs=0.05, ensemble_size=4, max_iterations=6, seed=31337, collect_statistics=True,
                   _execution_policy=POLICY.AsyncMemberCohort) | options
    return force_or_skip(cls, **options) if mode is MODE.Force else cls(**options, _simd_mode=mode)


def _workers(threads, precision="f32"):
    """The workers of a cross-shot call; the integer stores run one a core."""
    workers = max(1, min(threads, runtime_worker_ceiling(), omp_worker_budget()))
    return max(1, native._one_worker_a_core(workers)) if precision.startswith("i") else workers


@pytest.mark.parametrize("cls, members, axes, precision, threads", [
    (EnsembleBpDecoder, 4, "H", "f32", 2), (EnsembleBpDecoder, 4, "H", "f32", 4), (EnsembleBpDecoder, 4, "V", "f32", 16),
    (EnsembleBpDecoder, 7, "H", "f32", 3), (EnsembleBpDecoder, 64, "HV", "f32", 2), (EnsembleBpDecoder, 4, "H", "f64", 3),
    (EnsembleBpDecoder, 7, "H", "i8", 3), (EnsembleBpLsdDecoder, 4, "H", "f32", 3),
    (EnsembleBpOsdDecoder, 4, "H", "f32", 3)])
def test_two_workers_and_two_members_are_enough(cls, members, axes, precision, threads):
    """Fewer workers than members share them in blocks. The counters show the adopted shots, the chunks and the team
    together."""
    skip_below_team_width(threads, needs="this team")
    decoder = _cohort(cls, ensemble_size=members, precision=precision,
                      axes=([H, V] * members)[:members] if axes == "HV" else [dict(H=H, V=V)[axes]])
    assert decoder._execution_policy is POLICY.AsyncMemberCohort
    rows = _rows()
    decoder.batch_decode(rows, num_threads=threads)
    counters, workers = decoder.counters, _workers(threads, precision)
    assert counters["selected_execution_policy"] is (POLICY.AsyncMemberCohort if workers > 1 else POLICY.ShotParallel)
    assert counters["auto_fallback_reason"] == ""
    assert counters["effective_workers"] == counters["effective_workers_min"] == workers
    assert counters["adopted_shots"] == np.count_nonzero(rows.any(axis=1)) and counters["executed_chunks"] > 0
    assert counters["selected_vector_width"] > 1


@pytest.mark.parametrize("case", ("both axes", "no tiles", "three shots", "zero shots", "empty"))
def test_a_call_that_runs_no_cohort_names_the_executor_that_ran(case):
    """Each with several workers: members on both axes and a worker for each, no cross-shot route, too few shots for a tile,
    and nothing to decode."""
    workers = 2 if case == "both axes" else 3
    if _workers(workers) < workers or native._one_worker_a_core(workers) < 2:
        pytest.skip(f"this process has fewer than {workers} workers, or one physical core")
    decoder = _cohort(ensemble_size=2, mode=MODE.Off if case == "no tiles" else MODE.Force,
                      axes=[H, V] if case == "both axes" else [H])
    rows = np.zeros((0 if case == "empty" else 64, len(PCM)), dtype=np.uint8)
    if case == "three shots":
        rows[[1, 17, 40], [0, 1, 2]] = 1
    elif case in ("both axes", "no tiles"):
        rows = _rows(64)
    decoder.batch_decode(rows, num_threads=workers)
    counters, nonzero = decoder.counters, np.count_nonzero(rows.any(axis=1))
    assert counters["selected_execution_policy"] is POLICY.ShotParallel
    if case == "both axes":
        assert counters["auto_fallback_reason"] == native.SERIAL_ENSEMBLE_ASYNC_COHORT_MIXED_SET_REASON
        assert counters["adopted_shots"] == nonzero
    else:
        assert (counters["adopted_shots"], counters["executed_chunks"], counters["scalar_fallback_shots"]) == (0, 0, nonzero)
        assert counters["zero_syndrome_fastpath_shots"] == len(rows) - nonzero
        if case == "no tiles":
            assert counters["auto_fallback_reason"] == native.SERIAL_ENSEMBLE_ASYNC_COHORT_ROUTE_REASON


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("mode", (MODE.Force, MODE.Auto, MODE.Off), ids=("Force", "Auto", "Off"))
def test_one_worker_runs_shot_parallel_to_the_last_counter(cls, mode):
    """Rows and every counter are those of the same call without the option, as are the reasons of an empty batch. An AVX-512
    host has two widths of tiles to choose from, and the option may choose the other one."""
    cap = dict(backend="avx2") if ldpc.simd_backend() == "avx512" else {}
    cohort = _cohort(cls, mode, _execution_policy=POLICY.AsyncMemberCohort, **cap)
    plain = _cohort(cls, mode, _execution_policy=POLICY.ShotParallel, **cap)
    for rows in (_rows(), _rows()[:0]):
        for left, right in zip(batch_info(cohort, rows, 1), batch_info(plain, rows, 1), strict=True):
            np.testing.assert_array_equal(left, right)
        assert {**cohort.counters, "repair_solve_seconds": 0} == {**plain.counters, "repair_solve_seconds": 0}


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("mode", (MODE.Force, MODE.Auto, MODE.Off), ids=("Force", "Auto", "Off"))
def test_one_shot_goes_to_the_member_team(cls, mode):
    """By ``decode`` and by a batch of one, on any number of threads, a zero shot too."""
    decoder = _cohort(cls, mode)
    rows = _rows()
    for call in (decoder.decode, *(lambda row, threads=threads: decoder.batch_decode(row[None, :], num_threads=threads)
                                   for threads in (1, 2, 16))):
        for row in (rows[0], rows[5]):
            decoder.batch_decode(rows[:2], num_threads=1)
            assert decoder.counters["selected_execution_policy"] is POLICY.ShotParallel
            call(row)
            assert decoder.counters["selected_execution_policy"] is POLICY.PathParallelLatency


def test_vibe_on_a_matrix_sends_one_shot_to_the_member_team():
    """With the corrections of the ensemble that its keywords spell."""
    vibe = ldpc.Vibe(PCM, channel_probs=0.05, ensemble_size=4, max_iterations=5, refinement=32)
    if not ldpc._core._HAS_OPENMP:
        pytest.skip("requires a build with OpenMP")
    assert vibe._execution_policy is POLICY.AsyncMemberCohort
    spelled = EnsembleBpLsdDecoder(
        PCM, channel_probs=0.05, members=vibe.members, correction_limit=vibe.correction_limit, refinement=vibe.refinement,
        max_iterations=vibe.max_iterations, min_sum_normalization=vibe.min_sum_normalization, _simd_mode=MODE.Off)
    for row in _rows()[:12, None]:
        np.testing.assert_array_equal(vibe.batch_decode(row, num_threads=16), spelled.batch_decode(row, num_threads=1))
        assert vibe.counters["selected_execution_policy"] is POLICY.PathParallelLatency


@pytest.mark.slow
def test_an_openmp_limit_shares_the_members_in_blocks():
    """Eight members, and sixteen workers asked for under a limit of four, in a process of its own."""
    skip_below_team_width(3, needs="a capped team")
    _cohort()
    script = textwrap.dedent("""
        import numpy as np
        from _helpers import batch_info
        from test_serial_ensemble_async_cohort import _cohort, _rows, MODE, POLICY
        decoder, scalar = _cohort(ensemble_size=8), _cohort(ensemble_size=8, mode=MODE.Off, backend="scalar")
        for left, right in zip(batch_info(decoder, _rows(), 16), batch_info(scalar, _rows(), 1), strict=True):
            np.testing.assert_array_equal(left, right)
        print(decoder.counters["selected_execution_policy"] is POLICY.AsyncMemberCohort, decoder.counters["effective_workers"])
    """)
    limit = min(4, runtime_worker_ceiling() - 1)
    done = run_ldpc_python(script, env=dict(os.environ, OMP_NUM_THREADS=str(limit), OMP_THREAD_LIMIT=str(limit),
                                            OMP_DYNAMIC="FALSE"), timeout=60)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.split()[-2:] == ["True", str(limit)]


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


def test_the_ceiling_prices_the_shared_state_and_not_the_streams():
    """The cutoff table and the shot list grow with the shots and the correction limit, and the matrix is not in them. A
    stream beyond the workers, which the decoder never makes, would count whole."""
    ceiling = native.serial_ensemble_async_cohort_byte_ceiling()
    assert 0 < ceiling <= native.SERIAL_ENSEMBLE_MAX_ASYNC_COHORT_BYTES
    shape = dict(ensemble_size=2, bit_count=1024, check_count=512, edge_count=4096, stream_count=16, thread_count=16,
                 shot_count=512, correction_limit=1)

    def extra(**changed):
        return native.serial_ensemble_async_cohort_extra_bytes(**shape | changed)

    assert 0 < extra() <= ceiling
    assert extra(bit_count=102400, edge_count=409600) == extra()
    assert extra(shot_count=2_000_000) > ceiling
    assert extra(shot_count=1_000_000, ensemble_size=8, correction_limit=8) > extra(shot_count=1_000_000)
    assert extra(stream_count=17) - extra() >= native.serial_ensemble_worker_state_bytes(
        ensemble_size=1, bit_count=1024, check_count=512, edge_count=4096, correction_limit=1, vector_width=8,
        span_capacity=1)


def test_a_cohort_whose_streams_exceed_the_ceiling_is_adopted():
    """``Force`` would hold as many streams for as many workers, so they do not count."""
    skip_without_forced_simd()
    skip_below_team_width(16, needs="a sixteen-stream cohort")
    ceiling, checks, width = native.serial_ensemble_async_cohort_byte_ceiling(), 64, simd_width()
    degree = ceiling // (16 * 4 * min(width, 8)) // checks + 64
    pcm = ragged_matrix([degree] * checks, degree + 8, np.random.default_rng(4242))
    assert 16 * native.serial_ensemble_worker_state_bytes(
        ensemble_size=1, bit_count=degree + 8, check_count=checks, edge_count=int(pcm.sum()), correction_limit=1,
        vector_width=width, span_capacity=1) > ceiling
    decoder = _cohort(problem=pcm, max_iterations=2)
    decoder.batch_decode(np.eye(1, checks, dtype=np.uint8).repeat(32, axis=0), num_threads=16)
    assert decoder.counters["selected_execution_policy"] is POLICY.AsyncMemberCohort
    assert decoder.counters["auto_fallback_reason"] == ""


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------

_ONE_THREAD_SCRIPT = textwrap.dedent("""
    import os, sys
    import numpy as np
    import ldpc
    from _helpers import ensemble_native

    POLICY = ensemble_native.SerialEnsembleExecutionPolicy
    def threads():
        return len(os.listdir("/proc/self/task"))
    if sys.argv[1] == "sinter":
        import stim
        from ldpc.sinter_decoder import SinterDecoder
        circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3, after_clifford_depolarization=0.004)
        adapter = SinterDecoder(ldpc.Vibe, method="full", repair="lsd", max_iterations=10, ensemble_size=4)
        compiled = adapter.compile_decoder_for_dem(dem=circuit.detector_error_model(decompose_errors=False))
        packed = circuit.compile_detector_sampler(seed=3).sample(64, bit_packed=True)
        before = threads()
        compiled.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
        assert threads() == before, (before, threads())
    else:
        rng = np.random.default_rng(71)
        pcm = np.zeros((60, 140), dtype=np.uint8)
        for column in range(140):
            pcm[rng.choice(60, size=3, replace=False), column] = 1
        syndromes = ((rng.random((64, 140)) < 0.05).astype(np.uint8) @ pcm.T % 2).astype(np.uint8)
        decoder = getattr(ldpc, sys.argv[1])(problem=pcm, channel_probs=0.05, max_iterations=3, ensemble_size=4)
        assert decoder._execution_policy == POLICY.AsyncMemberCohort, decoder._execution_policy
        before = threads()
        decoder.batch_decode(syndromes, num_threads=1)
        assert threads() == before, (before, threads())
""")


@pytest.mark.parametrize("surface", ["_EnsembleBpLsdDecoder", "_EnsembleBpOsdDecoder", "_EnsembleBpDecoder", "sinter"])
def test_a_batch_on_one_thread_starts_no_other(surface):
    """Counted in ``/proc/self/task`` of a new process, for the default policy and the Sinter adapter."""
    if not os.path.isdir("/proc/self/task"):
        pytest.skip("needs /proc/self/task")
    if surface == "sinter":
        pytest.importorskip("stim")
        pytest.importorskip("sinter")
    environment = {name: value for name, value in os.environ.items()
                   if name not in ("OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES", "OMP_THREAD_LIMIT")}
    done = run_ldpc_python(_ONE_THREAD_SCRIPT, args=[surface], env=environment, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
