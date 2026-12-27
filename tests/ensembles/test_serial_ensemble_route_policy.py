"""Which route a call of the serial ensemble takes, at which width and team, and what the counters say of it.

``test_ensemble_routes.py`` holds that no route changes a published byte, ``test_serial_ensemble_async_cohort.py`` the
asynchronous cohort and ``test_ensemble_arrival_cutoff.py`` the cutoff by arrival. The rules' own arithmetic is held in
``tests/cpp/serial_ensemble_auto_policy_probe.cpp``.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import ldpc
from _circuits import circuit as packaged_circuit, node_lane_sample, sampled_problem
from _helpers import (
    affinity_cores, auto_policy_fixture, AVX512_NODE_LANE_ABSENT, batch_info, batch_one_route, cross_shot_widths, dense_pcm,
    ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, f32_node_lane_backend, force_is_available,
    force_or_skip, hamming74_pcm, is_neon_build, narrow_cross_shot_width, node_lane_backends,
    omp_thread_limit, ragged_matrix, resolved_team_width, runtime_worker_ceiling, simd_backend_at_width, tiles)
from _subprocess import run_ldpc_python

MODE, POLICY = native.SerialEnsembleSimdMode, native.SerialEnsembleExecutionPolicy
BACKEND, NODE_LANE = native.SerialEnsembleBackend, native.SerialEnsembleNodeLaneMode
H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits


@functools.cache
def _openmp_build() -> bool:
    """Whether the build has teams; the refusal of one without them names OpenMP."""
    try:
        EnsembleBpDecoder(hamming74_pcm(), channel_probs=0.1, ensemble_size=2, _execution_policy=POLICY.PathParallelLatency)
    except RuntimeError as error:
        assert "requires a build with OpenMP support" in str(error)
        return False
    return True


# ---------------------------------------------------------------------------
# ``Auto`` for a batch: adoption, width, chunks and workers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls, max_iterations, threads", [
    (EnsembleBpDecoder, 4, 1), (EnsembleBpDecoder, 4, 4), (EnsembleBpLsdDecoder, 4, 4),
    (EnsembleBpDecoder, 21, 4), (EnsembleBpDecoder, 30, 4), (EnsembleBpDecoder, 31, 2), (EnsembleBpDecoder, 40, 2)])
def test_auto_adopts_a_batch_that_fills_its_tiles(cls, max_iterations, threads):
    """At every iteration budget, because the lanes are refilled. The next call's counters are its own."""
    _pcm, syndromes, kwargs = auto_policy_fixture()
    if not force_is_available(**kwargs):
        pytest.skip("no horizontal SIMD backend on this build or CPU")
    if resolved_team_width(threads) != threads or not _openmp_build():
        pytest.skip(f"Auto prices fewer than {threads} workers here")
    decoder = cls(**{**kwargs, "max_iterations": max_iterations}, _simd_mode=MODE.Auto,
                  _execution_policy=POLICY.ShotParallel)
    decoder.batch_decode(syndromes, num_threads=threads)
    counters = decoder.counters
    if "cache" in counters["auto_fallback_reason"]:
        pytest.skip(counters["auto_fallback_reason"])
    assert counters["auto_fallback_reason"] == ""
    assert counters["selected_vector_width"] in cross_shot_widths()
    assert counters["selected_backend"] is simd_backend_at_width(counters["selected_vector_width"])
    assert (counters["adopted_shots"], counters["scalar_fallback_shots"]) == (len(syndromes), 0)
    assert counters["dense_tiles"] > 0 and counters["tile_iterations"] > 0
    decoder.batch_decode(syndromes[:0], num_threads=threads)
    counters = decoder.counters
    assert (counters["adopted_shots"], counters["dense_tiles"], counters["scalar_fallback_shots"]) == (0, 0, 0)
    assert counters["auto_fallback_reason"] == "the batch is empty"


def _member_kernel(pcm, precision="f32"):
    """Backend and width of the kernel that a serial decoder of its own runs on this matrix."""
    probe = ldpc.BpDecoder(pcm, channel_probs=0.1, max_iterations=1, precision=precision,
                           schedule=ldpc.BpSchedule.SerialHorizontalCheckwise)
    if not probe._serial_horizontal_edge_simd_active:
        return BACKEND.Scalar, 1
    return BACKEND.Neon if is_neon_build() else BACKEND.Avx2, int(probe._serial_horizontal_edge_simd_width)


@pytest.mark.parametrize("shots, threads", [(1, 1), (8, 4)])
def test_auto_declines_a_batch_without_a_full_tile_a_worker(shots, threads):
    """One shot, and six nonzero shots among eight for four workers. The members' own kernel is the backend named."""
    pcm, syndromes, kwargs = auto_policy_fixture()
    kwargs.update(ensemble_size=2, correction_limit=1)
    rows = syndromes[:shots].copy()
    rows[1:3] = 0
    nonzero = np.count_nonzero(rows.any(axis=1))
    decoder = EnsembleBpDecoder(**kwargs, _simd_mode=MODE.Auto, _execution_policy=POLICY.ShotParallel)
    decoder.batch_decode(rows, num_threads=threads)
    counters = decoder.counters
    assert (counters["selected_backend"], counters["selected_vector_width"]) == _member_kernel(pcm)
    assert (counters["adopted_shots"], counters["dense_tiles"]) == (0, 0)
    assert (counters["scalar_fallback_shots"], counters["zero_syndrome_fastpath_shots"]) == (nonzero, shots - nonzero)
    if force_is_available(**kwargs) and (not is_neon_build() or resolved_team_width(threads) == threads):
        assert "complete SIMD tile" in counters["auto_fallback_reason"]
    else:  # on NEON a team of one or two has a complete tile a worker, and the work is too small
        assert counters["auto_fallback_reason"]


@pytest.mark.parametrize("cls, options", [
    (EnsembleBpDecoder, dict(precision="f64")), (EnsembleBpDecoder, dict(axes=[H, V])),
    (EnsembleBpLsdDecoder, dict(precision="f64"))], ids=["f64", "both axes", "f64 with a repair"])
def test_auto_declines_small_work_and_says_so(cls, options):
    pcm = hamming74_pcm()
    decoder = cls(pcm, channel_probs=0.1, ensemble_size=2, max_iterations=2, _simd_mode=MODE.Auto, collect_statistics=True,
                  **options)
    decoder.batch_decode(np.ones((16, 3), dtype=np.uint8), num_threads=2)
    counters = decoder.counters
    assert (counters["adopted_shots"], counters["scalar_fallback_shots"]) == (0, 16)
    kernel = _member_kernel(pcm, options.get("precision", "f32"))
    assert (counters["selected_backend"], counters["selected_vector_width"]) == kernel
    assert any(words in counters["auto_fallback_reason"] for words in (
        "work is too small", "usable SIMD object", "SIMD object is usable", "SIMD object was compiled",
        "no complete SIMD tile", "one shot fills the 128-bit registers"))


@pytest.mark.parametrize("options, words", [
    (dict(ensemble_size=1), "one-member"),
    (dict(convergence_check=native.SerialEnsembleConvergenceCheck.EveryLayer), "checkpoint policy"),
    (dict(repair_each_member=True), "repair_each_member runs the scalar member loop")],
    ids=("one member", "a check at every layer", "a repair of each member"))
def test_auto_names_the_decoders_that_have_no_tiles(options, words):
    if ldpc.simd_backend() == "scalar":
        pytest.skip("a scalar cap is named before the option")
    cls = EnsembleBpLsdDecoder if "repair_each_member" in options else EnsembleBpDecoder
    _pcm, syndromes, settings = auto_policy_fixture()
    decoder = cls(**settings | dict(_simd_mode=MODE.Auto, correction_limit=1) | options)
    decoder.batch_decode(syndromes, num_threads=2)
    counters = decoder.counters
    assert (counters["adopted_shots"], counters["dense_tiles"]) == (0, 0)
    assert words in counters["auto_fallback_reason"]


@pytest.mark.parametrize("mode", (MODE.Auto, MODE.Force), ids=("Auto", "Force"))
def test_a_batch_runs_the_chunks_that_were_priced(mode):
    """The tiles are those of the chunk capacity at the shipped span, where the 64 MiB budget cuts the chunk. The smaller
    spans are held by case 5b of the C++ policy program."""
    size, members, threads = 1024, 64, 2
    pcm = np.zeros((size, size), dtype=np.uint8)
    for delta in (0, 1, 7):
        pcm[np.arange(size), (np.arange(size) + delta) % size] = 1
    span, budget = native.SERIAL_ENSEMBLE_SPAN_TARGET_TILES, native.SerialEnsembleChunkByteBudget.Default
    if not _openmp_build():
        pytest.skip("this build resolves every request to one worker")
    capacity = native.serial_ensemble_chunk_capacity(
        min(threads, runtime_worker_ceiling()), members, size, size, 1, span, chunk_byte_budget=budget)
    unbounded = native.serial_ensemble_chunk_capacity(min(threads, runtime_worker_ceiling()), 2, 64, 64, 1, span,
                                                      chunk_byte_budget=budget)
    assert capacity < unbounded, "the budget does not cut this chunk"
    shots = capacity * 2 + 9
    syndromes = np.zeros((shots, size), dtype=np.uint8)
    syndromes[np.arange(shots), np.arange(shots) % size] = 1
    syndromes[::9] = 0  # so that other chunks would need another number of tiles
    options = dict(problem=pcm, channel_probs=0.02, ensemble_size=members, max_iterations=1, seed=3, collect_statistics=True,
                   _chunk_byte_budget=budget, _execution_policy=POLICY.ShotParallel)
    if not force_is_available(**options):
        pytest.skip("no horizontal SIMD backend on this build or CPU")
    decoder = EnsembleBpDecoder(**options, _simd_mode=mode)
    decoder.batch_decode(syndromes, num_threads=threads)
    counters = decoder.counters
    if "cache" in counters["auto_fallback_reason"]:
        pytest.skip(counters["auto_fallback_reason"])
    assert counters["auto_fallback_reason"] == "" and counters["scalar_fallback_shots"] == 0
    nonzero = syndromes.any(axis=1)
    assert counters["dense_tiles"] == sum(
        tiles(int(nonzero[begin:begin + capacity].sum()), counters["selected_vector_width"])
        for begin in range(0, shots, capacity))


_WORKERS_CHILD = r"""
import hashlib, json, os, sys
import numpy as np
os.sched_setaffinity(0, json.loads(sys.argv[2]))
import ldpc
sys.path.insert(0, sys.argv[1])
from _helpers import auto_policy_fixture, batch_info, ensemble_native
_pcm, syndromes, kwargs = auto_policy_fixture()
options, calls = json.loads(sys.argv[3]), json.loads(sys.argv[4])
kwargs.update({name: getattr(ensemble_native.SerialEnsembleSimdMode if name == "_simd_mode" else
                             ensemble_native.SerialEnsembleExecutionPolicy, value) if isinstance(value, str) else value
               for name, value in options.items()})
runs = []
for shots, threads in calls:
    rows = np.ascontiguousarray(np.resize(syndromes, (shots, syndromes.shape[1])))
    try:
        decoder = ldpc._EnsembleBpDecoder(**kwargs)
    except RuntimeError as error:
        sys.exit(json.dumps({"skip": str(error)}))
    out, counters = batch_info(decoder, rows, num_threads=threads), decoder.counters
    runs.append(dict(
        workers=int(counters["effective_workers"]),
        rows=hashlib.sha256(b"".join(np.asarray(part).tobytes() for part in out)).hexdigest(),
        affinity=sorted(os.sched_getaffinity(0)), decision=[counters[name] for name in (
            "auto_fallback_reason", "adopted_shots", "dense_tiles", "selected_vector_width")]))
print(json.dumps(runs))
"""


def _workers_child(cpus, options, calls, **env):
    """The calls, each a pair of shots and threads, on ``cpus`` in a process of its own."""
    openmp = "OMP_NUM_THREADS", "OMP_PROC_BIND", "OMP_PLACES"
    clean = {name: value for name, value in os.environ.items() if name not in openmp}
    done = subprocess.run([sys.executable, "-c", _WORKERS_CHILD, os.path.dirname(os.path.dirname(__file__)),
                           *map(json.dumps, (cpus, options, calls))],
                          env={**clean, **env}, text=True, capture_output=True, check=False, timeout=120)
    if done.returncode and done.stderr.startswith('{"skip"'):
        pytest.skip(json.loads(done.stderr)["skip"])
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


@pytest.mark.parametrize("env, shots, members, reference", [({}, 56, 5, 3), ({"OMP_NUM_THREADS": "1"}, 16, 16, 1)],
                         ids=("cpu_budget", "omp_budget"))
def test_auto_prices_the_workers_the_call_runs(env, shots, members, reference):
    """A request for eight workers is priced for those the process has: three CPUs, or one OpenMP thread.

    56 shots are seven tiles, which eight workers would decline; 16 shots are two, which three would decline.
    """
    if not hasattr(os, "sched_setaffinity") or not _openmp_build() or len(os.sched_getaffinity(0)) < 3:
        pytest.skip("needs Linux affinity, three CPUs and an OpenMP build")
    priced, asked = _workers_child(sorted(os.sched_getaffinity(0))[:3],
                                   dict(ensemble_size=members, _simd_mode="Auto", _execution_policy="ShotParallel"),
                                   [(shots, reference), (shots, 8)], **env)
    if priced["decision"][1] == 0:
        pytest.skip(priced["decision"][0])
    assert (asked["decision"], asked["rows"]) == (priced["decision"], priced["rows"])


@pytest.mark.parametrize("binding", ({}, {"OMP_PROC_BIND": "close", "OMP_PLACES": "threads"}),
                         ids=("unbound", "close_threads"))
def test_a_cross_shot_team_keeps_its_smt_siblings_when_l3_and_work_allow(binding):
    """Two cores with their SMT siblings: 256 shots run on four workers, 32 on two, and the caller keeps its affinity.

    ``tests/cpp/serial_ensemble_async_cohort.cpp`` holds the rule's arithmetic.
    """
    if not hasattr(os, "sched_setaffinity") or not _openmp_build():
        pytest.skip("needs Linux affinity and an OpenMP build")
    pairs = [cpus[:2] for cpus in affinity_cores(os.sched_getaffinity(0)) if len(cpus) >= 2][:2]
    if len(pairs) != 2:
        pytest.skip("this process holds no two cores with both SMT siblings")
    cpus = sorted(cpu for pair in pairs for cpu in pair)
    small_one, small_four, large_one, large_four = runs = _workers_child(
        cpus, dict(ensemble_size=2, _simd_mode="Force", _execution_policy="AsyncMemberCohort"),
        [(32, 1), (32, 4), (256, 1), (256, 4)], **binding)
    assert [run["workers"] for run in runs] == [1, 2, 1, 4]
    assert small_four["rows"] == small_one["rows"] and large_four["rows"] == large_one["rows"]
    assert all(run["affinity"] == cpus for run in runs)


# ---------------------------------------------------------------------------
# The width of a tile
# ---------------------------------------------------------------------------


def _forced(size, shots, threads, precision, mode=MODE.Force):
    """A call on a matrix with ``size`` rows of six bits: its counters."""
    pcm = ragged_matrix([6] * size, 2 * size, np.random.default_rng(size))
    options = dict(channel_probs=0.05, ensemble_size=2, max_iterations=3, seed=1, precision=precision,
                   collect_statistics=True)
    decoder = (force_or_skip(EnsembleBpDecoder, problem=pcm, **options) if mode is MODE.Force else
               EnsembleBpDecoder(pcm, **options, _simd_mode=mode))
    rng = np.random.default_rng(shots)
    pairs = pcm[:, rng.integers(0, 2 * size, shots)] ^ pcm[:, rng.integers(0, 2 * size, shots)]
    decoder.batch_decode(pairs.T.copy(order="C"), num_threads=threads)
    return decoder.counters


@pytest.mark.parametrize("precision", ("f32", "f64"))
def test_a_wider_tile_needs_the_shots_and_the_cache_for_it(precision):
    """One narrow tile runs the narrow object. More shots never narrow the tile; more workers or a larger matrix never widen
    it."""
    narrow = narrow_cross_shot_width(precision)
    starved, full, shared, one, large = calls = [_forced(*shape, precision) for shape in (
        (48, narrow, 1), (48, 4096, 1), (48, 512, 16), (48, 512, 1), (4096, 512, 1))]
    width = {id(call): call["selected_vector_width"] for call in calls}
    assert width[id(starved)] == narrow <= width[id(full)]
    assert width[id(shared)] <= width[id(one)] >= width[id(large)]
    for call in calls:
        assert call["selected_vector_width"] in cross_shot_widths(precision)
        assert call["selected_backend"] is (BACKEND.Neon if is_neon_build() else BACKEND.Avx2
                                            if call["selected_vector_width"] == narrow
                                            else BACKEND.Avx512)
    auto = _forced(48, 4096, 1, precision, MODE.Auto)
    assert auto["adopted_shots"] == 0 or auto["selected_vector_width"] == width[id(full)]


def test_a_process_capped_at_avx2_runs_the_narrow_tile():
    if ldpc.simd_backend() != "avx512":
        pytest.skip("no 512-bit cross-shot object on this build or CPU")
    done = run_ldpc_python(
        "from test_serial_ensemble_route_policy import _forced\n"
        "counters = _forced(48, 4096, 1, 'f32')\n"
        "print(counters['selected_backend'], counters['selected_vector_width'])",
        env=dict(os.environ, LDPC_SIMD_BACKEND="avx2"))
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == [str(BACKEND.Avx2), "8"]


# ---------------------------------------------------------------------------
# One shot: node lanes, the vertical wave and the member team
# ---------------------------------------------------------------------------

DISABLED = "the batch-one node-lane backend is disabled by configuration"
ONE_SHOT = "the node-lane backend requires exactly one shot"
NOT_ON_NEON = ("the 128-bit NEON node lane measured no faster than the edge-as-lane round it would replace (0.87-1.06x) and is "
               "not adopted unforced; backend='neon' runs it")
NO_OBJECT = ("the required SIMD ISA is unavailable to the node-lane backend in this process (the CPU lacks it or "
             "LDPC_SIMD_BACKEND caps it)",
             "no batch-one node-lane SIMD object was compiled for this architecture", NOT_ON_NEON)
TEAMS = pytest.mark.parametrize("policy", (POLICY.ShotParallel, POLICY.PathParallelLatency),
                                ids=("one worker", "member team"))


def _surface(distance=7, **options):
    """Four layered members of a surface code unless the options say otherwise: decoder, matrix and nonzero syndromes."""
    pcm, probs, rows, members = node_lane_sample(distance)
    if options.get("_execution_policy") is POLICY.PathParallelLatency and not _openmp_build():
        pytest.skip("the member team needs an OpenMP build")
    if "ensemble_size" not in options:
        options["members"] = members
    decoder = EnsembleBpDecoder(**dict(problem=pcm, channel_probs=probs, max_iterations=8, collect_statistics=True) |
                                options)
    return decoder, pcm, np.ascontiguousarray(rows[rows.any(axis=1)][:24])


@TEAMS
@pytest.mark.parametrize("statistics", (True, False), ids=("counted", "uncounted"))
@pytest.mark.parametrize("observables", (False, True), ids=("corrections", "flips"))
def test_one_shot_of_layered_members_runs_the_node_lane(policy, statistics, observables):
    """On an AVX-512 process; on AVX2 the members' edge kernel, on NEON a skip with the reason. Backend, width and policy are
    published without statistics too, the work counters only with them."""
    logicals = np.eye(2, node_lane_sample()[0].shape[1], dtype=np.uint8) if observables else None
    decoder, _pcm, rows = _surface(_execution_policy=policy, collect_statistics=statistics, logical_observables=logicals)
    for call in (decoder.decode, lambda row: decoder.batch_decode(row[None, :], num_threads=1)):
        call(rows[0])
        counters = decoder.counters
        route = batch_one_route(counters)
        assert (counters["selected_backend"], counters["selected_vector_width"]) == {
            "node_lane": (f32_node_lane_backend(), 16), "avx2_edge": (BACKEND.Avx2, 8)}[route]
        assert counters["selected_execution_policy"] is policy
        assert counters["node_lane_decline_reason"] in ("", *(() if route == "node_lane" else (AVX512_NODE_LANE_ABSENT,)))
        assert (counters["effective_workers"] > 0) == (statistics and policy is POLICY.PathParallelLatency)
        if route == "node_lane":
            assert (counters["adopted_shots"], counters["scalar_fallback_shots"]) == (int(statistics), 0)
            assert (counters["dense_tiles"] > 0) == (counters["active_lane_iterations"] > 0) == statistics


@TEAMS
@pytest.mark.parametrize("case", ("disabled", "random members", "short waves", "several shots", "several shots, disabled"))
def test_the_node_lane_declines_with_its_reason(case, policy):
    """The call then runs the kernel that a serial decoder of its own runs on the matrix."""
    options = dict(_execution_policy=policy, _simd_mode=MODE.Off)
    if "disabled" in case:
        options.update(_node_lane_mode=NODE_LANE.Off)
    if case == "random members":
        options.update(ensemble_size=4, seed=24301)
    decoder, pcm, rows = _surface(5 if case == "short waves" else 7, **options)
    if "several" in case:
        decoder.batch_decode(rows, num_threads=1)
    else:
        decoder.decode(rows[0])
    counters = decoder.counters
    assert (counters["selected_backend"], counters["selected_vector_width"]) == _member_kernel(pcm)
    assert counters["adopted_shots"] == 0
    reason = counters["node_lane_decline_reason"]
    if "disabled" in case:
        assert reason == DISABLED  # the configuration outranks the shape of the call
    elif case == "several shots":
        assert reason == ONE_SHOT
    else:
        assert reason in (*NO_OBJECT, "the mean commuting wave is below twice the vector width")


@TEAMS
def test_the_float64_node_lane_runs_eight_lanes_or_names_the_missing_object(policy):
    decoder, pcm, rows = _surface(_execution_policy=policy, precision="f64")
    decoder.decode(rows[0])
    counters = decoder.counters
    reason, ran = counters["node_lane_decline_reason"], (counters["selected_backend"], counters["selected_vector_width"])
    assert reason in ("", *NO_OBJECT)
    assert ran == (_member_kernel(pcm, "f64") if reason else (BACKEND.Avx512NodeLane, 8))


def test_the_node_lane_declines_rows_past_the_x86_row_degree_ceiling():
    """Superdense d9 has 196 bits a row on average."""
    if is_neon_build() or f32_node_lane_backend() is None:
        pytest.skip("no x86 f32 node-lane object in this process")
    from ldpc.dem import compile_dem

    circuit = packaged_circuit("superdense_uniform_d9_p1e-3")
    matrices = compile_dem(circuit.detector_error_model(decompose_errors=False))
    pcm = dense_pcm(matrices.check_matrix)
    members, _layers = native.generate_layered_members(pcm, ensemble_size=2, seed=24301)
    decoder = EnsembleBpDecoder(pcm, channel_probs=matrices.channel_probs, members=members, max_iterations=8,
                                collect_statistics=True)
    rows = circuit.compile_detector_sampler(seed=7).sample(64)
    decoder.decode(rows[rows.any(axis=1)][0].astype(np.uint8))
    assert decoder.counters["selected_backend"] not in node_lane_backends()
    assert decoder.counters["node_lane_decline_reason"] == "the mean check-row degree exceeds the f32 node lane's measured ceiling"


@pytest.mark.parametrize("order", (("one", "many", "decode"), ("many", "one", "decode")), ids=("one first", "many first"))
def test_the_route_and_rows_of_a_call_do_not_depend_on_the_call_before_it(order):
    decoder, _pcm, rows = _surface(_simd_mode=MODE.Off)
    reference, _pcm, _rows = _surface(_simd_mode=MODE.Off, _node_lane_mode=NODE_LANE.Off)
    for call in order:
        if call == "decode":
            np.testing.assert_array_equal(decoder.decode(rows[0]), reference.decode(rows[0]))
        else:
            shots = rows if call == "many" else rows[:1]
            for left, right in zip(batch_info(decoder, shots, num_threads=1), batch_info(reference, shots, num_threads=1),
                                   strict=True):
                np.testing.assert_array_equal(left, right)
        counters = decoder.counters
        if call == "many":
            assert counters["selected_backend"] not in node_lane_backends()
            assert (counters["node_lane_decline_reason"], counters["adopted_shots"]) == (ONE_SHOT, 0)
        elif counters["node_lane_decline_reason"] != NOT_ON_NEON:
            assert batch_one_route(counters) in ("node_lane", "avx2_edge")


@pytest.mark.parametrize("layered", (True, False), ids=("layered", "random"))
def test_explain_names_the_vertical_wave_that_a_batch_runs(layered):
    """``explain`` before the batch says what the counters say after it: the shape of the call in tiles, and the wave's own
    rule where a process capped to the scalar kernels takes the shots one by one."""
    pcm, probs, syndromes = sampled_problem("bb72_uniform_d6_p1e-3_x")
    decoder = EnsembleBpDecoder(pcm, channel_probs=probs, max_iterations=2, ensemble_size=2, layered=layered, axes=[V],
                                seed=7,
                                precision="i16", collect_statistics=True)
    single, wave = (plan["routes"]["vertical_wave"] for plan in (decoder.explain(1, entry_point="single"),
                                                                 decoder.explain(64)))
    decoder.batch_decode(np.ascontiguousarray(syndromes[syndromes.any(axis=1)][:64]), num_threads=1)
    assert wave["reason"] == decoder.counters["vertical_wave_decline_reason"]
    assert (wave["consulted"], wave["adopted"], wave["reason"]) == (
        (True, single["adopted"], single["reason"]) if ldpc.simd_backend() == "scalar"
        else (False, False, "the vertical wave backend requires exactly one shot"))


@pytest.mark.parametrize("members, axes, limit", [("layered", "hhhh", 1), ("random", "hhhh", 1), ("random", "hhhh", 4),
                                                  ("random", "hhvv", 1),
                                                  ("random", "hhvv", 2), ("random", "vvvv", 2)])
def test_the_member_team_runs_the_rounds_of_the_round_by_round_loop(members, axes, limit):
    """At several members a thread, at uneven shares and at more threads than members: no round past the cutoff, on a team as
    wide as the request, the members, the CPUs and the thread limit allow."""
    options = dict(correction_limit=limit, axes=[H if axis == "h" else V for axis in axes])
    if members == "layered":
        options.update(axes=None)
    else:
        options.update(ensemble_size=4, seed=7)
    team, _pcm, rows = _surface(_execution_policy=POLICY.PathParallelLatency, **options)
    loop, _pcm, _rows = _surface(_execution_policy=POLICY.ShotParallel, _node_lane_mode=NODE_LANE.Off, **options)
    proven = 0
    for row in rows[:12]:
        loop.decode(row)
        for threads in (1, 2, 3, 4, 7):
            team.batch_decode(row[None, :], num_threads=threads)
            counters = team.counters
            assert counters["selected_execution_policy"] is POLICY.PathParallelLatency
            assert counters["effective_workers"] == counters["effective_workers_min"] == min(
                threads, 4, runtime_worker_ceiling(), omp_thread_limit())
            assert counters["post_cutoff_member_rounds"] == 0
            assert counters["total_member_rounds"] == loop.counters["total_member_rounds"] > 0
            assert counters["bp_success_shots"] == loop.counters["bp_success_shots"] == loop.converged
            assert counters["all_members_failed_shots"] == 1 - loop.converged
        proven += loop.converged
    assert proven > 0, "no shot was proven, so the cutoff never applied"


@pytest.mark.parametrize("lanes, floor", [("node_lane", 0.80), ("vertical_wave", 0.90)])
def test_the_lanes_of_a_shot_are_filled_as_the_layout_says(lanes, floor):
    """The lanes are check rows or columns, sixteen at a time, and a partial tile is filled from the next wave: without that
    the occupancies are 0.793 and 0.885, with it 0.810 and 0.927. Each edge of a member takes one lane, on every shot."""
    if ldpc.simd_backend() != "avx512":
        pytest.skip("no 512-bit lanes on this build or CPU")
    vertical = lanes == "vertical_wave"
    decoder, pcm, rows = _surface(**(dict(ensemble_size=2, layered=True, axes=[V], precision="i16", _execution_policy="PathParallelLatency",
                                          seed=24301) if vertical else {}))
    readings = set()
    for row in rows[:3]:
        decoder.decode(row)
        counters = decoder.counters
        if not counters[f"{lanes}_lanes_issued"]:
            pytest.skip(counters["auto_fallback_reason"] or "not adopted on this host")
        readings.add(tuple(counters[f"{lanes}_lanes_{part}"] for part in ("issued", "live", "padding", "degree_tail")))
    (issued, live, padding, tail), = readings
    assert live + padding + tail == issued
    assert live == len(decoder.members) * int(np.count_nonzero(pcm)) > floor * issued
