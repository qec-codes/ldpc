"""A batch is its single shots: the same rows, proofs and iteration counts at every batch size and thread count, each result in
an array of the caller's own. The sizes stand on both sides of every switch between executors: the path team that takes shots in
turn, the shot tiles, the member team, the chunks dealt to workers (``workers * 16 * 8`` shots) and the device's chunk.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

stim = pytest.importorskip("stim")

from _circuits import circuit as _circuit
from _helpers import (DecodingPlan, ExecutionProfile, SectorDecoder, WindowOptions, all_syndromes, decoder_named,
                      ensemble_native, random_case, rows_and_flags, rows_and_routes, sampled_syndromes)
import ldpc
from ldpc.window import detector_rounds_from_coordinates

_SHOTS = 72
_BATCHES = (0, 1, 2, 3, 4, 5, 8, 17, 33, 64, _SHOTS)
_THREADS = (0, 1, 2, 4)


def _rows(circuit, seed: int = 11) -> np.ndarray:
    dets, _ = circuit.compile_detector_sampler(seed=seed).sample(_SHOTS, separate_observables=True)
    return np.ascontiguousarray(dets.astype(np.uint8))


def alone(decoder, shots) -> tuple[np.ndarray, ...]:
    """Each shot by a call of its own: rows, iteration counts, proofs."""
    return tuple(map(np.array, zip(*((decoder.decode(shot), getattr(decoder, "iter", 0), decoder.converged) for shot in shots))))


_SD5 = "superdense_uniform_d5_p1e-3"
_ROUTES = {
    "sector, two sectors": lambda: ldpc.Vibe(_circuit(_SD5)),
    "sector, one sector": lambda: ldpc.Vibe(_circuit("bb72_uniform_d6_p3e-3_x")),
    "sector window": lambda: ldpc.Vibe(
        (c := _circuit(_SD5)), detector_rounds=detector_rounds_from_coordinates(c, time_coordinate=2), window=3),
    "matrix": lambda: ldpc.Vibe(_circuit(_SD5), method="full", max_iterations=5, refinement=32),
    "matrix, four members": lambda: ldpc.Vibe(_circuit(_SD5), method="full", max_iterations=5, ensemble_size=4),
    "BP+LSD-0": lambda: ldpc.BpLsdDecoder(_circuit(_SD5), max_iterations=20),
    "BP alone": lambda: ldpc.BpDecoder(_circuit(_SD5), max_iterations=3),
}
_SOURCES = {"sector, one sector": "bb72_uniform_d6_p3e-3_x"}


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_a_row_is_the_same_at_every_batch_size_and_thread_count(route: str) -> None:
    decoder = _ROUTES[route]()
    rows = _rows(_circuit(_SOURCES.get(route, _SD5)))
    single, _, proved = alone(decoder, rows)
    assert proved.any() and proved.all() == (route != "BP alone")
    np.testing.assert_array_equal(decoder.batch_decode(rows[5:6])[0], single[5])
    for threads in _THREADS:
        for batch in _BATCHES:
            where = f"{route}: B={batch}, T={threads}"
            got = decoder.batch_decode(rows[:batch], num_threads=threads)
            np.testing.assert_array_equal(got, single[:batch], err_msg=where)
            got, details = decoder.batch_decode(rows[:batch], num_threads=threads, details=True)
            np.testing.assert_array_equal(got, single[:batch], err_msg=where)
            np.testing.assert_array_equal(details.converged, proved[:batch], err_msg=where)


_REPAIR_ONLY = ("OsdDecoder", "LsdDecoder")
_CLASSES = ("BpDecoder", "BpOsdDecoder", "BpLsdDecoder", *_REPAIR_ONLY, "EnsembleBpDecoder", "EnsembleBpOsdDecoder",
            "EnsembleBpLsdDecoder")
_CASES = [(name, backend, precision) for name in _CLASSES for backend in ("scalar", "cuda")
          for precision in ("f32", "f64", "i8", "i16") if precision in ("f32", "f64") or name not in _REPAIR_ONLY]


@pytest.mark.parametrize("name,backend,precision", _CASES)
def test_a_batch_of_a_matrix_is_its_single_shots_in_arrays_of_its_own(name: str, backend: str, precision: str) -> None:
    if backend == "cuda" and "cuda" not in ldpc._decoder_support_matrix()[name]:
        pytest.skip("optional CUDA build is disabled")
    matrix, probabilities = random_case(20260822, check_count=9, bit_count=18)
    shots = sampled_syndromes(matrix, 2051, rate=0.2, seed=29)
    options = dict(backend=backend, precision=precision, channel_probs=probabilities)
    if name not in _REPAIR_ONLY:
        options.update(max_iterations=6)
    if name.startswith("Ensemble"):
        options.update(ensemble_size=2, seed=69, member_cutoff="complete_round")
    if precision in ("i8", "i16"):
        options["fractional_bits"] = 2 if precision == "i8" else 6
    if backend == "cuda":
        options.update(chunk_shots=31, stream_chunks=True, collect_posteriors=False)
    decoder = decoder_named(name)(matrix, **options)
    single, iterations, converged = alone(decoder, shots)
    kept = []
    for count, threads in ((0, 1), (1, 1), (30, 1), (31, 1), (32, 1), (98, 1), (255, 2), (256, 2), (1023, 8), (1024, 8),
                           (2051, 1), (1, 1)):
        given = shots[:count].copy()
        rows, details = decoder.batch_decode(given, num_threads=threads, details=True)
        kept += [(rows, single[:count]), (decoder.batch_decode(given, num_threads=threads), single[:count])]
        if name in _REPAIR_ONLY:
            assert details.iterations is None
        else:
            np.testing.assert_array_equal(details.iterations, iterations[:count], err_msg=f"{count} shots, {threads} threads")
            assert details.iterations.dtype == np.int32
        np.testing.assert_array_equal(details.converged, converged[:count])
        given[:] = 0
        kept.append((decoder.decode(shots[3]), single[3]))
    del decoder
    for rows, want in kept:
        assert type(rows) is np.ndarray and rows.dtype == np.uint8 and rows.flags["C_CONTIGUOUS"] and rows.flags.writeable
        np.testing.assert_array_equal(rows, want)


@pytest.mark.parametrize("family", ["BpOsdDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder"])
def test_shots_at_the_ceiling_of_the_messages_leave_every_row_as_it_is_alone(family: str) -> None:
    """All-ones shots, which run 1000 iterations of min-sum up to the bound of the messages, among all-zero ones."""
    rng = np.random.default_rng(5)
    matrix = np.zeros((8, 16), np.uint8)
    for column in range(16):
        matrix[rng.choice(8, size=4, replace=False), column] = 1
    decoder = decoder_named(family)(matrix, precision="f64", channel_probs=0.01, schedule="SerialVerticalBitwise",
                                    max_iterations=1000, **({"ensemble_size": 2} if "Ensemble" in family else {"layered": False}))
    for failing in ([0], [63], [7, 19, 40], range(0, 64, 5)):
        shots = np.zeros((64, 8), np.uint8)
        shots[failing] = 1
        single, iterations, converged = alone(decoder, shots)
        assert set(iterations) == {0, 1000} and converged.all()
        for threads in (1, 2, 4, 8, 16):
            rows, details = decoder.batch_decode(shots, num_threads=threads, details=True)
            np.testing.assert_array_equal(rows, single)
            np.testing.assert_array_equal(rows @ matrix.T % 2, shots)
            np.testing.assert_array_equal(details.converged, converged)
            np.testing.assert_array_equal(details.iterations, iterations)


@pytest.mark.parametrize("wrapper", ("sector", "window", "plan"))
@pytest.mark.parametrize("backend", ("scalar", "cuda"))
def test_a_sector_a_window_and_a_plan_keep_each_result_after_later_calls(wrapper: str, backend: str) -> None:
    from ldpc.window import SlidingWindowDecoder, _SlidingWindowPlan
    from test_sliding_window import chain, factory

    if backend == "cuda" and "cuda" not in ldpc._decoder_support_matrix()["LsdDecoder"]:
        pytest.skip("optional CUDA build is disabled")
    execution = dict(chunk_shots=3, use_cuda_graph=True) if backend == "cuda" else {}
    if wrapper == "sector":
        from test_sector_cuda import model

        decoder, rows = SectorDecoder(model(), backend=backend, interface_rule="minsum", layered=False, ensemble_size=2, passes=3,
                                      iterations_per_pass=[2, 3, 1], **execution), all_syndromes()[:4]
    else:
        matrix, rows = chain()
        rows, probabilities = rows[:4], [.1] * matrix.shape[1]
        if wrapper == "window":
            decoder = SlidingWindowDecoder(_SlidingWindowPlan(matrix, range(6), window=3, commit=2),
                                           factory("LsdDecoder", backend=backend, **execution),
                                           channel_probs=probabilities, chunk_shots=3)
        else:
            decoder = DecodingPlan("lsd", window=WindowOptions(3, commit=2, chunk_shots=3)).compile(
                matrix, channel_probs=probabilities, detector_rounds=range(6),
                execution=ExecutionProfile(backend, 1, execution))
    pair, kept = rows_and_routes if wrapper == "sector" else rows_and_flags, []
    single = np.array([decoder.decode_correction(row, num_threads=1) for row in rows])
    second = pair(decoder.batch_decode_correction(rows, num_threads=1, details=True))[1].copy()
    for count in (0, 1, 2, 3, 4, 10, 1):
        chosen = np.arange(count) % len(rows)
        got = pair(decoder.batch_decode_correction(rows[chosen], num_threads=1, details=True))
        kept += [(got[0], single[chosen]), (got[1], second[chosen]), (decoder.decode_correction(rows[-1]), single[-1])]
        assert got[0].dtype == np.uint8
    with pytest.raises((ValueError, TypeError)):
        decoder.batch_decode(rows[0])
    with pytest.raises((ValueError, TypeError)):
        decoder.decode(rows)
    del decoder
    for got, want in kept:
        assert type(got) is np.ndarray and got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("members", [2, 4])
@pytest.mark.parametrize("policy", ["AsyncMemberCohort", "PathParallelLatency"])
def test_a_small_matrix_batch_runs_its_shots_on_the_member_team_in_turn(policy: str, members: int) -> None:
    """At the automatic count a batch of at most ``ensemble_size`` shots runs each shot on the member team in turn
    (under the two executors whose one-shot route the team is; under ``Force``, below its four-shot floor), with the
    rows ``decode`` gives and the repairs it makes; one more shot, or an explicit count, keeps the batch route. Superdense d5 at 3e-3 fails BP on about a third
    of its rows, so calls with two and more repairs run in turn, and a zero row runs before and after a repaired one;
    both the logical and the correction outputs are compared."""
    circuit = _circuit("superdense_uniform_d5_p3e-3")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decoder = ldpc.Vibe(circuit, method="full", max_iterations=5, refinement=32, ensemble_size=members, _execution_policy=policy)
    team_executor = ldpc._core._HAS_OPENMP
    floor = 4 if decoder._simd_mode is ensemble_native.SerialEnsembleSimdMode.Force else None  # the forced lane floor
    rows = _rows(circuit, seed=29)
    rows[1] = 0  # a zero row
    single, solves = [], []
    for row in rows:
        single.append(np.asarray(decoder.decode(row)).copy())
        solves.append(decoder.lsd_invocations)  # this call's repairs
    single = np.array(single)
    corrections = np.array([np.asarray(decoder.decode_correction(row)).copy() for row in rows])
    failed = [i for i, count in enumerate(solves) if count]
    converged = [i for i, count in enumerate(solves) if not count and rows[i].any()]
    assert len(failed) >= members + 1 and converged, (len(failed), len(converged))
    f, zero, c = failed, 1, converged[0]
    # The team a one-shot call of a non-zero row runs: min(members, the threads the process grants, OMP_NUM_THREADS
    # included). The in-turn bound is that team, so a narrower grant narrows it.
    decoder.decode(rows[f[0]])
    team = int(decoder.counters["path_capacity"]["available"]) if team_executor else 1
    picks = [f[:2], f[1::-1], [f[0], zero], [zero, f[0]], [c, f[0]], [f[0], zero, *f[1:members - 1]],
             [f[0], zero, *f[1:members]], f[:members], f[:members + 1]]
    for pick in map(list, dict.fromkeys(map(tuple, picks))):
        chosen = np.array(pick)
        where = f"{policy}, M={members}: rows {pick}"
        np.testing.assert_array_equal(np.asarray(decoder.batch_decode(rows[chosen])), single[chosen], where)
        assert decoder.lsd_invocations == sum(solves[i] for i in pick), where
        ran = decoder.counters["selected_execution_policy"]
        in_turn = (team_executor and team > 1 and len(pick) <= min(members, team)
                   and (floor is None or len(pick) < floor))
        assert (ran.name == "PathParallelLatency") == in_turn, (where, ran)
        np.testing.assert_array_equal(np.asarray(decoder.batch_decode_correction(rows[chosen])),
                                      corrections[chosen], where)
        np.testing.assert_array_equal(np.asarray(decoder.batch_decode(rows[chosen], num_threads=2)),
                                      single[chosen], where)
        assert decoder.counters["selected_execution_policy"].name != "PathParallelLatency", where
