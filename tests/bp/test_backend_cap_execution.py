"""``backend=`` as executed: the instructions that ran, read from what a decoder publishes after a call.

A name caps the routes of a decoder as ``LDPC_SIMD_BACKEND`` caps those of a process, and no cap changes a row.
``test_direct_backend_registry.py`` holds which names are granted, ``test_avx2_routes.py`` the table of the objects,
``tests/interface/test_route_readback.py`` that ``explain`` names what runs, and ``tests/ensembles/test_ensemble_routes.py`` the
rows of every kernel.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

import numpy as np
import pytest

import ldpc
from _circuits import circuit, surface_circuit
from _helpers import (
    EnsembleBpDecoder, EnsembleBpLsdDecoder, ensemble_native as native, fixed_degree_matrix, is_unavailable_isa_refusal,
    node_lane_backends, ragged_matrix, sampled_syndromes, wide_wave_pcm)
from _subprocess import run_ldpc_python

HOST = ldpc.simd_backend()
CAPS = {"avx512": ("auto", "avx512", "avx2", "scalar"), "avx2": ("auto", "avx2", "scalar")}.get(HOST, ("auto", "scalar"))
BYTES = {"avx512": 64, "avx2": 32, "neon": 16, "scalar": 0}
PIPELINES = [(name, precision) for name in ("BpLsdDecoder", "BpOsdDecoder") for precision in ("i16", "i8")]
#: One decoder of each family of kernels: flooding, layered rows and their node lanes, the integer lanes before a repair, and
#: the paths of both ensembles.
CELLS = {
    "flooding": (ldpc.BpDecoder, dict(schedule="Flooding")),
    "layered": (ldpc.BpDecoder, dict(layered=True)),
    "layered LSD": (ldpc.BpLsdDecoder, dict(layered=True)),
    **{f"{name} {precision}": (getattr(ldpc, name), dict(precision=precision)) for name, precision in PIPELINES},
    "layered paths": (EnsembleBpDecoder, dict(_execution_policy="PathParallelLatency", ensemble_size=4, correction_limit=4, layered=True)),
    "layered paths LSD": (EnsembleBpLsdDecoder, dict(_execution_policy="PathParallelLatency", ensemble_size=4, layered=True)),
}


def _banded():
    """600 rows of three bits whose layers are wide enough for the node lanes."""
    matrix = np.zeros((600, 900), dtype=np.uint8)
    for offset in (0, 1, 7):
        matrix[np.arange(600), (np.arange(600) + offset) % 900] = 1
    matrix[np.flatnonzero(~matrix.any(axis=0)) % 600, np.flatnonzero(~matrix.any(axis=0))] = 1
    return matrix


def _ran(cell: str, backend: str) -> dict:
    """What one cell runs, shot by shot and as a batch, and its rows. The reasons for declining are left out, because a
    capped process and a named cap word them differently."""
    if cell == "sector passing":
        source = surface_circuit(3, p=0.03)
        decoder = ldpc.Vibe(source, ensemble_size=2, backend=backend)
        shots = source.compile_detector_sampler(seed=5).sample(40).astype(np.uint8)
    else:
        cls, options = CELLS[cell]
        matrix = _banded()
        decoder = cls(matrix, channel_probs=np.full(900, 0.03), max_iterations=10, backend=backend, **options)
        shots = sampled_syndromes(matrix, 40, rate=0.03)
    single = [np.asarray(decoder.decode(shot)).tolist() for shot in shots[:8]]
    batch = np.asarray(decoder.batch_decode(shots, num_threads=1)).tolist()
    assert batch[:8] == single, (cell, backend)
    read = [decoder.explain(count) for count in (1, 40)]
    routes = [(call["effective_executor"], call["lane_width"], {
        name: [route[key] for key in ("adopted", "object", "isa", "lane_width")] for name, route in call.get("routes", {}).items()})
        for call in read]
    return json.loads(json.dumps(dict(routes=routes, rows=batch)))


@pytest.mark.parametrize("cap", ("avx2", "scalar"))
def test_a_named_cap_runs_what_a_capped_process_runs(cap) -> None:
    """The same objects for one shot and for a batch, none beyond the cap, and the rows of a decoder without one."""
    if cap == "avx2" and HOST not in ("avx2", "avx512"):
        pytest.skip("the avx2 cap needs an AVX2 build, CPU and process cap")
    done = run_ldpc_python(
        "import json, sys\nsys.path.insert(0, sys.argv[1])\n"
        "from test_backend_cap_execution import CELLS, _ran\n"
        "print(json.dumps({cell: _ran(cell, 'auto') for cell in (*CELLS, 'sector passing')}))",
        args=[str(Path(__file__).parent)], env=dict(os.environ, LDPC_SIMD_BACKEND=cap), timeout=300)
    assert done.returncode == 0, done.stderr
    for cell, capped in json.loads(done.stdout.splitlines()[-1]).items():
        named, free = _ran(cell, cap), _ran(cell, "auto")
        assert named == capped, cell
        assert named["rows"] == free["rows"], cell
        wider = ("avx512",) if cap == "avx2" else ("avx512", "avx2", "neon")
        assert not any(name in str(named["routes"]).lower() for name in wider), cell


@pytest.mark.parametrize("precision", ("f32", "f64", "i16", "i8"))
def test_a_full_batch_runs_the_widest_registers_under_its_cap(precision) -> None:
    """One path and, at two paths, the tiles of an ensemble."""
    matrix = fixed_degree_matrix(256, 512, 20, 20260901)
    rows, common = sampled_syndromes(matrix, 512), dict(channel_probs=np.full(512, 0.05), max_iterations=5, precision=precision)
    published = {}
    for cap in CAPS:
        width = BYTES[HOST if cap == "auto" else cap]
        decoder = ldpc.BpDecoder(matrix, backend=cap, **common)
        decoded = [decoder.batch_decode(rows, num_threads=4)]
        assert (decoder._last_flat_batch_native_vector_bytes if precision.startswith("f")
                else decoder._last_batch_native_vector_bytes) == width, cap
        mode = {} if precision == "i16" else dict(_simd_mode=native.SerialEnsembleSimdMode.Auto)
        paths = EnsembleBpDecoder(matrix, backend=cap, ensemble_size=2, correction_limit=2, collect_statistics=True, **mode, **common)
        decoded.append(paths.batch_decode(rows, num_threads=4))
        size = np.dtype(precision.replace("i8", "i1").replace("i16", "i2").replace("f32", "f4").replace("f64", "f8")).itemsize
        assert paths.counters["selected_vector_width"] == max(1, width // size), cap
        published[cap] = decoded
    for cap in CAPS:
        np.testing.assert_array_equal(published[cap], published["scalar"], err_msg=cap)


@functools.cache
def _large_problem():
    source = circuit("bb144_uniform_d12_p1e-3_xz")
    return ldpc.dem.compile_dem(source), source.compile_detector_sampler(seed=5).sample(200).astype(np.uint8)


@pytest.mark.skipif(HOST != "avx512", reason="AVX-512 alone has lanes of half its width to run")
@pytest.mark.parametrize("name, precision", [("BpDecoder", "f32"), ("BpLsdDecoder", "f64"), ("BpDecoder", "i16"),
                                             ("BpLsdDecoder", "i8")])
def test_a_block_beyond_the_shared_cache_runs_half_the_lanes(name, precision) -> None:
    """A batch runs AVX2's lanes in place of AVX-512's where the blocks of the workers on one L3 cache outgrow it.
    ``explain`` names the lanes that ran, and the rows are the same, also where the repair reads the round-minimum history.
    A thread without a claim takes no cache: 44 shots on four threads and 66 on six make fewer claims than threads. One
    worker beside 4,096 processes has the smallest part of the cache. ``bp_execution_plan.cpp`` holds the rule.
    """
    problem, shots = _large_problem()
    decoder = getattr(ldpc, name)(problem.check_matrix, channel_probs=problem.channel_probs, precision=precision, max_iterations=4)
    witness = "_last_flat_batch_native_vector_bytes" if precision in ("f32", "f64") else "_last_batch_native_vector_bytes"

    def batches():
        for count, threads in ((40, 1), (44, 4), (66, 6), (200, 8)):
            rows = decoder.batch_decode(shots[:count], num_threads=threads)
            lanes = decoder.explain(count, num_threads=threads)["routes"]["cross_shot"]
            if lanes["consulted"]:
                assert getattr(decoder, witness) == BYTES[lanes["isa"]], (count, threads)
            yield lanes["isa"], rows

    alone = list(batches())
    ldpc._native_core._set_worker_processes(4096)
    try:
        beside = list(batches())
    finally:
        ldpc._native_core._set_worker_processes(1)
    for (own, rows), (shared, same) in zip(alone, beside):
        np.testing.assert_array_equal(same, rows)
        assert shared == own or (own, shared) == ("avx512", "avx2")


def test_a_call_walks_no_table_of_routes() -> None:
    """A decoder settles its routes when it is built."""
    matrix = fixed_degree_matrix(64, 128, 6, 20260901)
    rows = sampled_syndromes(matrix, 300)
    before = ldpc._native_core._direct_route_policy_invocations()
    for schedule in ("SerialHorizontalCheckwise", "SerialVerticalBitwise", "SingleScanFlooding"):
        for cap in CAPS:
            decoder = ldpc.BpDecoder(matrix, channel_probs=np.full(128, 0.05), max_iterations=4, schedule=schedule, backend=cap)
            decoder.batch_decode(rows, num_threads=4)
            decoder.decode(rows[0])
    assert ldpc._native_core._direct_route_policy_invocations() == before


# ---------------------------------------------------------------------------
# One shot: the rows of a layer, or two rows without a common bit, side by side
# ---------------------------------------------------------------------------


def _layered(matrix, **options):
    return ldpc.BpDecoder(matrix, **{**dict(channel_probs=np.full(matrix.shape[1], 0.03), max_iterations=6, layered=True), **options})


def test_a_layered_decoder_runs_the_rows_of_a_layer_side_by_side() -> None:
    """Where a layer fills two registers; the decoder names the reason where it does not, or where the order has no layers."""
    wide, narrow = wide_wave_pcm(256, 8192, (0, 3, 7)), ragged_matrix([64] * 128, 4096, np.random.default_rng(20260921))
    serial, layered, few = _layered(wide, layered=False), _layered(wide), _layered(narrow)
    for decoder, words in ((serial, "layered update order"), (few, "")):
        assert (decoder._serial_horizontal_wave_active, decoder._serial_horizontal_wave_width) == (False, 0)
        assert words in decoder._serial_horizontal_wave_decline_reason != ""
    reason = few._serial_horizontal_wave_decline_reason
    if HOST == "neon":
        assert "measured no faster" in reason and "backend='neon' runs it" in reason
        layered = _layered(wide, backend="neon")
    else:
        assert reason == "the route table did not select the node-lane family for this shape"
    if HOST == "scalar":
        assert not layered._serial_horizontal_wave_active
        return
    assert layered.layer_count > 1 and layered._serial_horizontal_wave_active
    assert layered._serial_horizontal_wave_width == (4 if HOST == "neon" else 16)
    for cap in CAPS[1:]:
        assert _layered(wide, backend=cap)._serial_horizontal_wave_active == (cap != "scalar")
    # four and more threads share the layout, and each has its own messages
    shots, expected = sampled_syndromes(wide, 96, rate=0.02), _layered(wide, backend="scalar")
    rows, details = expected.batch_decode(shots, num_threads=1, details=True)
    for threads in (1, 4):
        same, read = layered.batch_decode(shots, num_threads=threads, details=True)
        np.testing.assert_array_equal(same, rows)
        np.testing.assert_array_equal(read.iterations, details.iterations)
    np.testing.assert_array_equal([layered.decode(shot) for shot in shots[:8]], rows[:8])


def test_long_rows_without_a_common_bit_run_in_pairs() -> None:
    """The next row in a layer has none, in a drawn order every row has one. Rows at the end of a layer run alone."""
    matrix = ragged_matrix([64] * 128, 4096, np.random.default_rng(20260921))
    empty = np.flatnonzero(~matrix.any(axis=0))
    matrix[empty % 128, empty] = 1
    assert _layered(matrix, layered=False)._serial_check_row_pair_steps == 0
    shots, expected = sampled_syndromes(matrix, 16, rate=0.01), None
    for cap in reversed(CAPS):
        decoder = _layered(matrix, backend=cap, _min_sum_offset=0.125, min_sum_normalization=0.875, _min_sum_clamp=2.5)
        steps = decoder._serial_check_row_pair_steps
        assert 0 < 3 * steps <= 4 * (128 - steps), cap
        rows = [np.asarray(decoder.decode(shot)).tobytes() for shot in shots]
        expected = expected or rows
        assert rows == expected, cap


def _paths(matrix, precision, **options):
    """The paths of one shot, or a skip where the build has no object for them."""
    settings = dict(channel_probs=np.full(matrix.shape[1], 0.04), max_iterations=6, ensemble_size=4, correction_limit=4,
                    collect_statistics=True, _execution_policy="PathParallelLatency", layered=True,
                    precision=precision)
    try:
        return EnsembleBpDecoder(matrix, **{**settings, **options})
    except (RuntimeError, ValueError) as error:
        if is_unavailable_isa_refusal(str(error)):
            pytest.skip(str(error))
        raise


@pytest.mark.parametrize("precision, axis", [*((name, "HorizontalChecks") for name in ("f32", "f64", "i16", "i8")),
                                             ("i16", "VerticalBits")])
def test_the_lanes_of_a_shot_add_up_or_a_reason_stands(precision, axis) -> None:
    """The lanes issued are whole registers, and each is live, padding, or past the end of its row."""
    matrix = _banded() if axis == "HorizontalChecks" else wide_wave_pcm()
    decoder = _paths(matrix, precision, layered=True, axes=[getattr(native.SerialEnsembleAxis, axis)])
    decoder.decode(sampled_syndromes(matrix, 1, rate=0.04)[0])
    counters, route = decoder.counters, "node_lane" if axis == "HorizontalChecks" else "vertical_wave"
    issued, reason = counters[f"{route}_lanes_issued"], counters[f"{route}_decline_reason"]
    assert (issued > 0) == (reason == "")
    assert issued % counters["selected_vector_width"] == 0
    assert issued == sum(counters[f"{route}_lanes_{part}"] for part in ("live", "padding", "degree_tail"))


def test_an_int8_decoder_times_its_node_lanes_as_it_is_built() -> None:
    """Both times are published, the lanes run where they win by the margin, and the rows do not depend on the choice. A busy
    machine refuses the measurement by name, and the members' own kernel runs."""
    if HOST == "scalar":
        pytest.skip("LDPC_SIMD_BACKEND caps this process to the scalar kernels")
    shot = sampled_syndromes(_banded(), 1, rate=0.04)[0]
    timed = _paths(_banded(), "i8", layered=True)
    never = _paths(_banded(), "i8", layered=True, _node_lane_mode=native.SerialEnsembleNodeLaneMode.Off)
    np.testing.assert_array_equal(timed.decode(shot), never.decode(shot))
    assert (timed.iter, never.counters["node_lane_lanes_issued"]) == (never.iter, 0)
    assert "disabled by configuration" in never.counters["node_lane_decline_reason"]
    counters, reason = timed.counters, timed.counters["node_lane_decline_reason"]
    lanes = counters["selected_backend"] in node_lane_backends()
    assert lanes == (counters["node_lane_lanes_issued"] > 0) == (reason == "")
    if "did not resolve" not in reason:
        lane, kernel = (int(counters[f"node_lane_calibration_{name}_ns"]) for name in ("lane", "iteration"))
        assert min(lane, kernel) > 0 and lanes == (lane * 1.03 < kernel), (lane, kernel, reason)
        assert lanes or "calibration measured the int8 per-member iteration faster" in reason


def test_avx512_by_name_runs_the_thirty_two_lane_int16_row() -> None:
    """Without the name an AVX-512 process runs the row of sixteen lanes. The rows are the same."""
    if HOST != "avx512":
        pytest.skip("this process has no AVX-512 int16 row")
    # layers of 2, 2 and 140 rows, too narrow for the node lanes: every two rows of different layers share a bit
    groups = np.repeat([0, 1, 2], [2, 2, 140])
    pairs = np.argwhere(np.triu(groups[:, None] != groups))
    matrix = np.zeros((144, len(pairs)), dtype=np.uint8)
    matrix[pairs.T, np.arange(len(pairs))] = 1
    shots, published = sampled_syndromes(matrix, 12, rate=0.04), []
    for cap, ran in (("auto", (native.SerialEnsembleBackend.Avx2, 16)), ("avx512", (native.SerialEnsembleBackend.Avx512, 32))):
        decoder = _paths(matrix, "i16", max_iterations=5, backend=cap)
        published.append([(np.asarray(decoder.decode(shot)).tobytes(), decoder.iter, decoder.converged,
                           decoder.last_selected_member) for shot in shots])
        assert (decoder.counters["selected_backend"], decoder.counters["selected_vector_width"]) == ran
    assert published[0] == published[1]
