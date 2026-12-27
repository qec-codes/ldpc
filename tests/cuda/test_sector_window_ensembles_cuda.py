"""CUDA ordered row waves compose with complete paths and cold windows."""
from dataclasses import replace

import numpy as np
import pytest
stim = pytest.importorskip("stim")
from _circuits import cross_round_dem  # noqa: E402
from _helpers import ExecutionProfile, rows_and_flags, sector_cuda_owner, WindowOptions  # noqa: E402
from ldpc.sector import SectorModel  # noqa: E402
from test_sector_window_ensembles import (problem, recipe, verify, inner_counters)  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def cuda_device():
    sector_cuda_owner(problem()[0], interface_rule="minsum")


CASES = [
    (4, 2, False, 2, False),
    (16, 2, True, 3, True),
    (32, 4, True, None, False),
]


@pytest.mark.parametrize("paths,total,layered,width,first", CASES)
def test_cuda_node_waves_preserve_scalar_physical_logical_and_status(paths, total, layered, width, first):
    model, rounds, samples = problem()
    plan = recipe(paths, total, layered)
    plan = replace(plan, options=dict(plan.options, stop_at_first_valid_path=first))
    if width:
        plan = replace(plan, window=WindowOptions(width, chunk_shots=3))
    kwargs = dict(detector_rounds=rounds if width else None)
    cpu = plan.compile(model, execution=ExecutionProfile("scalar", 1), **kwargs)
    physical, valid = cpu.batch_decode_correction(samples, details=True)
    valid = valid.converged
    logical, logical_valid = cpu.batch_decode(samples, details=True)
    logical_valid = logical_valid.converged
    verify(model, samples, physical, valid, logical, logical_valid)
    for mode in ("off", "force"):
        gpu = plan.compile(model, execution=ExecutionProfile("cuda", 1,
            options=dict(node_lane_mode=mode, chunk_shots=3, cooperative_threads=32,
                         use_cuda_graph=True, collect_statistics=True)), **kwargs)
        # Grow after capture, include a partial final chunk, reverse replay,
        # alternate physical/logical graphs, then recover from an empty call.
        for indices in ([2], [0, 1, 2, 3, 1, 2, 3], [3, 2, 1, 0], [], [2]):
            take = np.asarray(indices, dtype=int)
            actual, good = gpu.batch_decode_correction(samples[take], details=True)
            good = good.converged
            np.testing.assert_array_equal(actual, physical[take])
            np.testing.assert_array_equal(good, valid[take])
            out, status = gpu.batch_decode(samples[take], details=True)
            status = status.converged
            np.testing.assert_array_equal(out, logical[take])
            np.testing.assert_array_equal(status, logical_valid[take])
        counters = inner_counters(gpu)
        tiles = sum(counter["node_wave_tiles"] for counter in counters)
        rows = sum(counter["node_wave_rows"] for counter in counters)
        if not width or width == 3:
            assert (tiles > 0) == (mode == "force")
            assert rows >= 2 * tiles
            assert sum(counter["paths_started"] for counter in counters) == paths
            assert sum(counter["paths_skipped"] for counter in counters) == 0
        # Partial windows borrow the device entry without publishing host
        # inner counters. Their payload is independently checked above.
        gpu.decode_correction(samples[0])
        assert sum(counter["node_wave_tiles"] for counter in inner_counters(gpu)) == 0


@pytest.mark.parametrize("mode", ["off", "force"])
def test_cuda_feasible_failed_paths_repair_before_original_logical_proof(mode):
    model, _, samples = problem()
    # The independent pair at one iteration per sector, its BP proves nothing on this shot.
    base = recipe(4, 1, False, repair="lsd")
    plan = replace(base, options=dict(base.options, passes=2, iterations_per_pass=[1, 1], stop_at_first_valid=False, _min_feedback_visits=0))
    cpu = plan.compile(model, execution=ExecutionProfile("scalar", 1))
    gpu = plan.compile(model, execution=ExecutionProfile("cuda", 1,
        options=dict(node_lane_mode=mode, chunk_shots=3)))
    physical, valid = gpu.batch_decode_correction(samples[1:2], details=True)
    valid = valid.converged
    expected, good = cpu.batch_decode_correction(samples[1:2], details=True)
    good = good.converged
    np.testing.assert_array_equal(physical, expected)
    np.testing.assert_array_equal(valid, good)
    assert valid[0]
    assert gpu._decoder.counters["paths_started"] == 4
    assert gpu._decoder.counters["sector_repairs"] > 0
    logical, logical_valid = gpu.batch_decode(samples[1:2], details=True)
    logical_valid = logical_valid.converged
    verify(model, samples[1:2], physical, valid, logical, logical_valid)


@pytest.mark.parametrize("layered", [False, True])
@pytest.mark.parametrize("width", [None, 3, 2])
def test_cuda_layered_paths_preserve_cpu_orders_and_window_proof(layered, width):
    model, rounds, samples = problem()
    plan = recipe(4, 2, layered)
    if width:
        plan = replace(plan, window=WindowOptions(width, chunk_shots=3))
    kwargs = dict(detector_rounds=rounds if width else None)
    cpu = plan.compile(model, execution=ExecutionProfile("scalar", 1), **kwargs)
    expected, good = cpu.batch_decode_correction(samples, details=True)
    good = good.converged
    expected_logical, logical_good = cpu.batch_decode(samples, details=True)
    logical_good = logical_good.converged
    cpu_inners = cpu._decoder._inners if width else (cpu._decoder,)
    execution = ExecutionProfile("cuda", 1, options=dict(
        node_lane_mode="force", chunk_shots=3, cooperative_threads=32, use_cuda_graph=True))
    for candidate in (plan,):
        gpu = candidate.compile(model, execution=execution, **kwargs)
        gpu_inners = gpu._decoder._inners if width else (gpu._decoder,)
        assert len(gpu_inners) == len(cpu_inners)
        for reference, inner in zip(cpu_inners, gpu_inners):
            for path in range(4):
                for sector in (0, 1):
                    np.testing.assert_array_equal(inner.path_order(path, sector),
                                                  reference.path_order(path, sector))
        for indices in ([2], [3, 2, 1, 0], [0, 1, 2, 3]):
            take = np.asarray(indices)
            physical, valid = gpu.batch_decode_correction(samples[take], details=True)
            valid = valid.converged
            logical, logical_valid = gpu.batch_decode(samples[take], details=True)
            logical_valid = logical_valid.converged
            np.testing.assert_array_equal(physical, expected[take])
            np.testing.assert_array_equal(valid, good[take])
            np.testing.assert_array_equal(logical, expected_logical[take])
            np.testing.assert_array_equal(logical_valid, logical_good[take])
            verify(model, samples[take], physical, valid, logical, logical_valid)


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("interface", ["minsum"])
def test_cuda_window_forwards_statistics_without_changing_proof(width, interface):
    model, rounds, samples = problem()
    plan = replace(recipe(4, 2, True, repair="lsd"),
                   window=WindowOptions(width, chunk_shots=3))
    plan = replace(plan, options=dict(plan.options, interface_rule=interface))
    cpu = plan.compile(model, detector_rounds=rounds,
                       execution=ExecutionProfile("scalar", 1))
    gpu_plan = plan
    owners = []
    for enabled in (False, True):
        owner = gpu_plan.compile(model, detector_rounds=rounds,
            execution=ExecutionProfile("cuda", 1, options=dict(
                node_lane_mode="force", chunk_shots=3, use_cuda_graph=True,
                collect_statistics=enabled)))
        assert owner._decoder._inners
        assert all(inner.explain()["options"]["collect_statistics"] is enabled for inner in owner._decoder._inners)
        owners.append(owner)
    # The partial window uses the borrowed device seam, whose inner host
    # counters are not published. Test forwarding and original proof here;
    # the native statistics selector checks every result's work fields.
    for indices in ([2], [0, 1, 2, 3, 1], [1, 3, 2, 1, 0], [], [0]):
        rows = samples[np.asarray(indices, dtype=int)]
        for method in ("batch_decode_correction", "batch_decode"):
            expected = rows_and_flags(getattr(cpu, method)(rows, details=True))
            for owner in owners:
                for actual, reference in zip(rows_and_flags(getattr(owner, method)(rows, details=True)), expected,
                                             strict=True):
                    np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("width", [2, 3])
def test_cuda_window_forwards_lsd_growth_controls(width):
    model, rounds, samples = problem()
    base = recipe(4, 2, True, repair="lsd")
    # Typed repair options reject negative shifts; use a non-default admitted
    # shift to check that every local owner receives the growth controls.
    with pytest.raises(ValueError, match="candidate_tie_shift must be in"):
        replace(base.repair, _candidate_tie_shift=-1)
    growth = dict(bits_per_step=2, _candidate_tie_shift=1)
    plan = replace(base, repair=replace(base.repair, **growth),
                   window=WindowOptions(width, chunk_shots=3))
    cpu = plan.compile(model, detector_rounds=rounds,
                       execution=ExecutionProfile("scalar", 1))
    gpu = plan.compile(model, detector_rounds=rounds,
                       execution=ExecutionProfile("cuda", 1,
                           options=dict(chunk_shots=3, use_cuda_graph=True,
                                        repair_workspace_budget_bytes=1024 * 1024)))
    for inner in gpu._decoder._inners:
        assert inner.explain()["options"]["repair_workspace_budget_bytes"] == 1024 * 1024
    for inner in (*cpu._decoder._inners, *gpu._decoder._inners):
        assert {key: inner.explain()["options"][key] for key in growth} == growth
    for indices in ([1], [3, 2, 1, 0]):
        take = np.asarray(indices)
        for method in ("batch_decode_correction", "batch_decode"):
            actual, status = getattr(gpu, method)(samples[take], details=True)
            status = status.converged
            expected, valid = getattr(cpu, method)(samples[take], details=True)
            valid = valid.converged
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(status, valid)


def test_cuda_one_shot_logical_calls_launch_windows_ahead_and_equal_the_batch():
    """A one-shot logical call starts the windows its syndrome leaves on their original rows; a batch runs in series."""
    model, rounds, _ = problem()
    rng = np.random.default_rng(20261116)
    samples = (rng.random((48, model.detector_count)) < 0.04).astype(np.uint8)
    samples[:, -1] = 0  # the detector no fault reaches stays off
    plan = replace(recipe(4, 2, True, repair="lsd"), window=WindowOptions(2, chunk_shots=8))
    gpu = plan.compile(model, detector_rounds=rounds,
                       execution=ExecutionProfile("cuda", 1,
                           options=dict(node_lane_mode="force", chunk_shots=8, cooperative_threads=32,
                                        use_cuda_graph=True)))
    expected, good = gpu.batch_decode(samples, details=True)
    good = good.converged
    launches = []
    for bit_packed in (False, True, False):
        before = gpu._decoder.counters["graph_launches"]
        for index in range(len(samples)):
            shot, row = samples[[index]], expected[index]
            if bit_packed:
                shot, row = np.packbits(shot, axis=1, bitorder="little"), np.packbits(row, bitorder="little")
            logical, valid = gpu.batch_decode(shot, details=True, bit_packed=bit_packed)
            np.testing.assert_array_equal(logical[0], row)
            assert valid.converged[0] == good[index]
        launches.append(gpu._decoder.counters["graph_launches"] - before)
    # A serial one-shot call launches one executable; a call with a window launched ahead launches at least two.
    assert launches[0] > len(samples)
    assert launches[1] == launches[2]  # the packed rows leave the same windows to launch ahead
    # trim() releases the launch-ahead slots with the rest; the next calls grow and capture them again.
    gpu._decoder.trim()
    assert gpu._decoder.device_bytes_held == 0
    for index in range(8):
        logical, valid = gpu.batch_decode(samples[[index]], details=True)
        valid = valid.converged
        np.testing.assert_array_equal(logical[0], expected[index])
        assert valid[0] == good[index]


def _crossing_problem(crossing):
    return (SectorModel.from_dem(cross_round_dem(crossing), partition=[0, 0, 1, 1] * 12),
            np.array([row // 16 for row in range(48)]))


@pytest.mark.parametrize("crossing,ahead", [(0.15, True), (0.17, False)])
def test_cuda_launches_ahead_follow_the_plan_time_validity(crossing, ahead):
    """The second window's validity is (1 - crossing)**4: 0.52 is launched ahead, 0.47 runs every call in series."""
    model, rounds = _crossing_problem(crossing)
    rng = np.random.default_rng(20261117)
    samples = (rng.random((48, model.detector_count)) < 0.04).astype(np.uint8)
    samples = samples[samples.any(axis=1)]
    plan = replace(recipe(4, 2, True, repair="lsd"), window=WindowOptions(2, chunk_shots=8))
    gpu = plan.compile(model, detector_rounds=rounds,
                       execution=ExecutionProfile("cuda", 1,
                           options=dict(node_lane_mode="force", chunk_shots=8, cooperative_threads=32,
                                        use_cuda_graph=True)))
    expected, good = gpu.batch_decode(samples, details=True)
    good = good.converged
    before = gpu._decoder.counters["graph_launches"] + gpu._decoder.counters["graph_captures"]
    for index in range(len(samples)):
        logical, valid = gpu.batch_decode(samples[[index]], details=True)
        valid = valid.converged
        np.testing.assert_array_equal(logical[0], expected[index])
        assert valid[0] == good[index]
    launched = gpu._decoder.counters["graph_launches"] + gpu._decoder.counters["graph_captures"] - before
    # In series every nonzero one-shot call is one executable, the first of them captured.
    assert (launched > len(samples)) == ahead
    assert ahead or launched == len(samples)
