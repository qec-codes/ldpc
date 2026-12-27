"""The path capacity record on the CUDA owners (``decoders/core/path_capacity.hpp``).

The sector owner states the configuration record natively and in its execution
descriptor, and each call's record under ``counters["execution"]``; the
ensemble lanes state theirs as ``_path_capacity`` and in ``execution_record``.
The warning that reads the configuration record is Python's
(``tests/interface/test_path_capacity.py``)."""
import warnings

import numpy as np
import pytest

import ldpc
from test_cuda_member_refill import _device_attribute
from test_sector_cuda import model, require_cuda_device  # noqa: F401  (the device fixture)
from _circuits import circuit as packaged_circuit, four_detector_model
from _helpers import all_syndromes, decoder_named, rows_and_routes, SectorDecoder

CLUSTER_LAUNCH = 120  # cudaDevAttrClusterLaunch
KEYS = {"paths", "requested", "available", "rounds", "unit", "task_threads"}


def rounds(record):
    return -(-record["requested"] // record["available"])


def sector(**options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the oversubscription warning has its own tests
        return SectorDecoder(model(), backend="cuda", interface_rule="minsum", ensemble_size=4, **options)


def test_the_sector_owner_states_its_configuration_record():
    gpu = sector(stop_at_first_valid_path=False)
    record = gpu._native.path_capacity
    assert set(record) == KEYS and record["unit"] == "device tasks"
    assert record["paths"] == record["requested"] == 4
    # Four paths fit any device: one shot's tasks run at once.
    assert record["available"] >= 4 and record["rounds"] == 1
    # The threads a counted task runs: the cluster task's, the batch-one task's, the wide task's or the configured width.
    assert record["task_threads"] in (2048, 512, 128, gpu._native.options["cooperative_threads"])
    assert gpu.explain()["path_capacity"] == record


@pytest.mark.parametrize("distance, threads", [(3, 512), (5, 512), (7, 512), (9, 2048)])
def test_one_shot_of_the_default_cohort_runs_the_batch_one_task(distance, threads):
    """The default float32 cohort runs one shot as one 512-thread task a path, and as a cluster of four on a model of
    2,048 columns, whatever registers the compiler would take: the entries' launch bounds hold them to one block. The
    branched launch follows from either task (``ldpc_cuda_sector_parity fork-tasks``)."""
    if threads == 2048 and not _device_attribute(CLUSTER_LAUNCH):
        pytest.skip("this CUDA device takes no cluster launches (cudaDevAttrClusterLaunch)")
    circuit = packaged_circuit(f"superdense_uniform_d{distance}_p1e-3")
    decoder = ldpc.Vibe(circuit, backend="cuda", method="sector_passing", memory_budget=1 << 30)
    plan = decoder.explain(1)
    assert plan["path_capacity"]["task_threads"] == plan["cooperative_threads"] == threads
    shots = circuit.compile_detector_sampler(seed=1).sample(64).astype(np.uint8)
    decoder.decode(shots[np.flatnonzero(shots.any(axis=1))[0]])
    assert decoder.counters["execution"]["path_capacity"]["task_threads"] == threads


def test_a_sector_call_states_its_largest_launch():
    gpu = sector(stop_at_first_valid_path=False)
    gpu.batch_decode_correction(all_syndromes()[:1])
    one = gpu.counters["execution"]["path_capacity"]
    assert set(one) == KEYS and one["unit"] == "device tasks"
    assert (one["paths"], one["requested"], one["rounds"]) == (4, 4, 1)
    shots = np.tile(all_syndromes(), (256, 1))
    gpu.batch_decode_correction(shots)
    many = gpu.counters["execution"]["path_capacity"]
    launch = min(len(shots), gpu._native.options["chunk_shots"])
    assert (many["paths"], many["requested"]) == (4, 4 * launch)
    # More tasks than the device holds at once run in rounds; the path count stays.
    assert many["rounds"] == rounds(many) and (many["rounds"] > 1) == (many["requested"] > many["available"])
    assert gpu.counters["paths_started"] == 4 * len(shots)


def test_an_ordered_prefix_call_runs_a_shots_paths_in_turn():
    gpu = sector(stop_at_first_valid_path=True)
    # The configuration record is the concurrent form's, whatever executor a call takes.
    assert gpu._native.path_capacity["rounds"] == 1
    gpu.batch_decode_correction(np.tile(all_syndromes(), (256, 1)))
    if not gpu.counters["execution"]["ordered_prefix"]:
        pytest.skip("this device holds the whole launch at once")
    assert gpu.counters["execution"]["path_capacity"] == {
        "paths": 4, "requested": 4, "available": 1, "rounds": 4, "unit": "device tasks",
        "task_threads": gpu._native.options["cooperative_threads"]}


@pytest.mark.parametrize("prefix", [True, False])
def test_a_sector_call_runs_as_explain_prices_it(prefix):
    """A first-valid launch whose every (shot, path) task the chunk holds runs its paths at once, and a launch that runs
    every path may spread each over 128 threads."""
    gpu = SectorDecoder(four_detector_model([0, 1, 0, 1]), backend="cuda", ensemble_size=3, interface_rule="minsum",
                        stop_at_first_valid_path=prefix, chunk_shots=32, cooperative_threads=32)
    for shots in (0, 1, 2, 31, 32, 33, 63, 64, 65):
        plan, launch = gpu.explain(shots), min(shots, 32) or 32  # an empty call describes a full chunk
        assert plan["ordered_prefix"] == (prefix and launch * 3 > 32)
        assert plan["tasks_per_shot"] == (1 if plan["ordered_prefix"] else 3)
        assert plan["cooperative_threads"] in ((32,) if plan["ordered_prefix"] else (32, 128))
        assert (plan["shots"], plan["full_chunks"], plan["tail_shots"], plan["tail_tasks"]) == (
            shots, shots // 32, shots % 32, shots % 32 * plan["tasks_per_shot"])
        for batch in (gpu.batch_decode_correction, gpu.batch_decode):
            batch(np.resize(all_syndromes(), (shots, 4)))
            ran = gpu.counters["execution"]
            assert {key: ran[key] for key in ("shots", "ordered_prefix", "tasks_per_shot", "cooperative_threads")} == {
                key: plan[key] for key in ("shots", "ordered_prefix", "tasks_per_shot", "cooperative_threads")}


@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("precision,frac", [("f32", None), ("i8", 2), ("i16", 6)])
@pytest.mark.parametrize("prefix,graphs", [(True, True), (False, False), (False, True)])
def test_a_task_of_several_warps_gives_the_rows_of_one(width, precision, frac, prefix, graphs):
    m = four_detector_model([0, 1, 0, 1])
    recipe = dict(ensemble_size=4, passes=5, iterations_per_pass=[1, 2, 1, 1, 1], interface_rule="minsum",
                  stop_at_first_valid_path=prefix, precision=precision, fractional_bits=frac)
    cuda = dict(backend="cuda", node_lane_mode="force", chunk_shots=7, use_cuda_graph=graphs)
    baseline = SectorDecoder(m, **recipe, **cuda, cooperative_threads=32)
    candidate = SectorDecoder(m, **recipe, **cuda, cooperative_threads=width)
    scalar = SectorDecoder(m, **recipe, backend="scalar", _cuda_twin=True)  # the CUDA owner's CPU twin
    restored = SectorDecoder(m, **candidate.explain()["options"])
    assert restored.explain()["options"] == candidate.explain()["options"]
    assert candidate.explain()["options"]["cooperative_threads"] == width
    assert f"cuda_task{width}" in candidate.kernel_name
    for shots in (0, 1, 7, 16, 33, 7):
        targets = np.resize(all_syndromes(), (shots, 4))[::-1].copy()
        for method in ("batch_decode_correction", "batch_decode"):
            expected, ordinary, actual = (rows_and_routes(getattr(decoder, method)(targets, details=True))
                                          for decoder in (scalar, baseline, candidate))
            for one, other, got in zip(expected, ordinary, actual, strict=True):
                np.testing.assert_array_equal(got, one)
                np.testing.assert_array_equal(got, other)
            for key in ("route", "valid", "cost", "path", "cycle", "sector_repairs", "paths_started"):
                assert candidate.last_result[key] == baseline.last_result[key], key
        # Where the device holds a call's (shot, path) tasks at 512 threads, a 128-thread owner over homogeneous local
        # state runs them so, up to two rounds of them, unless the launch runs its paths in order.
        plan = candidate.explain(shots)
        capacity = plan["path_capacity"]
        batch_one = (width == 128 and not plan["ordered_prefix"] and capacity["task_threads"] == 512
                     and max(shots, 1) * 4 <= 2 * capacity["available"])
        assert plan["cooperative_threads"] == (512 if batch_one else width)


@pytest.mark.parametrize("family", ["EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder"])
def test_the_ensemble_lanes_state_their_records(family):
    n, members = 24, 16
    H = np.zeros((n, n), np.uint8)
    for check in range(n):
        H[check, check] = H[check, (check + 1) % n] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decoder = decoder_named(family)(H, backend="cuda", precision="f32", channel_probs=[.05] * n,
                                        max_iterations=8, ensemble_size=members)
        single = decoder_named(family)(H, backend="cuda", precision="f32", channel_probs=[.05] * n,
                                       max_iterations=8, ensemble_size=1)
    record = decoder._path_capacity
    assert set(record) == KEYS and record["unit"] == "device tasks"
    assert record["paths"] == record["requested"] == members and record["rounds"] == rounds(record)
    one = decoder.execution_record(1, False)["path_capacity"]
    assert (one["paths"], one["requested"], one["rounds"]) == (members, members, 1)
    full = decoder.execution_record(8192, False)
    many, fields = full["path_capacity"], full["fields"]
    assert many["paths"] == members and many["requested"] % members == 0 and many["requested"] > members
    assert many["rounds"] == rounds(many)
    if fields["head.route"] == "independent-members" and int(fields["head.blocks"]) > int(
            fields["ensemble_plan.member_slots"]):
        # The member loop above capacity: the launch's tasks against the resident member CTAs.
        assert many["requested"] == int(fields["head.blocks"])
        assert many["available"] == int(fields["ensemble_plan.member_slots"]) and many["rounds"] > 1
    # One member runs the direct owner, which holds its task.
    assert single._path_capacity == {"paths": 1, "requested": 1, "available": single._path_capacity["available"],
                                     "rounds": 1, "unit": "device tasks",
                                     "task_threads": single._path_capacity["task_threads"]}
    assert single._path_capacity["task_threads"] > 0 and record["task_threads"] > 0
    assert single.execution_record(64, False)["path_capacity"]["rounds"] == 1
