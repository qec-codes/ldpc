"""Native sector trajectories and resident sector/window composition."""


import numpy as np
import pytest

import ldpc
from ldpc.sector import SECTOR_ROUTES, SectorModel
from ldpc.window import SlidingWindowDecoder
from _circuits import circuit as packaged_circuit, surface_circuit
from _helpers import (
    all_syndromes, mixed_paths, rows_and_flags, rows_and_routes, rows_and_status, sector_cuda_owner, SectorDecoder)

stim = pytest.importorskip("stim")

# A CPU expectation of the CUDA owner is its CPU twin (`_cuda_twin=True`): the CUDA owner's repair rules, without the
# CPU's first-stage repair and without a joint repair. A CUDA decoder that has the joint repair has the CPU's rules.


@pytest.fixture(scope="module", autouse=True)
def require_cuda_device():
    sector_cuda_owner(model(), interface_rule="minsum")


def model():
    return SectorModel.from_dem(stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D1\nerror(0.03) D0 D1\n"
        "error(0.07) D2\nerror(0.15) D3 L0\nerror(0.04) D2 D3\n"
        "error(0.02) D0 D2\nerror(0.03) D1 D3\nerror(0.8) L0\n"
        "error(1) D2\nerror(0) D3"), partition=[0, 1, 0, 1])


@pytest.mark.parametrize("first_valid", [False, True])  # every path's repair, then the rows
@pytest.mark.parametrize("repair", ["lsd", "osd"])
@pytest.mark.parametrize("interface", ["minsum"])
def test_sector_cuda_mixed_paths_preserve_numerics_and_payload(repair, first_valid, interface):
    m = model()
    alpha = .75
    recipe = dict(precision=["f32", "i8", "i16"],
                  fractional_bits=[0, 2, 6],
                  min_sum_normalization=[alpha, .5, .625])
    options = dict(mixed_paths(m), interface_rule=interface,
                   repair=repair, stop_at_first_valid_path=first_valid, **recipe)
    cpu = SectorDecoder(m, backend="scalar", _cuda_twin=True, **options)
    gpu = SectorDecoder(m, backend="cuda", chunk_shots=3, use_cuda_graph=True,
                        node_lane_mode="force", cooperative_threads=128, **options)
    assert isinstance(gpu._native, ldpc._core._SectorDecoderCuda)
    assert gpu.precision == "f32"
    assert gpu.explain()["options"]["interface_rule"] == interface
    for key, value in recipe.items():
        assert gpu.explain()["options"][key] == value
        assert gpu.explain()["numerical_policy"][key] == value
    gpu.explain()["options"]["min_sum_normalization"][0] = 0
    assert gpu.explain()["options"]["min_sum_normalization"][0] == alpha
    for path in range(3):
        assert gpu.pass_plan(path) == cpu.pass_plan(path)
    h = np.zeros((m.detector_count, m.parent_count), dtype=np.uint8)
    logical = np.zeros((m.observable_count, m.parent_count), dtype=np.uint8)
    for column, parent in enumerate(m.parents):
        h[list(parent.detectors), column] = 1
        logical[list(parent.observables), column] = 1
    retained = []
    for rows in (all_syndromes()[:1], all_syndromes()[:7], all_syndromes()[6::-1].copy(), all_syndromes()[:0], all_syndromes()[:7]):
        correction, routes = gpu.batch_decode_correction(rows, details=True)
        routes = routes.route
        expected, cpu_routes = cpu.batch_decode_correction(rows, num_threads=1, details=True)
        cpu_routes = cpu_routes.route
        np.testing.assert_array_equal(correction, expected)
        np.testing.assert_array_equal(routes, cpu_routes)
        good = routes != 5
        np.testing.assert_array_equal(correction[good] @ h.T % 2, rows[good])
        for a, b in zip(rows_and_routes(gpu.batch_decode(rows, details=True)), rows_and_routes(cpu.batch_decode(rows, details=True)), strict=True):
            np.testing.assert_array_equal(a, b)
        assert gpu.counters["sector_repairs"] == cpu.counters["sector_repairs"]
        np.testing.assert_array_equal(gpu.batch_decode(rows)[good],
                                      correction[good] @ logical.T % 2)
        retained.append((correction, correction.copy()))
    for row in all_syndromes()[[1, 6, 15]]:
        np.testing.assert_array_equal(gpu.decode_correction(row), cpu.decode_correction(row))
        for key in ("route", "valid", "cost", "path", "cycle"):
            assert gpu.last_result[key] == cpu.last_result[key]
    assert gpu.counters["graph_launches"] > 0
    del gpu
    for actual, expected in retained:
        np.testing.assert_array_equal(actual, expected)


def test_sector_cuda_writes_certain_columns_from_every_row_offset():
    """A correction's row holds a one in every column of probability 1, written eight bytes at a time ahead of the set
    parents. Rows of 61 columns start on every byte of a word."""
    pairs = [(a,) for a in range(12)] + [(a, b) for a in range(12) for b in range(a + 1, 12)][:49]
    m = SectorModel.from_dem(stim.DetectorErrorModel("\n".join(
        f"error({1 if k % 4 == 3 else .02 + .01 * (k % 5)}) " + " ".join(f"D{d}" for d in pair) for k, pair in enumerate(pairs))),
        partition=[d % 2 for d in range(12)])
    assert m.parent_count == 61 and m.census["fixed_one_parents"] == 15
    rows = np.random.default_rng(61).integers(0, 2, (40, 12), dtype=np.uint8)
    cpu, gpu = (SectorDecoder(m, backend=backend, ensemble_size=2, interface_rule="minsum", **twin)
                for backend, twin in (("scalar", {"_cuda_twin": True}), ("cuda", {})))
    corrections = gpu.batch_decode_correction(rows)
    assert corrections[:, 3::4].all()
    np.testing.assert_array_equal(corrections, cpu.batch_decode_correction(rows))
    np.testing.assert_array_equal(np.stack([gpu.decode_correction(row) for row in rows]), corrections)


@pytest.mark.parametrize("width", [None, 2, 3])
def test_sector_cuda_default_layering_matches_explicit_true(width):
    m = model()
    options = dict(backend="cuda", ensemble_size=2, passes=3, iterations_per_pass=[2, 3, 1],
                   interface_rule="minsum", chunk_shots=3, use_cuda_graph=True)
    def construct(**changes):
        if width is None:
            return SectorDecoder(m, **options, **changes)
        return SlidingWindowDecoder._from_sector(m, [0, 0, 1, 1], window=width,
                                                 rounds=3, **options, **changes)
    inferred, explicit, off = construct(), construct(layered=True), construct(layered=False)
    for decoder, expected in ((inferred, True), (explicit, True), (off, False)):
        owners = (decoder,) if width is None else decoder._inners
        assert owners and all(owner.explain()["options"]["layered"] is expected for owner in owners)
    for targets in (all_syndromes()[:5], all_syndromes()[4::-1].copy(), all_syndromes()[:1]):
        for method in ("batch_decode_correction", "batch_decode"):
            for actual, expected in zip(rows_and_status(getattr(inferred, method)(targets, details=True)),
                                        rows_and_status(getattr(explicit, method)(targets, details=True)), strict=True):
                np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("repair", ["lsd", "osd"])
@pytest.mark.parametrize("precision,fraction,axis", [("i8", 2, "horizontal"), ("i16", 6, "vertical")])
def test_sector_cuda_repair_workspace_budget(repair, precision, fraction, axis):
    m = model()
    options = dict(layered=False, interface_rule="minsum", repair=repair, precision=precision,
                   fractional_bits=fraction, axes=axis, ensemble_size=3, passes=5,
                   iterations_per_pass=[2, 3, 2, 2, 1], stop_at_first_valid_path=False)
    cpu = SectorDecoder(m, backend="scalar", _cuda_twin=True, **options)
    full = SectorDecoder(m, backend="cuda", chunk_shots=7, **options)
    # Omitted, the device's budget: a quarter of the card, never below 512 MiB.
    assert full.explain()["options"]["repair_workspace_budget_bytes"] >= 512 * 1024**2
    slot_bytes = full.counters["repair_worker_slot_bytes"]
    budget = 2 * max(slot_bytes) + 4
    small = SectorDecoder(m, backend="cuda", chunk_shots=7,
                          repair_workspace_budget_bytes=budget, **options)
    assert small.explain()["options"]["repair_workspace_budget_bytes"] == budget
    assert min(small.counters["repair_worker_slot_limits"]) == 2
    for indices in (list(range(16)), [15, 0, 9], list(range(15, -1, -1))):
        targets = all_syndromes()[indices]
        for method in ("batch_decode_correction", "batch_decode"):
            expected = rows_and_routes(getattr(cpu, method)(targets, details=True))
            for decoder in (full, small):
                for actual, reference in zip(rows_and_routes(getattr(decoder, method)(targets, details=True)), expected):
                    np.testing.assert_array_equal(actual, reference)
    full_scratch = sum(full.counters["repair_workspace_bytes"])
    small_scratch = sum(small.counters["repair_workspace_bytes"])
    assert small_scratch < full_scratch
    assert full._native.device_owned_bytes - small._native.device_owned_bytes == full_scratch - small_scratch
    before = (small.workspace_bytes, small.counters["graph_captures"])
    small.batch_decode_correction(all_syndromes()[::-1].copy())
    assert before == (small.workspace_bytes, small.counters["graph_captures"])


def test_sector_cuda_repair_workspace_budget_refusals_and_disabled_owner():
    m = model()
    for value in (-1, 1 << 100, "bad"):
        with pytest.raises(TypeError, match="repair_workspace_budget_bytes"):
            ldpc._core._SectorDecoderCuda._validate(
                m._native, interface_rule="minsum", repair_workspace_budget_bytes=value)
    with pytest.raises(ValueError, match="repair_workspace_budget_bytes must be positive"):
        ldpc._core._SectorDecoderCuda._validate(
            m._native, interface_rule="minsum", repair_workspace_budget_bytes=0)
    with pytest.raises(ValueError, match="repair_workspace_budget_bytes cannot fit"):
        SectorDecoder(m, backend="cuda", interface_rule="minsum", repair_workspace_budget_bytes=1)
    disabled = SectorDecoder(m, backend="cuda", interface_rule="minsum", repair=None,
                             repair_workspace_budget_bytes=1)
    disabled.batch_decode_correction(all_syndromes())
    assert disabled.explain()["options"]["repair_workspace_budget_bytes"] == 1
    for name in ("repair_worker_slot_limits", "repair_worker_slot_bytes", "repair_workspace_bytes"):
        assert tuple(disabled.counters[name]) == (0, 0)


@pytest.mark.parametrize("cooperative_threads", [32, 64, 128])
@pytest.mark.parametrize("interface", ["minsum", "exact"])
@pytest.mark.parametrize("repair", [None, "lsd", "osd"])
def test_sector_cuda_matches_cpu_and_replays(interface, repair, cooperative_threads):
    m = model()
    options = dict(layered=False, ensemble_size=3, passes=5, iterations_per_pass=[3, 5, 3, 4, 3], repair=repair, interface_rule=interface,
                   _min_feedback_visits=1, stop_at_first_valid=True)
    cpu = SectorDecoder(m, backend="scalar", _force_lane_width=1, _cuda_twin=True, **options)
    gpu = SectorDecoder(m, backend="cuda", chunk_shots=5, use_cuda_graph=True,
                        cooperative_threads=cooperative_threads, **options)
    assert gpu.explain()["options"]["backend"] == "cuda"
    assert gpu.explain()["options"]["chunk_shots"] == 5
    assert gpu.explain()["options"]["cooperative_threads"] == cooperative_threads
    assert 0 < gpu.counters["active_warps_per_sm"] <= gpu.counters["max_warps_per_sm"]
    assert gpu.pass_plan() == cpu.pass_plan()
    for path in range(3):
        for sector in (0, 1):
            np.testing.assert_array_equal(gpu.path_order(path, sector), cpu.path_order(path, sector))
    for count in (1, 16, 3, 0, 16):
        s = all_syndromes()[:count]
        for method in ("batch_decode_correction", "batch_decode"):
            actual, routes = getattr(gpu, method)(s, details=True)
            routes = routes.route
            expected, cpu_routes = getattr(cpu, method)(s, details=True)
            cpu_routes = cpu_routes.route
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(routes, cpu_routes)
            assert gpu.counters["sector_repairs"] == cpu.counters["sector_repairs"]
            assert gpu.counters["shots"] == count
    before = gpu.workspace_bytes
    gpu.batch_decode_correction(all_syndromes()[:1])
    assert gpu.workspace_bytes == before
    assert gpu.counters["graph_launches"] > gpu.counters["graph_captures"]
    for s in all_syndromes():
        np.testing.assert_array_equal(gpu.decode_correction(s), cpu.decode_correction(s))
        for key in ("route", "valid", "cost", "path", "cycle"):
            assert gpu.last_result[key] == cpu.last_result[key]


@pytest.mark.parametrize("first_path", [False, True])
@pytest.mark.parametrize("cooperative_threads", [32, 128])
@pytest.mark.parametrize("interface", ["minsum", "exact"])
@pytest.mark.parametrize("repair", ["lsd", "osd"])
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_sector_cuda_repairs_like_the_cpu_under_either_selection(first_path, cooperative_threads,
                                                                  interface, repair, precision):
    # Short paths leave most shots unproved. Under cost selection the device
    # runs every path and every path's repair at once; under first-valid
    # selection the rows repair a shot no path proved. Both backends publish
    # the same corrections, routes, selected candidate and solve count.
    m = model()
    options = dict(layered=False, ensemble_size=3, passes=2, iterations_per_pass=[1, 1], repair=repair, interface_rule=interface, stop_at_first_valid=True,
                   stop_at_first_valid_path=first_path, precision=precision)
    # Two parallel visits have no consuming checkpoint to stop early at.
    for backend in ("scalar", "cuda"):
        with pytest.raises(ValueError, match="stop_at_first_valid has no effect in the no-exchange mode"):
            SectorDecoder._validate_preparation(m, backend=backend, **options)
    options["stop_at_first_valid"] = False
    cpu = SectorDecoder(m, backend="scalar", **({} if precision == "f64" else {"_force_lane_width": 1}),
                        _cuda_twin=True, **options)
    gpu = SectorDecoder(m, backend="cuda", chunk_shots=5, use_cuda_graph=True,
                        cooperative_threads=cooperative_threads, **options)
    assert gpu.explain()["repair"] == ("rows: both, secs" if first_path else "every_path")
    repaired = 0
    for count in (1, 16, 3, 0, 16):
        s = all_syndromes()[:count]
        for method in ("batch_decode_correction", "batch_decode"):
            actual, routes = getattr(gpu, method)(s, details=True)
            routes = routes.route
            expected, cpu_routes = getattr(cpu, method)(s, num_threads=1, details=True)
            cpu_routes = cpu_routes.route
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(routes, cpu_routes)
            assert gpu.counters["sector_repairs"] == cpu.counters["sector_repairs"]
            if not first_path:
                assert gpu.counters["paths_started"] == 3 * count
                # The record says what ran: every path of every shot.
                assert gpu.counters["ordered_prefix"] is False
                assert gpu.counters["execution"]["ordered_prefix"] is False
                assert gpu.counters["execution"]["tasks_per_shot"] == 3
        repaired += cpu.counters["sector_repairs"]
    assert repaired > 0
    for s in all_syndromes():
        np.testing.assert_array_equal(gpu.decode_correction(s), cpu.decode_correction(s))
        for key in ("route", "valid", "cost", "path", "cycle"):
            assert gpu.last_result[key] == cpu.last_result[key]


@pytest.mark.parametrize("first_path", [False, True])
@pytest.mark.parametrize("cooperative_threads", [32, 64, 128])
def test_sector_cuda_prefix_work_is_real(first_path, cooperative_threads):
    m = model()
    opts = dict(layered=False, ensemble_size=4, passes=5, iterations_per_pass=[3, 4, 2, 3, 2], interface_rule="minsum",
                stop_at_first_valid_path=first_path, stop_at_first_valid=True,
                _min_feedback_visits=2)
    gpu = SectorDecoder(m, backend="cuda", chunk_shots=5,
                        cooperative_threads=cooperative_threads, **opts)
    cpu = SectorDecoder(m, backend="scalar", _force_lane_width=1, _cuda_twin=True, **opts)
    saw_skip = False
    for indices in ([0], range(16), range(15, -1, -1), [15, 0, 9], range(16)):
        s = all_syndromes()[list(indices)]
        expected_started = 0
        for shot, row in enumerate(s):
            cpu.decode_correction(row, num_threads=1)  # the sequential prefix; a path team starts paths concurrently
            # A chunk of one shot's four paths fits the five-shot chunk's frames
            # and runs them all at once; larger chunks keep the ordered prefix.
            launch = 5 if shot < len(s) // 5 * 5 else len(s) % 5
            ordered = first_path and launch * 4 > 5
            expected_started += max(1, cpu.counters["paths_started"]) if ordered else 4
        actual, routes = gpu.batch_decode_correction(s, details=True)
        routes = routes.route
        expected, expected_routes = cpu.batch_decode_correction(s, details=True)
        expected_routes = expected_routes.route
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(routes, expected_routes)
        # The record names the path order of the call's first launch.
        assert gpu.counters["ordered_prefix"] == (first_path and min(len(s), 5) * 4 > 5)
        assert gpu.counters["paths_started"] == expected_started
        assert gpu.counters["paths_skipped"] == len(s) * 4 - expected_started
        saw_skip |= expected_started < len(s) * 4
    assert saw_skip == first_path


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("repair", [None, "lsd", "osd"])
@pytest.mark.parametrize("first_path", [False, True])
def test_sector_cuda_streamed_chunks_preserve_results_and_bound_storage(graphs, repair, first_path):
    m = model()
    options = dict(layered=False, ensemble_size=4, passes=5, iterations_per_pass=[3, 4, 2, 3, 2], repair=repair, interface_rule="minsum", stop_at_first_valid_path=first_path,
                   stop_at_first_valid=True, _min_feedback_visits=2, node_lane_mode="force")
    ordinary = SectorDecoder(m, backend="cuda", chunk_shots=5,
                             use_cuda_graph=graphs, collect_statistics=True, **options)
    streamed = SectorDecoder(m, backend="cuda", chunk_shots=5,
                             use_cuda_graph=graphs, stream_chunks=True, collect_statistics=True, **options)
    cpu = SectorDecoder(m, backend="scalar", _force_lane_width=1, _cuda_twin=True,
                        **{k: v for k, v in options.items() if k != "node_lane_mode"})
    assert ordinary.explain()["options"]["stream_chunks"] is False
    assert streamed.explain()["options"]["stream_chunks"] is True
    work_fields = ("shots", "unresolved", "sector_repairs", "paths_started",
                   "paths_skipped", "node_wave_tiles", "node_wave_rows", "ordered_prefix")
    retained = None
    peak_bytes = 0
    # First reach the chunk cap without streaming, then allocate slot two at
    # the same compute capacity. Alternate output layouts and revisit tails.
    for count in (0, 1, 5, 6, 10, 11, 16, 3, 16):
        syndromes = all_syndromes()[::-1][:count].copy()
        for method in ("batch_decode_correction", "batch_decode"):
            actual = rows_and_routes(getattr(streamed, method)(syndromes, details=True))
            expected = rows_and_routes(getattr(ordinary, method)(syndromes, details=True))
            cpu_expected = rows_and_routes(getattr(cpu, method)(syndromes, details=True))
            for produced, reference, oracle in zip(actual, expected, cpu_expected, strict=True):
                np.testing.assert_array_equal(produced, reference)
                np.testing.assert_array_equal(produced, oracle)
            # A one-shot tail's four paths fit the five-shot chunk's frames and
            # run at once, a path stopping once a lower one proved, so its
            # node-wave work is scheduling's and can differ between the two.
            concurrent_tail = first_path and 0 < count % 5 and count % 5 * 4 <= 5
            same = lambda k: not (concurrent_tail and k.startswith("node_wave"))
            assert {k: v for k, v in streamed.last_result.items() if same(k)} == {
                k: v for k, v in ordinary.last_result.items() if same(k)}
            assert {k:streamed.counters[k] for k in work_fields if same(k)} == {
                k:ordinary.counters[k] for k in work_fields if same(k)}
            if count == 5:
                assert streamed.workspace_bytes == ordinary.workspace_bytes
            if count >= 6:
                # Only another input/result transport slot is retained. The
                # device increment equals one pinned slot.
                pinned = ordinary._native.pinned_workspace_bytes
                assert streamed._native.pinned_workspace_bytes == 2 * pinned
                assert (streamed._native.device_workspace_bytes -
                        ordinary._native.device_workspace_bytes) == pinned
                if peak_bytes:
                    assert streamed.workspace_bytes == peak_bytes
                peak_bytes = streamed.workspace_bytes
            if retained is None and count == 16:
                retained = tuple(a.copy() for a in actual), actual
    with pytest.raises(ValueError, match="binary"):
        streamed.batch_decode_correction(np.full((11, 4), 2, dtype=np.uint8))
    np.testing.assert_array_equal(streamed.decode_correction(all_syndromes()[0]), ordinary.decode_correction(all_syndromes()[0]))
    assert streamed.workspace_bytes == peak_bytes
    for snapshot, output in zip(*retained, strict=True):
        np.testing.assert_array_equal(output, snapshot)


@pytest.mark.parametrize("width", [2, 3])
@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("precision,axis", [("f32", "horizontal"), ("i8", "horizontal"),
                                          ("i16", "vertical"), ("f64", "vertical")])
def test_sector_cuda_window_matches_cpu_and_preserves_full_identity(width, graphs, precision, axis):
    m = model()
    options = dict(layered=False, ensemble_size=3, passes=5, iterations_per_pass=[3, 5, 3, 4, 3], interface_rule="minsum",
                   precision=precision, axes=axis)
    # An empty last round makes width=2 a partial-window composition while
    # preserving sufficient overlap for the time-spanning parent columns.
    cpu = SlidingWindowDecoder._from_sector(m, [0, 0, 1, 1], window=width,
                                           rounds=3, backend="scalar", _cuda_twin=True, **options)
    gpu = SlidingWindowDecoder._from_sector(m, [0, 0, 1, 1], window=width,
                                           rounds=3, backend="cuda", chunk_shots=3,
                                           use_cuda_graph=graphs, **options)
    assert gpu.backend == "cuda"
    assert gpu.chunk_shots == 3
    for count in (1, 16, 0, 7, 16):
        s = all_syndromes()[:count]
        for method in ("batch_decode_correction", "batch_decode"):
            actual, good = getattr(gpu, method)(s, details=True)
            good = good.converged
            expected, cpu_good = getattr(cpu, method)(s, details=True)
            cpu_good = cpu_good.converged
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(good, cpu_good)
        if width == 3:
            direct = SectorDecoder(m, backend="cuda", **options)
            expected, routes = direct.batch_decode_correction(s, details=True)
            routes = routes.route
            actual, good = gpu.batch_decode_correction(s, details=True)
            good = good.converged
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(good, routes != 5)
    before = gpu.workspace_bytes
    gpu.batch_decode_correction(all_syndromes()[:1])
    assert gpu.workspace_bytes == before


def test_sector_cuda_seeded_window_commits_like_the_cpu_after_any_earlier_call():
    # Three parents carry a prior above one half. A window whose shifted target is zero seeds the zero correction,
    # no path's BP proves it, and the proof sector's repair solves to the zero group correction, whose canonical
    # lift sets a0 and a1. The seed is a whole-syndrome candidate: it outranks that repair and has no price, whatever
    # an earlier call priced in the same slot. Window 0 commits a0 and leaves a1 to the next window, so a displaced
    # seed shows in its logical delta.
    llrs = np.array([-5.0, -6.0, -3.0, 1.0, 4.0, 20.0, 2.0])  # a0, a1, b, c, d, e, f
    targets = ("D0 D5 L0", "D1 D5 L0", "D2 D4", "D2 D3 D5 D6", "D3 D4", "D0 D6", "D7")
    m = SectorModel._from_dem(stim.DetectorErrorModel("\n".join(
        f"error({q!r}) {t}" for q, t in zip((1 / (1 + np.exp(llrs))).tolist(), targets))),
        partition=[1, 1, 0, 0, 0, 0, 0, 0], merge_duplicate_mechanisms=False)
    rounds = [0, 1, 1, 1, 1, 1, 1, 2]
    options = dict(window=2, ensemble_size=2, passes=3, iterations_per_pass=[1, 1, 1], interface_rule="minsum",
                   min_sum_clamp=0.001, proof="logical_sector", repair="osd",
                   stop_at_first_valid_path=False, layered=False)

    def shot(x):  # the five X detectors of round 1; the Z rows are zero and the last round's detector is set
        return np.array([[0, 0, *x, 1]], dtype=np.uint8)

    def commits(decoder, row, **keywords):
        deltas = []
        with decoder.start_stream(1, publish_corrections=False, **keywords) as session:
            while True:
                while session.decode_ready():
                    deltas.append(session.pop_committed()["logical_delta"].ravel().tolist())
                if session.next_round is None:
                    break
                session.push_round(session.next_round, np.ascontiguousarray(row[:, session.next_rows]))
            session.finish()
        return deltas

    zero = shot([0, 0, 0, 0, 0])
    cpu = SlidingWindowDecoder._from_sector(m, rounds, backend="scalar", precision="f32", _cuda_twin=True, **options)
    expected = commits(cpu, zero, num_threads=1)
    assert expected[0] == [0]
    # The earlier shots' repairs price above and below zero.
    for earlier in ((), ([1, 1, 0, 1, 1],), ([0, 1, 1, 1, 1],)):
        gpu = SlidingWindowDecoder._from_sector(m, rounds, backend="cuda", **options)
        for x in earlier:
            commits(gpu, shot(x))
        assert commits(gpu, zero) == expected


def test_cuda_full_window_hands_its_inner_the_validated_words():
    # A full window's physical call checks the batch in its own words and hands
    # its sector inner those rows unscanned: uint8 and bool batches publish the
    # plain owner's rows, and a byte above 1 is the window's refusal, raised
    # before the inner starts (its last call stands).
    options = dict(layered=False, ensemble_size=3, passes=5, iterations_per_pass=[3, 5, 3, 4, 3], interface_rule="minsum")
    window = SlidingWindowDecoder._from_sector(model(), [0, 0, 1, 1], window=3, rounds=3,
                                              backend="cuda", **options)
    targets = all_syndromes()
    expected, routes = SectorDecoder(model(), backend="cuda", **options).batch_decode_correction(targets, details=True)
    routes = routes.route
    expected_ok = routes != 5
    witness = lambda: window._inners[0].counters["execution"]["shots"]
    assert window.backend == "cuda" and window.plan.full_window
    for batch in (targets, targets.astype(bool)):
        # The window publishes its corrections and flags through the record.
        bits, ok = rows_and_flags(window.batch_decode_correction(batch, details=True))
        assert window.counters["full_window_bypass"]
        np.testing.assert_array_equal(bits, expected)
        np.testing.assert_array_equal(ok, expected_ok)
    last = witness()
    bad = targets[:1].copy()
    bad[0, -1] = 2
    with pytest.raises(ValueError, match="syndrome entries must be binary"):
        window.batch_decode(bad)
    assert witness() == last


@pytest.mark.parametrize("options,pattern", [
    ({"llr_cap": 61}, "Exact requires llr_cap <= 60"),
    ({"local_update": "productsum", "interface_rule": "minsum"}, "unexpected keyword argument 'local_update'"),
    ({"_force_lane_width": 1, "interface_rule": "minsum"}, "CPU lane"),
    ({"node_lane_mode": "auto", "interface_rule": "minsum"}, "off.*force"),
    ({"path_refill": True, "interface_rule": "minsum"}, "path_refill is CPU only"),
])
def test_sector_cuda_unsupported_options_are_explicit(options, pattern):
    with pytest.raises((ValueError, RuntimeError), match=pattern):
        SectorDecoder(model(), backend="cuda", **options)


def test_sector_cuda_defaults_publish_satisfying_projected_rows():
    # The sector at its defaults: every claimed shot satisfies its syndrome, the logical rows are
    # the physical rows' projection, and both entry points claim the same shots.
    circuit = packaged_circuit("superdense_uniform_d3_p1e-3")
    m = SectorModel.from_circuit(circuit)
    shots = circuit.compile_detector_sampler(seed=7).sample(2048).astype(np.uint8)
    h = np.zeros((m.detector_count, m.parent_count), dtype=np.uint8)
    observables = np.zeros((m.observable_count, m.parent_count), dtype=np.uint8)
    for col, parent in enumerate(m.parents):
        h[list(parent.detectors), col] = 1
        observables[list(parent.observables), col] = 1
    owner = SectorDecoder(m, backend="cuda")
    physical, routes = rows_and_routes(owner.batch_decode_correction(shots, details=True))
    logical, logical_routes = rows_and_routes(owner.batch_decode(shots, details=True))
    claimed = routes != SECTOR_ROUTES.index("unresolved")
    np.testing.assert_array_equal(logical_routes, routes)
    np.testing.assert_array_equal(physical[claimed] @ h.T % 2, shots[claimed])
    np.testing.assert_array_equal(logical, physical @ observables.T % 2)
    assert claimed.mean() > 0.9


def test_sector_cuda_omitted_chunk_is_the_devices_and_decodes_like_a_fixed_one():
    # An omitted chunk resolves at construction to the largest the device
    # allowance admits, never below one resident wave (its floor), and reads
    # back resolved; an explicit chunk is kept. The chunk is execution only: the
    # same shots decode to the same bytes.
    m = model()
    options = dict(layered=False, ensemble_size=4, passes=2, iterations_per_pass=[1, 1], repair="lsd",
                   interface_rule="minsum", stop_at_first_valid_path=True)
    resolved = SectorDecoder(m, backend="cuda", **options)
    fixed = SectorDecoder(m, backend="cuda", chunk_shots=257, **options)
    chunk = resolved._native.options["chunk_shots"]
    assert resolved.explain()["options"]["chunk_shots"] == 0
    assert 256 <= chunk <= 65535 and fixed.explain()["options"]["chunk_shots"] == 257
    assert chunk >= resolved._native.automatic_chunk_record["floor"]
    s = np.resize(all_syndromes(), (chunk + 3, all_syndromes().shape[1]))
    for method in ("batch_decode_correction", "batch_decode"):
        actual, routes = getattr(resolved, method)(s, details=True)
        routes = routes.route
        expected, expected_routes = getattr(fixed, method)(s, details=True)
        expected_routes = expected_routes.route
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(routes, expected_routes)


@pytest.mark.parametrize("name, options", [
    ("superdense_uniform_d5_p3e-3", {}),  # two sectors, the logical in one: only the number format differs
    ("bb72_uniform_d6_p3e-3_x", {"stop_at_first_valid_path": False}),  # one sector
])
def test_sector_cuda_predicts_as_the_cpu_does_at_single_precision(name, options):
    circuit = packaged_circuit(name)
    shots = circuit.compile_detector_sampler(seed=3).sample(4096).astype(np.uint8)
    cpu = rows_and_flags(ldpc.Vibe(circuit, precision="f32", **options).batch_decode(shots, details=True))
    gpu = rows_and_flags(ldpc.Vibe(circuit, backend="cuda").batch_decode(shots, details=True))
    for want, got in zip(cpu, gpu):
        np.testing.assert_array_equal(got, want)


def test_sector_cuda_rejects_bad_input_and_recovers():
    decoder = SectorDecoder(model(), backend="cuda", interface_rule="minsum")
    with pytest.raises(ValueError, match="binary"):
        decoder.batch_decode_correction(np.array([[2, 0, 0, 0]], dtype=np.uint8))
    with pytest.raises(ValueError, match="width|shape"):
        decoder.batch_decode_correction(np.zeros((1, 3), dtype=np.uint8))
    actual = decoder.batch_decode_correction(all_syndromes())
    assert actual.shape == (16, model().parent_count)


@pytest.mark.parametrize("row_xors", [0, 1])
@pytest.mark.parametrize("interface", ["minsum", "exact"])
@pytest.mark.parametrize("repair", [None, "lsd", "osd"])
def test_sector_cuda_rewritten_sector_passing(row_xors, interface, repair):
    # Independent row-XOR and biclique blocks keep both operations active.
    rows = [(6, 7, 8, 9), (6, 7, 8, 9, 10), (0, 1, 2, 3), (0, 1, 2, 4),
            (0, 1, 2, 5), (0,), (1,), (2,), (6,), (7,), (8,), (9,)]
    lines = []
    for column in range(12):
        source = 0 if column == 11 else column
        detectors = [r for r, members in enumerate(rows) if source in members]
        detectors.append(12 + column % 3)
        targets = " ".join(f"D{d}" for d in detectors)
        lines.append(f"error({.02 + .013 * column:.4f}) {targets} L0")
    lines += ["error(1) D0 D14 L1", "error(0.8) L1"]
    dem = stim.DetectorErrorModel("\n".join(lines))
    prepared = SectorModel._from_dem(dem, partition=[0] * 12 + [1] * 3,
        decomposition="parent", max_bicliques=4, max_row_xors=row_xors,
        rewrite_candidate_budget=100000)
    census = prepared.census["sectors"][0]
    assert census["biclique_rewrites"] > 0
    assert census["row_xors"] == row_xors
    options = dict(ensemble_size=3, passes=6, iterations_per_pass=[2, 2, 2, 2, 2, 2], warm=True,
        layered=True, interface_rule=interface, repair=repair, stop_at_first_valid=False,
        stop_at_first_valid_path=False)
    # CUDA keeps float by default; its CPU twin names the same store.
    cpu = SectorDecoder(prepared, precision="f32", backend="scalar", _force_lane_width=1, _cuda_twin=True, **options)
    gpu = SectorDecoder(prepared, backend="cuda", node_lane_mode="force",
        cooperative_threads=32, chunk_shots=7, **options)
    syndromes = np.random.default_rng(8173).integers(0, 2, (37, 15), dtype=np.uint8)
    syndromes[0] = 0
    for count in (1, 37, 3, 37):
        for method in ("batch_decode_correction", "batch_decode"):
            expected, expected_routes = getattr(cpu, method)(syndromes[:count], details=True)
            expected_routes = expected_routes.route
            actual, actual_routes = getattr(gpu, method)(syndromes[:count], details=True)
            actual_routes = actual_routes.route
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual_routes, expected_routes)
            assert gpu.counters["sector_repairs"] == cpu.counters["sector_repairs"]
        for path in range(3):
            for sector in (0, 1):
                np.testing.assert_array_equal(gpu.path_order(path, sector),
                                              cpu.path_order(path, sector))


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("distance", [5, 9])
def test_a_lifted_correction_solves_its_syndrome_on_superdense_shots(distance, axis):
    circuit = packaged_circuit(f"superdense_uniform_d{distance}_p1e-3")
    syndromes = circuit.compile_detector_sampler(seed=distance).sample(1024).astype(np.uint8)
    compiled = SectorModel.from_circuit(circuit)
    h = np.zeros((compiled.detector_count, compiled.parent_count), dtype=np.float32)
    for column, parent in enumerate(compiled.parents):
        h[list(parent.detectors), column] = 1
    # A named chunk budget and repair workspace: the owner does not size from the memory the card has free.
    owner = SectorDecoder(compiled, backend="cuda", axes=axis, interface_rule="minsum", passes=3, iterations_per_pass=[3, 5, 2],
                          ensemble_size=8, repair="lsd", memory_budget=1 << 30, repair_workspace_budget_bytes=512 << 20)
    corrections, routes = rows_and_routes(owner.batch_decode_correction(syndromes, details=True))
    lifted = routes == SECTOR_ROUTES.index("lift")
    assert lifted.any()
    np.testing.assert_array_equal(corrections[lifted].astype(np.float32) @ h.T % 2, syndromes[lifted])
    for shot in np.flatnonzero(lifted)[:24]:
        np.testing.assert_array_equal(owner.decode_correction(syndromes[shot]), corrections[shot])


@pytest.mark.parametrize("precision", ["f32", "i16", "i8"])
@pytest.mark.parametrize("prefix", [False, True])
def test_vertical_force_cache_replay_and_actual_work(precision, prefix):
    # Vertical paths run the cached column waves whatever node_lane_mode says: Off
    # and Force equal the CPU, reserve the same frames, and only Force counts work.
    problem = model()
    options = dict(precision=precision, axes="vertical", ensemble_size=3, layered=True,
                   passes=5, iterations_per_pass=[3, 4, 2, 3, 2], interface_rule="minsum", repair=None,
                   stop_at_first_valid_path=prefix, local_check_interval=0)
    cuda = dict(backend="cuda", chunk_shots=5, use_cuda_graph=True, collect_statistics=True)
    SectorDecoder._validate_preparation(problem, node_lane_mode="force", **options, **cuda)
    cpu = SectorDecoder(problem, backend="scalar", _force_lane_width=1, **options)
    off = SectorDecoder(problem, node_lane_mode="off", **options, **cuda)
    cached = SectorDecoder(problem, node_lane_mode="force", **options, **cuda)
    work = ("vertical_tiles", "vertical_columns", "vertical_build_edges",
            "vertical_rescanned_rows", "vertical_rescanned_edges", "vertical_avoided_rescan_edges")
    peak = 0
    for count in (0, 1, 2, 5, 6, 16, 3, 16):
        targets = all_syndromes()[::-1][:count].copy()
        for method in ("batch_decode_correction", "batch_decode"):
            expected = rows_and_routes(getattr(cpu, method)(targets, details=True))
            for a, b, c in zip(rows_and_routes(getattr(off, method)(targets, details=True)), rows_and_routes(getattr(cached, method)(targets, details=True)), expected):
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(a, c)
            counters = cached.counters
            assert counters["node_wave_rows"] == counters["node_wave_tiles"] == 0
            assert counters["vertical_columns"] >= 2 * counters["vertical_tiles"]
            assert all(off.counters[key] == 0 for key in work)
            assert off.counters["vertical_workspace_bytes"] == counters["vertical_workspace_bytes"]
            if count:
                assert counters["vertical_build_edges"] > 0
                assert 0 < counters["vertical_workspace_bytes"] <= cached.workspace_bytes
                assert 0 < off.counters["vertical_workspace_bytes"] <= off.workspace_bytes
                if count >= 5:
                    if peak:
                        assert counters["vertical_workspace_bytes"] == peak
                    peak = counters["vertical_workspace_bytes"]


def test_vertical_off_reports_cached_column_waves():
    def layout(**options):
        owner = SectorDecoder(model(), backend="cuda", interface_rule="minsum", **options)
        return owner.explain(1)["wave_layout"]
    assert layout(axes="vertical") == "cached_column_waves"
    assert layout(axes="vertical", node_lane_mode="force") == "forced_node_waves"
    assert layout(node_lane_mode="off") == "warp_row_updates"
    # Mixed per-path axes under Off: warp rows on the horizontal sector, cached waves on the vertical.
    h = model().sector_matrix(0, rewritten=True), model().sector_matrix(1, rewritten=True)
    mixed = layout(_explicit_orders=[list(range(h[0].shape[0])), list(range(h[1].shape[1]))], _explicit_axes=[0, 1],
                   node_lane_mode="off")
    assert mixed == "warp_rows_and_cached_column_waves"
    assert layout(axes=["horizontal", "vertical"], node_lane_mode="off") == "warp_rows_and_cached_column_waves"
    assert layout(axes=["vertical"] * 2) == "cached_column_waves"


@pytest.mark.parametrize("first_path", [True, False])
def test_vertical_off_batch_one_takes_the_wide_launch_and_matches_the_cpu(first_path):
    # Several paths at one shot run at once on 128-thread tasks (the wide launch); on a
    # vertical Off owner that launch runs the cached column waves, one shot at a time.
    m = model()
    options = dict(axes="vertical", ensemble_size=3, passes=5, iterations_per_pass=[3, 4, 2, 3, 2], layered=True, interface_rule="minsum",
                   repair="lsd", stop_at_first_valid_path=first_path, local_check_interval=0)
    cpu = SectorDecoder(m, backend="scalar", _force_lane_width=1, _cuda_twin=True, **options)
    gpu = SectorDecoder(m, backend="cuda", **options)
    assert gpu.explain(1, entry_point="single")["cooperative_threads"] == 128
    for s in all_syndromes():
        np.testing.assert_array_equal(gpu.decode_correction(s), cpu.decode_correction(s))
        for key in ("route", "valid", "cost", "path", "cycle"):
            assert gpu.last_result[key] == cpu.last_result[key]


@pytest.mark.parametrize("precision,axis", [
    ("f32", "horizontal"), ("f64", "vertical"),
    ("i8", "vertical"), ("i16", "horizontal"),
])
def test_sector_statistics_only_changes_work_telemetry(precision, axis):
    from test_sector_window_ensembles import problem

    m, _, rows = problem()
    options = dict(precision=precision, axes=axis, ensemble_size=3, passes=3, iterations_per_pass=[1, 2, 1], layered=True,
                   interface_rule="minsum", repair=None, local_check_interval=0,
                   stop_at_first_valid_path=False)
    cuda = dict(backend="cuda", node_lane_mode="force", chunk_shots=3,
                stream_chunks=True, use_cuda_graph=True)
    off = SectorDecoder(m, **options, **cuda)  # Exercise the public default.
    on = SectorDecoder(m, **options, **cuda, collect_statistics=True)
    work = ("node_wave_tiles", "node_wave_rows", "vertical_tiles", "vertical_columns",
            "vertical_build_edges", "vertical_rescanned_rows", "vertical_rescanned_edges",
            "vertical_avoided_rescan_edges")
    for owner, enabled in ((off, False), (on, True)):
        assert owner.explain()["options"]["collect_statistics"] is enabled
        assert owner.counters["collect_statistics"] is enabled
        assert owner.counters["execution"]["collect_statistics"] is enabled
    targets = rows[[0, 1, 2, 3, 2]]
    np.testing.assert_array_equal(off.batch_decode_correction(targets), on.batch_decode_correction(targets))
    assert all(off.counters[key] == 0 for key in work) and any(on.counters[key] for key in work)
    assert off.counters["graph_launches"] > 0 and off.counters["graph_captures"] == on.counters["graph_captures"]


@pytest.mark.parametrize("growth", [
    dict(bits_per_step=3),
    dict(_candidate_tie_shift=-7),
])
def test_sector_cuda_lsd_growth_readback(growth):
    m = model()
    options = dict(layered=False, ensemble_size=3, passes=3, iterations_per_pass=[1, 2, 1], interface_rule="minsum",
                   stop_at_first_valid_path=False, **growth)
    cpu = SectorDecoder(m, backend="scalar", _force_lane_width=1, _cuda_twin=True, **options)
    gpu = SectorDecoder(m, backend="cuda", chunk_shots=5, use_cuda_graph=True, **options)
    assert {key: gpu.explain()["options"][key] for key in growth} == growth
    assert {key: cpu.explain()["options"][key] for key in growth} == growth


# With no lane or width keyword, a cohort (f32, f64, i16 or i8 local storage) with MinSum local updates and interface whose
# every path runs horizontal on both sectors runs node lanes over 128-thread tasks; anything else resolves exactly as an owner naming off/32 (or its own keywords) does,
# and a forced lane mode without a width takes the node-lane width.
R_B = dict(layered=False, ensemble_size=8, passes=3, iterations_per_pass=[3, 5, 2], repair="lsd", interface_rule="minsum")
LANES = ("node_lane_mode", "cooperative_threads")


def resolution(owner):
    return tuple(owner.explain()["options"][key] for key in LANES) + (owner.kernel_name,)


def lane_width(m):
    """The node-lane width an omitted keyword resolves to: 32 below 32 rows of the larger local sector, else 128."""
    return 32 if max(m.sector_matrix(s, rewritten=True).shape[0] for s in (0, 1)) < 32 else 128


@pytest.mark.parametrize("interface", ["minsum", "exact"])
@pytest.mark.parametrize("precision", ["f32", "f64", "i16", "i8"])
def test_sector_cuda_horizontal_minsum_defaults_to_node_lanes(precision, interface):
    circuit = packaged_circuit("superdense_uniform_d5_p1e-3")
    cases = [(SectorModel.from_circuit(circuit), dict(R_B, precision=precision, interface_rule=interface),
              circuit.compile_detector_sampler(seed=5).sample(4096).astype(np.uint8)),
             (model(), dict(ensemble_size=4, interface_rule=interface, precision=precision), all_syndromes())]
    for m, options, shots in cases:
        options.update(memory_budget=1 << 30, repair_workspace_budget_bytes=512 << 20)  # not the card's free memory
        default = SectorDecoder(m, backend="cuda", **options)
        explicit = SectorDecoder(m, backend="cuda", node_lane_mode="off",
                                 cooperative_threads=32, **options)
        assert (default.explain()["options"]["node_lane_mode"], default.explain()["options"]["cooperative_threads"]) == ("force", lane_width(m))
        assert (explicit.explain()['options']['node_lane_mode'], explicit.explain()['options']['cooperative_threads']) == ("off", 32)
        plan = default.explain(1)
        capacity = plan["path_capacity"]
        admitted = capacity["task_threads"]
        assert admitted == lane_width(m) or (precision != "f64" and admitted == 512)
        width = admitted if capacity["rounds"] <= 2 and not plan["ordered_prefix"] else lane_width(m)
        assert plan["cooperative_threads"] == width
        row = shots[np.flatnonzero(shots.any(axis=1))[0]]
        np.testing.assert_array_equal(default.decode_correction(row), explicit.decode_correction(row))
        for key in ("route", "valid", "cost", "path", "cycle"):
            assert default.last_result[key] == explicit.last_result[key]
        assert default.counters["execution"]["path_capacity"]["task_threads"] == width
        for method in ("batch_decode_correction", "batch_decode"):
            for actual, expected in zip(rows_and_routes(getattr(default, method)(shots, details=True)), rows_and_routes(getattr(explicit, method)(shots, details=True))):
                np.testing.assert_array_equal(actual, expected)


# Without node lanes and without a width, the larger local sector's rows pick the width: from 100 rows a horizontal
# float32 cohort on float local state runs 128 and an all-vertical one 64; below 100 rows, and for every other form,
# 32. An explicit width keeps its value, and every width publishes the same rows.
def test_sector_cuda_unlaned_default_width_follows_the_row_gate():
    def circuit(distance):
        return packaged_circuit(f"superdense_uniform_d{distance}_p1e-3")
    small, large = SectorModel.from_circuit(circuit(5)), SectorModel.from_circuit(circuit(7))
    assert max(small.sector_matrix(s, rewritten=True).shape[0] for s in (0, 1)) < 100 <= max(
        large.sector_matrix(s, rewritten=True).shape[0] for s in (0, 1))

    def width(m, **options):
        return SectorDecoder(m, backend="cuda", **dict(R_B, **options)).explain()["options"]["cooperative_threads"]
    assert width(small, node_lane_mode="off") == 32
    assert width(large, node_lane_mode="off") == 128
    assert (width(small, axes="vertical"), width(large, axes="vertical")) == (32, 64)
    assert width(large, node_lane_mode="off", cooperative_threads=32) == 32
    assert width(large, node_lane_mode="off", cooperative_threads=64) == 64
    # Forms no cell times at 128 without lanes keep 32 from 100 rows.
    assert width(large, node_lane_mode="off", axes=["horizontal"] * 6 + ["vertical"] * 2) == 32
    assert width(large, node_lane_mode="off", precision="i16") == 32
    assert width(large, node_lane_mode="off", precision="f64") == 32
    default = SectorDecoder(large, backend="cuda", node_lane_mode="off", **R_B)
    explicit = SectorDecoder(large, backend="cuda", node_lane_mode="off", cooperative_threads=32, **R_B)
    assert default.explain(1)["cooperative_threads"] == 128
    # An integer store with round-minimum history widens a small call to 128 threads too (its history entry).
    typed = SectorDecoder(large, backend="cuda", node_lane_mode="off", precision="i16", llr_history="round_minimum", **R_B)
    assert (typed.explain()["options"]["cooperative_threads"], typed.explain(1)["cooperative_threads"]) == (32, 128)
    shots = circuit(7).compile_detector_sampler(seed=7).sample(256).astype(np.uint8)
    bits = typed.batch_decode_correction(shots)
    for i in range(0, 256, 16):
        np.testing.assert_array_equal(typed.decode_correction(shots[i]), bits[i])
    for method in ("batch_decode_correction", "batch_decode"):
        for actual, expected in zip(rows_and_routes(getattr(default, method)(shots, details=True)), rows_and_routes(getattr(explicit, method)(shots, details=True))):
            np.testing.assert_array_equal(actual, expected)


# Per-path storage takes the same default, in the mixed-storage kernels, and decodes the warp route's bytes.
def test_sector_cuda_per_path_storage_defaults_to_node_lanes():
    options = dict(ensemble_size=2, interface_rule="minsum", precision=["f32", "i16"])
    default = SectorDecoder(model(), backend="cuda", **options)
    explicit = SectorDecoder(model(), backend="cuda", node_lane_mode="off", cooperative_threads=32, **options)
    assert (default.explain()["options"]["node_lane_mode"], default.explain()["options"]["cooperative_threads"]) == ("force", lane_width(model()))
    assert "mixed_storage" in default.kernel_name and default.kernel_name.endswith("node_waves")
    for actual, expected in zip(rows_and_routes(default.batch_decode_correction(all_syndromes(), details=True)), rows_and_routes(explicit.batch_decode_correction(all_syndromes(), details=True))):
        np.testing.assert_array_equal(actual, expected)


def test_sector_cuda_reads_a_row_or_block_of_any_form_once():
    """A row the binding checked, and a boolean or nested block, stage without a second scan and decode as
    the byte block does; bytes the binding did not check still meet the owner's own."""
    owner = SectorDecoder(model(), backend="cuda", ensemble_size=2, interface_rule="minsum")
    rows = all_syndromes()
    bits, routes = owner.batch_decode_correction(rows, details=True)
    routes = routes.route
    for form in (rows.astype(bool), rows.tolist()):
        for actual, expected in zip(rows_and_routes(owner.batch_decode_correction(form, details=True)), (bits, routes)):
            np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(owner.decode_correction(rows[3]), bits[3])
    with pytest.raises(ValueError, match="binary"):
        owner.decode_correction(np.full_like(rows[3], 2))
    with pytest.raises(ValueError, match="binary"):
        owner.batch_decode_correction(np.full_like(rows, 2))


# An omitted width on a cohort whose every path is vertical: 64-thread tasks when the larger local sector has at
# least 100 rows (superdense d7, 144 rows), 32 below (d5, 54 rows); node lanes keep 128. The bytes are 32's.
@pytest.mark.parametrize("distance,width", [(5, 32), (7, 64)])
def test_sector_cuda_vertical_cohorts_take_64_thread_tasks_on_large_sectors(distance, width):
    circuit = packaged_circuit(f"superdense_uniform_d{distance}_p1e-3")
    m, shots = SectorModel.from_circuit(circuit), circuit.compile_detector_sampler(seed=5).sample(512).astype(np.uint8)
    options = dict(R_B, axes="vertical")
    default = SectorDecoder(m, backend="cuda", **options)
    explicit = SectorDecoder(m, backend="cuda", cooperative_threads=32, **options)
    assert (default.explain()['options']['node_lane_mode'], default.explain()['options']['cooperative_threads']) == ("off", width)
    assert SectorDecoder(m, backend="cuda", node_lane_mode="force", **options).explain()["options"]["cooperative_threads"] == 128
    for method in ("batch_decode_correction", "batch_decode"):
        for actual, expected in zip(rows_and_routes(getattr(default, method)(shots, details=True)), rows_and_routes(getattr(explicit, method)(shots, details=True))):
            np.testing.assert_array_equal(actual, expected)


# Explicit chunk growth tracks every replaceable buffer for the configuration: a vertical or mixed cohort with hard
# paths, logical proof, a K rule and history grows from one shot to a full chunk and serves identical bytes on reuse.
@pytest.mark.parametrize("axes", [dict(ensemble_size=4, axes="vertical"), dict(axes=["horizontal", "vertical"] * 2)],
                         ids=["vertical", "mixed"])
def test_sector_cuda_explicit_growth_watches_its_configured_buffers(axes):
    circuit = packaged_circuit("superdense_uniform_d3_p1e-3")
    m, shots = SectorModel.from_circuit(circuit), circuit.compile_detector_sampler(seed=7).sample(256).astype(np.uint8)
    owner = SectorDecoder(m, backend="cuda", chunk_shots=256, prior_policy=["feedback", "hard_reweight"] * 2,
                          proof="logical_sector", stop_at_first_valid=True, correction_limit=1, member_cutoff="arrival",
                          llr_history="round_minimum", **axes)
    for row in range(3):
        owner.batch_decode(shots[row:row + 1])
    first = rows_and_routes(owner.batch_decode(shots, details=True))
    for actual, expected in zip(rows_and_routes(owner.batch_decode(shots, details=True)), first):
        np.testing.assert_array_equal(actual, expected)


# A mixed-axis cohort takes the node-lane default where its larger local sector has at least 100 rows (superdense
# d7, 144 rows; d5 has 54) and decodes the bytes of the unlaned 32-thread tasks; its vertical visits keep their
# cached column waves.
@pytest.mark.parametrize("distance,lanes", [(5, ("off", 32)), (7, ("force", 128))])
def test_sector_cuda_wide_mixed_axis_cohorts_default_to_node_lanes(distance, lanes):
    circuit = packaged_circuit(f"superdense_uniform_d{distance}_p1e-3")
    m, shots = SectorModel.from_circuit(circuit), circuit.compile_detector_sampler(seed=5).sample(512).astype(np.uint8)
    options = dict(R_B, axes=["horizontal"] * 6 + ["vertical"] * 2)
    default = SectorDecoder(m, backend="cuda", **options)
    explicit = SectorDecoder(m, backend="cuda", node_lane_mode="off", cooperative_threads=32, **options)
    assert (default.explain()["options"]["node_lane_mode"], default.explain()["options"]["cooperative_threads"]) == lanes
    for method in ("batch_decode_correction", "batch_decode"):
        for actual, expected in zip(rows_and_routes(getattr(default, method)(shots, details=True)), rows_and_routes(getattr(explicit, method)(shots, details=True))):
            np.testing.assert_array_equal(actual, expected)


def mixed_axes():
    h = model().sector_matrix(0, rewritten=True), model().sector_matrix(1, rewritten=True)
    rows, columns = list(range(h[0].shape[0])), list(range(h[1].shape[1]))
    return dict(ensemble_size=2, _explicit_orders=[rows, list(range(h[1].shape[0])), rows, columns],
                _explicit_axes=[0, 0, 0, 1])


def mixed_visits():
    return mixed_paths(model())


@pytest.mark.parametrize("keywords", [
    dict(node_lane_mode="off"), dict(node_lane_mode="force"), dict(node_lane_mode="force", cooperative_threads=128),
    dict(cooperative_threads=64), dict(axes="vertical"),
    "mixed_axes", "mixed_visits",
], ids=lambda k: k if isinstance(k, str) else "-".join(f"{a}={b}" for a, b in k.items()))
def test_sector_cuda_lane_default_exclusions_keep_the_named_resolution(keywords):
    keywords = globals()[keywords]() if isinstance(keywords, str) else keywords
    options = dict(dict(interface_rule="minsum", stop_at_first_valid_path=False), **keywords)
    named = dict(options, node_lane_mode=options.get("node_lane_mode", "off"))
    if not set(LANES[1:]) & set(options):
        named["cooperative_threads"] = lane_width(model()) if named["node_lane_mode"] == "force" else 32
    owner = SectorDecoder(model(), backend="cuda", **options)
    assert resolution(owner) == resolution(SectorDecoder(model(), backend="cuda", **named))


@pytest.mark.parametrize("options, pattern", [
        (dict(ensemble_size=2, intervisit_repair="every_visit", stop_at_first_valid_path=True),
     "requires stop_at_first_valid_path = False"),
    (dict(ensemble_size=2, _explicit_orders=mixed_axes()["_explicit_orders"], _explicit_axes=[0, 0, 0]), "explicit ax"),
    (dict(node_lane_mode=1), "node_lane_mode must be 'off' or 'force'"),
    (dict(node_lane_mode=True), "node_lane_mode must be 'off' or 'force'"),
])
def test_sector_cuda_lane_default_leaves_refusals_to_the_validator(options, pattern):
    options = dict(interface_rule="minsum", **options)
    with pytest.raises(ValueError, match=pattern):
        SectorDecoder(model(), backend="cuda", **options)
    with pytest.raises(ValueError, match=pattern):
        SectorDecoder._validate_preparation(model(), backend="cuda", **options)


# The float32 exact interface on CUDA: the CPU lane route's float phi and prefix/suffix sums, byte for byte.
LANE_CELLS = [("f32", "horizontal", "first_valid"), ("f32", "vertical", "cost"), ("f32", "horizontal", "combined")]
SELECTION = {"first_valid": dict(stop_at_first_valid_path=True),
             "cost": dict(stop_at_first_valid_path=False),
             "combined": dict(stop_at_first_valid_path=True, failure_aggregate="combined")}


@pytest.fixture(scope="module")
def lane_problem():
    circuit = surface_circuit(5, p=1.5e-2)
    dets = circuit.compile_detector_sampler(seed=46).sample(20000).astype(np.uint8)
    return SectorModel.from_circuit(circuit), dets


@pytest.mark.parametrize("precision,axis,selection", LANE_CELLS)
def test_sector_cuda_exact_lane_matches_the_cpu_lane(lane_problem, precision, axis, selection):
    m, dets = lane_problem
    options = dict(ensemble_size=3, layered=True, interface_rule="exact", precision=precision,
                   axes=axis, **SELECTION[selection])
    cpu = SectorDecoder(m, _cuda_twin=True, **options)
    gpu = SectorDecoder(m, backend="cuda", **options)
    assert gpu.explain()["numerical_policy"]["exact_math"] == "lane"
    for method in ("batch_decode_correction", "batch_decode"):
        for actual, expected in zip(rows_and_routes(getattr(gpu, method)(dets, details=True)), rows_and_routes(getattr(cpu, method)(dets, details=True)), strict=True):
            np.testing.assert_array_equal(actual, expected)
    bits, routes = cpu.batch_decode_correction(dets, details=True)
    routes = routes.route
    for i in range(0, len(dets), 500):
        np.testing.assert_array_equal(gpu.decode_correction(dets[i]), bits[i])
        cpu.decode_correction(dets[i])
        for key in ("route", "valid", "cost", "path", "cycle"):
            assert gpu.last_result[key] == cpu.last_result[key]


def test_sector_cuda_i16_runs_the_cpu_code_interface(lane_problem):
    """CUDA runs an i16 path's interface on the int16 codes of the path's grid
    wherever the CPU does, from the CPU's tables, and publishes its twin's
    bytes; under min-sum with llr_cap above 60 both keep it floating."""
    m, dets = lane_problem
    for extra in (dict(interface_rule="exact"), dict(interface_rule="minsum"),
                  dict(interface_rule="minsum", llr_cap=61)):
        options = dict(ensemble_size=3, layered=True, precision="i16", axes="horizontal",
                       stop_at_first_valid_path=False, **extra)
        gpu = rows_and_routes(SectorDecoder(m, backend="cuda", **options).batch_decode_correction(dets, details=True))
        cpu = rows_and_routes(SectorDecoder(m, _cuda_twin=True, **options).batch_decode_correction(dets, details=True))
        np.testing.assert_array_equal(gpu[0], cpu[0])
        np.testing.assert_array_equal(gpu[1], cpu[1])


def test_sector_cuda_exact_needs_no_flag_and_omits_to_the_lane():
    m = model()
    default = SectorDecoder(m, backend="cuda")
    assert (default.explain()["options"]["interface_rule"], default.explain()["numerical_policy"]["exact_math"]) == ("exact", "lane")
    assert (default.explain()["options"]["ensemble_size"], default.explain()["options"]["layered"], default.explain()["repair"]) == (
        8, True, "every_path")
    assert (default.explain()["options"]["node_lane_mode"], default.explain()["options"]["cooperative_threads"]) == ("force", lane_width(m))
    # The precision decides the arithmetic: neither name is a keyword of the sector decoder.
    for key, value in (("exact_math", "double"), ("allow_approximate_math", True)):
        with pytest.raises(ValueError, match=f"^SectorDecoder got an unexpected keyword argument '{key}'$"):
            SectorDecoder(m, backend="cuda", **{key: value})
    for options in (dict(precision="f64"), dict(interface_rule="minsum"), dict(passes=2),
                    dict(_prior_policy="fixed_marginals", _min_feedback_visits=0)):
        assert SectorDecoder(m, backend="cuda", **options).explain()["numerical_policy"]["exact_math"] == "double"


@pytest.mark.parametrize("distance, flip", [(5, False), (5, True), (7, False)])
@pytest.mark.parametrize("precision, exact", [("f32", "lane"), ("f64", "double")])
def test_cuda_exact_exchanges_keep_repeated_sectors_and_repair_metadata(distance, flip, precision, exact):
    circuit = packaged_circuit(f"superdense_uniform_d{distance}_p1e-3")
    m = SectorModel.from_circuit(circuit)
    if flip:
        m = SectorModel.from_circuit(circuit, partition=1 - m.partition.labels)
    shots = circuit.compile_detector_sampler(seed=822).sample(257).astype(np.uint8)
    # Repeat each local target beside different opposite-sector targets, including a zero projection.
    shots[:4] = 0
    for s in (0, 1):
        d = np.flatnonzero(m.partition.labels == s)[0]
        shots[1 + s, d] = shots[3, d] = 1
    options = dict(precision=precision, ensemble_size=8, prior_policy=["feedback", "hard_reweight"] * 4,
                   interface_rule="exact", proof="logical_sector", stop_at_first_valid=True,
                   stop_at_first_valid_path=False, iterations_per_pass=[1, 2, 4], llr_history="round_minimum",
                   min_sum_normalization=0.875, hard_reweight_weight=0.75, layered=True)
    cpu = SectorDecoder(m, backend="scalar", _force_lane_width=1, **options)
    gpu = SectorDecoder(m, backend="cuda", collect_statistics=False, cooperative_threads=128,
                        node_lane_mode="force", chunk_shots=128, use_cuda_graph=True, **options)
    assert gpu.explain()["numerical_policy"]["exact_math"] == exact
    rows, details = cpu.batch_decode(shots, num_threads=1, details=True)
    for sample in (slice(2, 3), slice(None), slice(None, None, -1), slice(1, 4)):
        output, record = gpu.batch_decode(shots[sample].copy(), details=True)
        np.testing.assert_array_equal(output, rows[sample])
        np.testing.assert_array_equal(record.route, details.route[sample])
        np.testing.assert_array_equal(record.converged, details.converged[sample])
    for row in shots[:8]:
        np.testing.assert_array_equal(gpu.decode(row), cpu.decode(row, num_threads=1))
        for key in ("route", "valid", "cost", "path", "cycle"):
            assert gpu.last_result[key] == cpu.last_result[key]
