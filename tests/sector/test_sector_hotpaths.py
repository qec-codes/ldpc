"""Cache and batch-one work witnesses held to the complete scalar sector result."""

import numpy as np
import pytest

import ldpc

stim = pytest.importorskip("stim")
from ldpc.sector import SectorModel
from _circuits import circuit as packaged_circuit, circuit_model, surface_circuit
from _helpers import SectorDecoder, sector_tiles


@pytest.mark.parametrize("shots", [1, 2, 7, 8, 9, 16, 17, 34])
@pytest.mark.parametrize("warm", [False, True])
def test_a_vertical_batch_of_any_size_gives_the_scalar_rows(shots, warm):
    model = SectorModel.from_dem(stim.DetectorErrorModel(
        "error(0.001) D0\nerror(0.002) D0 D1\nerror(0.003) D1\n"
        "error(0.004) D2\nerror(0.005) D2 D3\nerror(0.006) D3"), partition=[0, 0, 1, 1])
    syndromes = np.tile(np.array([[1, 0, 1, 0], [1, 1, 1, 1]], dtype=np.uint8),
                        ((shots+1)//2, 1))[:shots].copy()
    options = dict(axes="vertical", repair=None, iterations_per_pass=[6, 12, 6], passes=3, ensemble_size=1,
                   llr_cap=4, local_check_interval=0, warm=warm,
                   stop_at_first_valid=False)
    scalar = SectorDecoder(model, backend="scalar", **options)
    native = SectorDecoder(model, **options)
    expected, expected_routes = scalar.batch_decode_correction(syndromes, num_threads=1, details=True)
    expected_routes = expected_routes.route
    actual, actual_routes = native.batch_decode_correction(syndromes, num_threads=1, details=True)
    actual_routes = actual_routes.route
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_routes, expected_routes)
    tiled = SectorDecoder(model, **options, **sector_tiles("i16"))
    np.testing.assert_array_equal(tiled.batch_decode_correction(syndromes, num_threads=1), expected)
    for decoder in (scalar, tiled):
        counters = decoder.counters
        assert counters["active_lane_iterations"] == shots * 24
        # A second call starts from its own shots.
        decoder.batch_decode_correction(1-syndromes, num_threads=1)
        repeated, routes = decoder.batch_decode_correction(syndromes, num_threads=1, details=True)
        routes = routes.route
        np.testing.assert_array_equal(repeated, expected)
        np.testing.assert_array_equal(routes, expected_routes)


@pytest.mark.parametrize("precision", ["i16", "i8"])
@pytest.mark.parametrize("passes", [3, 5])
def test_publishing_only_what_a_threshold_reads_changes_no_answer(precision, passes):
    # The scalar table publishes every group; the vector tables publish what a reader needs.
    circuit = packaged_circuit("superdense_uniform_d5_p3e-3")
    syndromes = np.ascontiguousarray(circuit.compile_detector_sampler(seed=11).sample(1000).astype(np.uint8))
    model = SectorModel.from_circuit(circuit)
    options = dict(precision=precision, ensemble_size=4, passes=passes)
    every_group = SectorDecoder(model, backend="scalar", **options)
    expected, routes = every_group.batch_decode_correction(syndromes, num_threads=1, details=True)
    routes = routes.route
    decoder = SectorDecoder(model, **options)
    bits, tile_routes = decoder.batch_decode_correction(syndromes, num_threads=1, details=True)
    tile_routes = tile_routes.route
    np.testing.assert_array_equal(bits, expected)
    np.testing.assert_array_equal(tile_routes, routes)
    # A build without vector objects (LDPC_DISABLE_SIMD) runs the scalar table on both routes and defers nothing.
    vector = decoder.counters["kernel"] != "scalar"
    tile = decoder.counters["interface_group_publications"] * decoder.counters["lane_width"]
    assert tile < every_group.counters["interface_group_publications"] if vector else \
        tile == every_group.counters["interface_group_publications"]
    published = 0
    for row, answer in zip(syndromes, expected):
        np.testing.assert_array_equal(decoder.decode_correction(row, num_threads=1), answer)
        published += decoder.counters["interface_group_publications"]
    assert 0 < published < every_group.counters["interface_group_publications"] if vector else 0 < published


@pytest.mark.parametrize("precision", ["i16", "i8"])
def test_a_path_team_thresholds_its_first_checkpoint_as_the_scalar_table(precision):
    # One shot on a path team: a vector width-1 table thresholds the first checkpoint with columns and members in
    # its lanes, and a path the shot no longer needs stops between the same slices as the scalar route.
    circuit = packaged_circuit("superdense_uniform_d5_p3e-3")
    syndromes = np.ascontiguousarray(circuit.compile_detector_sampler(seed=13).sample(300).astype(np.uint8))
    model = SectorModel.from_circuit(circuit)
    options = dict(precision=precision, ensemble_size=8, passes=3, stop_at_first_valid_path=True)
    scalar = SectorDecoder(model, backend="scalar", **options)
    native = SectorDecoder(model, **options)
    for row in syndromes:
        np.testing.assert_array_equal(native.decode_correction(row, num_threads=4), scalar.decode_correction(row, num_threads=1))


_FLOAT_DEFERRAL_CONFIGS = [
    dict(ensemble_size=4, passes=3),
    dict(ensemble_size=4, passes=5),
    dict(ensemble_size=4, passes=3, stop_at_first_valid=True, iterations_per_pass=[1, 2, 4],
         prior_policy=["feedback", "hard_reweight"] * 2, hard_reweight_weight=0.75),
]


@pytest.mark.parametrize("config", _FLOAT_DEFERRAL_CONFIGS, ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()))
def test_a_float_single_shot_defers_its_cycle0_publication(config):
    """Both deferrals of a width-1 float table: the consuming visit's and the checkpoint's."""
    # The scalar table publishes every group of every visit; a width-1 vector table defers a float path's cycle-0
    # publication to its reader: a consuming visit publishes it in full, a checkpoint only what can hold a negative
    # belief. Paths continue past the first checkpoint, and hard paths beside soft ones publish nothing.
    circuit = packaged_circuit("superdense_uniform_d5_p3e-3")
    syndromes = np.ascontiguousarray(circuit.compile_detector_sampler(seed=12).sample(400).astype(np.uint8))
    model = SectorModel.from_circuit(circuit)
    options = dict(precision="f32", **config)
    every_group = SectorDecoder(model, backend="scalar", **options)
    decoder = SectorDecoder(model, **options)
    eager = deferred = 0
    for row in syndromes:
        np.testing.assert_array_equal(decoder.decode_correction(row, num_threads=1), every_group.decode_correction(row, num_threads=1))
        eager += every_group.counters["interface_group_publications"]
        deferred += decoder.counters["interface_group_publications"]
    # A build without vector objects (LDPC_DISABLE_SIMD) runs the scalar table on both and defers nothing.
    vector = decoder.counters["kernel"] != "scalar"
    assert 0 < deferred < eager if vector else deferred == eager


def _surface_model(distance):
    circuit = surface_circuit(distance, basis="x", p=2e-3)
    detectors, _ = circuit.compile_detector_sampler(seed=4800 + distance).sample(160, separate_observables=True)
    detectors = detectors.astype(np.uint8)
    return SectorModel.from_circuit(circuit), detectors[detectors.sum(1) > 0][:60]


_SINGLE_SHOT_CONFIGS = [
    {},
    dict(interface_rule="minsum"),
    dict(axes="vertical"),
    dict(passes=2),
    dict(ensemble_size=3, stop_at_first_valid_path=False),
    dict(precision="i16"),
    dict(precision="i8"),
    dict(precision="i8", interface_rule="minsum"),
    dict(local_check_interval=0, interface_rule="minsum", repair=None),
]


@pytest.mark.parametrize("config", _SINGLE_SHOT_CONFIGS, ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()) or "default")
def test_single_shot_width_one_fma_table_matches_scalar_body(config):
    """The single-shot routes run the width-1 FMA table of the admitted x86
    object ('avx2-w1-fma' here) and publish the scalar body's bytes; integer
    local state runs that object's width-1 integer table ('avx2-w1') and the
    counter names it; a scalar cap selects the baseline body, and one shot
    equals its batch lane."""
    from ldpc._core import _sector_kernel_availability
    model, detectors = _surface_model(3)
    config = {"precision": "f32", **config}
    native = SectorDecoder(model, **config)
    scalar = SectorDecoder(model, backend="scalar", **config)
    availability = _sector_kernel_availability()
    expected = availability["single_shot"]
    if availability["lane_width"] >= 8:
        assert expected in {"avx2-w1-fma", "avx512-w1-fma"}
    if config.get("precision") in ("i16", "i8"):
        expected = expected.removesuffix("-fma")
    if config.get("precision") == "i16" and expected == "neon-w1":
        # The NEON object's int16 single-shot table runs its long rows on the edge row.
        expected = "neon-w1-edge"
    batch, routes = native.batch_decode_correction(detectors, num_threads=1, details=True)
    routes = routes.route
    for index, row in enumerate(detectors):
        bits = native.decode_correction(row).copy()
        assert native.counters["kernel"] == expected and native.counters["lane_width"] == 1
        route = native.last_result["route"]
        reference = scalar.decode_correction(row).copy()
        assert scalar.counters["kernel"] == "scalar"
        np.testing.assert_array_equal(bits, reference)
        assert route == scalar.last_result["route"]
        np.testing.assert_array_equal(bits, batch[index])
    one, one_route = native.batch_decode_correction(detectors[:1], num_threads=1, details=True)
    one_route = one_route.route
    assert native.counters["kernel"] == expected
    np.testing.assert_array_equal(one[0], batch[0])
    assert native.explain(1)["effective_executor"] == expected


@pytest.mark.parametrize("shots", [5, 6, 8, 16, 17, 65])
def test_whole_shots_on_a_neon_batch_match_scalar(shots):
    """BB90 covers both sides of the four-worker boundary and partial final tiles."""
    import ldpc
    from _helpers import omp_thread_limit, resolved_team_width, route_object_runs

    circuit = packaged_circuit("bb90_uniform_d10_p1e-3_xz")
    rows = circuit.compile_detector_sampler(seed=92).sample(65)[:shots].astype(np.uint8)
    rows[::10] = 0
    # The four-path configuration by its keywords: four paths on either side of the four-worker boundary.
    four = dict(ensemble_size=4, iterations_per_pass=[2, 4, 8], refinement=128,
                prior_policy=["hard_reweight", "hard_reweight", "feedback", "hard_reweight"])
    model = circuit_model("bb90_uniform_d10_p1e-3_xz")
    owner = ldpc.Vibe(model, **four)
    scalar = ldpc.Vibe(model, backend="scalar", **four)
    expected, ref = scalar.batch_decode(rows, num_threads=1, details=True)
    for threads in (0, 1, 0):
        got, details = owner.batch_decode(rows, num_threads=threads, details=True)
        np.testing.assert_array_equal(got, expected)
        np.testing.assert_array_equal(details.route, ref.route)
        np.testing.assert_array_equal(details.converged, ref.converged)
        if route_object_runs("neon") and owner.lane_width == 4:
            assert (owner.counters["lane_width"], owner.counters["kernel"]) == (1, "neon-w1-edge-row")
            prepared = owner.explain(len(rows))
            assert (prepared["lane_width"], prepared["effective_executor"]) == (1, "neon-w1-edge-row")
            if min(resolved_team_width(4), omp_thread_limit()) == 4:
                assert prepared["batch_route"] == "tiled_batch_route"
                if threads == 0:
                    # The prepared route counts all rows. Four non-zero rows still fit the path team.
                    assert owner.counters["path_capacity"]["rounds"] == (1 if shots == 5 else 4)


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("interval", [0, 1])
def test_integer_node_first_iteration_matches_scalar_on_reused_owner(warm, interval):
    """A cold iteration starts from zero even when the preceding visit left messages."""
    circuit = packaged_circuit("bb90_uniform_d10_p1e-3_xz")
    model = circuit_model("bb90_uniform_d10_p1e-3_xz")
    rows = circuit.compile_detector_sampler(seed=73).sample(12).astype(np.uint8)
    options = dict(precision="i16", layered=True, warm=warm, ensemble_size=2,
                   iterations_per_pass=[2, 4, 8], llr_history="round_minimum", local_check_interval=interval,
                   stop_at_first_valid=False)
    native = SectorDecoder(model, **options)
    scalar = SectorDecoder(model, backend="scalar", **options)
    for row in rows:
        expected, ref = scalar.batch_decode_correction(row[None], num_threads=1, details=True)
        actual, got = native.batch_decode_correction(row[None], num_threads=1, details=True)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(got.route, ref.route)
        np.testing.assert_array_equal(got.converged, ref.converged)


@pytest.mark.parametrize("backend", ["auto", "scalar"])
@pytest.mark.parametrize("threads", [1, 4])
def test_a_one_iteration_round_minimum_is_the_posterior_in_every_repair(backend, threads):
    """After one iteration the round-minimum plane is the posterior, so every repair, the first stage's included, reads
    the same input under both histories."""
    circuit = packaged_circuit("superdense_uniform_d5_p3e-3")
    model = SectorModel.from_circuit(circuit)
    rows = circuit.compile_detector_sampler(seed=19).sample(300).astype(np.uint8)
    options = dict(precision="i16", ensemble_size=4, passes=4, iterations_per_pass=[1, 1, 1, 1], backend=backend)
    final, minimum = (SectorDecoder(model, llr_history=word, **options) for word in ("final", "round_minimum"))
    expected, want = final.batch_decode_correction(rows, num_threads=threads, details=True)
    actual, got = minimum.batch_decode_correction(rows, num_threads=threads, details=True)
    assert minimum.counters["checkpoint0_repairs"] > 0
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(got.route, want.route)
    for row, answer in zip(rows[:40], expected):
        np.testing.assert_array_equal(minimum.decode_correction(row, num_threads=threads), answer)


@pytest.mark.parametrize("rule", ["exact", "minsum"])
@pytest.mark.parametrize("interval", [0, 1, 2])
def test_hard_check_state_reuse_drops_checks(rule, interval):
    """A checkpoint reuses a sector's check state while the sector is not
    revisited: the hard_checks counter stays at or below the full-check rule
    (two per checkpoint), is zero when every
    visit ends in its own local check, and the bytes equal the scalar body."""
    model, detectors = _surface_model(3)
    options = dict(interface_rule=rule, local_check_interval=interval, iterations_per_pass=[2, 2, 2, 2], passes=4)
    decoder = SectorDecoder(model, **options)
    scalar = SectorDecoder(model, backend="scalar", **options)
    checks = full_rule = 0
    for row in detectors:
        bits = decoder.decode_correction(row).copy()
        counters = decoder.counters
        checks += counters["hard_checks"]
        full_rule += 2 * counters["checkpoints_run"]
        np.testing.assert_array_equal(bits, scalar.decode_correction(row))
    assert checks <= full_rule
    if interval in (1, 2):  # two iterations per pass: every visit's last iteration is a check
        assert checks == 0
    else:
        assert checks < full_rule
    batch = decoder.batch_decode_correction(detectors, num_threads=1)
    reference = scalar.batch_decode_correction(detectors, num_threads=1)
    np.testing.assert_array_equal(batch, reference)
    if interval in (1, 2):
        assert decoder.counters["hard_checks"] == 0


@pytest.mark.parametrize("precision", ["f32", "f64", "i16"])
@pytest.mark.parametrize("rule", ["minsum", "exact"])
def test_sparse_candidate_proof_matches_scalar_body(precision, rule):
    """The candidate proof visits only the parents with a nonzero lane mask
    (the table's zero scan) and XORs them into the detectors through the
    parent -> detector CSR: the vector object's batch, its single-shot table
    and the scalar body publish the same bits, routes and proof counters,
    with paths kept running past their first valid candidate so every
    checkpoint proves. The counters are one tile's: a larger batch proves path
    0 again for the shots that leave their tile."""
    model, detectors = _surface_model(5)
    options = dict(precision=precision, interface_rule=rule, ensemble_size=3, passes=3,
                   stop_at_first_valid=False, stop_at_first_valid_path=False)
    native = SectorDecoder(model, **sector_tiles(precision), **options)
    scalar = SectorDecoder(model, backend="scalar", **options)
    proof_keys = ("candidates_proven", "threshold_valid", "lift_valid", "unresolved")
    batch, routes = native.batch_decode_correction(detectors, num_threads=1, details=True)
    routes = routes.route
    reference, reference_routes = scalar.batch_decode_correction(detectors, num_threads=1, details=True)
    reference_routes = reference_routes.route
    np.testing.assert_array_equal(batch, reference)
    np.testing.assert_array_equal(routes, reference_routes)
    for decoder in (native, scalar):
        decoder.batch_decode_correction(detectors[:native.lane_width], num_threads=1)
    native_counters = {key: native.counters[key] for key in proof_keys}
    assert native_counters == {key: scalar.counters[key] for key in proof_keys}
    assert native_counters["candidates_proven"] > 0
    for index, row in enumerate(detectors[:12]):
        bits = native.decode_correction(row).copy()
        np.testing.assert_array_equal(bits, scalar.decode_correction(row))
        np.testing.assert_array_equal(bits, batch[index])
        assert native.last_result["route"] == scalar.last_result["route"]
        assert {key: native.counters[key] for key in proof_keys} == {key: scalar.counters[key] for key in proof_keys}


def test_an_arrival_cutoff_without_k_keeps_visit_reuse():
    """``member_cutoff='arrival'`` without ``correction_limit`` is inert: the same bits and the same visit reuse as the
    omitted cutoff. The reuse is counted where every path runs: on a team, how much of a path a settled shot still runs
    depends on which paths end first."""
    circuit = packaged_circuit("superdense_uniform_d3_p1e-3")
    shots = circuit.detector_error_model(decompose_errors=False).compile_sampler(seed=5).sample(200)[0].astype(np.uint8)
    first_valid, omitted = ldpc.Vibe(circuit, member_cutoff="arrival"), ldpc.Vibe(circuit)  # the default stop
    np.testing.assert_array_equal(np.asarray([np.asarray(first_valid.decode(shot)) for shot in shots]),
                                  np.asarray([np.asarray(omitted.decode(shot)) for shot in shots]))
    reused, rows, kernels = {}, {}, set()
    for label, keywords in (("omitted", {}), ("arrival", {"member_cutoff": "arrival"})):
        decoder = ldpc.Vibe(circuit, _stop_at_first_valid=False, **keywords)
        rows[label] = np.asarray([np.asarray(decoder.decode(shot)) for shot in shots])
        decoder = ldpc.Vibe(circuit, _stop_at_first_valid=False, stop_at_first_valid_path=False, **keywords)
        reused[label] = 0
        for shot in shots:
            decoder.decode(shot)
            reused[label] += int(decoder.counters["reused_iterations"])
            kernels.add(decoder.counters["kernel"])
    np.testing.assert_array_equal(rows["arrival"], rows["omitted"])
    assert reused["arrival"] == reused["omitted"]
    if kernels != {"scalar"}:  # the reuse table takes the vector backends' single-lane row visits
        assert reused["omitted"] > 0
