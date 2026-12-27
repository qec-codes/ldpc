"""Actual visit counts, logical support, fixed budgets and strict input boundaries."""


import numpy as np
import pytest

import ldpc
from _circuits import circuit as packaged_circuit, surface_circuit
from _helpers import DecodingPlan, sector_cuda_owner as cuda_owner, SectorDecoder, skip_without_cuda

stim = pytest.importorskip("stim")
from ldpc.sector import SectorModel


def surface(basis, p=0.005):
    return surface_circuit(basis=basis, p=p)


@pytest.mark.parametrize("basis,sector", [("x", 0), ("z", 1)])
def test_default_revisits_the_logical_sector(basis, sector):
    circuit = surface(basis)
    model = SectorModel.from_circuit(circuit)
    decoder = SectorDecoder(model, repair=None, ensemble_size=1)
    plan = decoder.pass_plan()
    assert plan["sectors"] == [sector, sector ^ 1, sector]
    assert plan["initial"] == [True, True, False]
    assert plan["inferred_sector"] == sector
    assert plan["iterations_per_sector"] == (5, 5)
    assert decoder.explain()["options"]["passes"] == 3 and "cycles" not in decoder.explain()["options"]
    assert decoder.explain()["options"]["stop_at_first_valid"] is False
    shots = circuit.compile_detector_sampler(seed=172).sample(65).astype(np.uint8)
    bits, routes = decoder.batch_decode_correction(shots, num_threads=1, details=True)
    routes = routes.route
    # A tile hands its last few shots over to run their path again whole, so a batch runs at least three passes a shot.
    fired = shots.any(axis=1)
    assert decoder.counters["passes_run"] >= 3 * np.count_nonzero(fired)
    np.testing.assert_array_equal(decoder.decode_correction(shots[fired][0], num_threads=1), bits[fired][0])
    assert decoder.counters["passes_run"] == 3
    for syndrome, correction, route in zip(shots, bits, routes):
        if route == 5:
            continue
        check = np.zeros(model.detector_count, dtype=np.uint8)
        for parent in np.flatnonzero(correction):
            check[list(model.parents[parent].detectors)] ^= 1
        np.testing.assert_array_equal(check, syndrome)
    clone = SectorDecoder(model, **decoder.explain()["options"])
    other, other_routes = clone.batch_decode_correction(shots, details=True)
    other_routes = other_routes.route
    np.testing.assert_array_equal(other, bits)
    np.testing.assert_array_equal(other_routes, routes)


@pytest.mark.parametrize("passes", [2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("direction,first", [("sector_0_first", 0), ("sector_1_first", 1)])
def test_variable_visits_do_not_multiply_the_iteration_budget(passes, direction, first):
    model = SectorModel.from_dem(stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.2) D1"), partition=[0, 1])
    shares = {2: [11, 11], 3: [6, 11, 5], 4: [6, 6, 5, 5], 5: [4, 6, 4, 5, 3], 6: [4, 4, 4, 4, 3, 3], 7: [3, 4, 3, 4, 3, 3, 2]}
    options = dict(passes=passes, iterations_per_pass=shares[passes], direction=direction, ensemble_size=1, local_check_interval=0,
                   repair=None, backend="scalar")
    decoder = SectorDecoder(model, **options)
    plan = decoder.pass_plan()
    assert plan["sectors"] == [first ^ (k & 1) for k in range(passes)]
    assert plan["iterations_per_sector"] == (11, 11)
    decoder.decode_correction([1, 1])
    # The first pair already proves this shot, but every requested visit runs.
    assert decoder.counters["passes_run"] == passes
    assert decoder.counters["iterations_executed"] == 22
    assert decoder.last_result["valid"]
    for visits in (0, 1) if passes > 2 else ():  # it ends at the first proof, or at the first after a pass that read the other sector
        stopping = SectorDecoder(model, **options, stop_at_first_valid=True, _min_feedback_visits=visits)
        stopping.decode_correction([1, 1])
        assert (stopping.counters["passes_run"], stopping.counters["feedback_visits"]) == (2 + visits, visits)
    decoder.batch_decode_correction(np.zeros((0, 2), dtype=np.uint8))
    assert decoder.counters["passes_run"] == 0


@pytest.mark.parametrize("decomposition", ["compact", "parent"])
def test_direction_uses_physical_projection_classes(decomposition):
    # Both mechanisms touch X, but its identical projections cannot separate
    # the logical. Singleton execution columns must not change that fact.
    model = SectorModel._from_dem(
        stim.DetectorErrorModel("error(0.1) D0 D1 L0\nerror(0.2) D0 D2"),
        partition=[0, 1, 1], decomposition=decomposition,
    )
    plan = SectorDecoder(model).pass_plan()
    assert plan["inferred_sector"] == 1
    assert plan["sectors"] == [1, 0, 1]


def factoring_sectors(model):
    """Sectors s with O = L A_s, from the parents: an observable bit is 0 off s and constant per s projection."""
    labels = np.asarray(model.partition.labels)
    sectors = []
    for s in (0, 1):
        bits = {}
        for parent in model.parents:
            projection = tuple(d for d in parent.detectors if labels[d] == s)
            if bits.setdefault(projection, set(parent.observables)) != set(parent.observables):
                break
        else:
            if not bits.get((), set()):
                sectors.append(s)
    return sectors


# An X memory and a Z memory end on the
# sector their observable factors through, computed here from the parents, for every pass count.
@pytest.mark.parametrize("name,sector", [("superdense_uniform_d3_p1e-3", 0),
                                         ("surface_uniform_d3_z_p1e-3", 1)])
def test_logical_support_ends_on_the_observable_basis(name, sector):
    model = SectorModel.from_circuit(packaged_circuit(name))
    assert factoring_sectors(model) == [sector]
    for passes in (2, 3, 4, 5):
        decoder = SectorDecoder(model, passes=passes, direction="logical_support", repair=None)
        plan = decoder.pass_plan()
        assert plan["inferred_sector"] == plan["sectors"][-1] == sector
        assert decoder.explain()["options"]["direction"] == "logical_support"


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
def test_logical_support_by_name_refuses_observables_split_between_sectors(backend):
    skip_without_cuda(backend)
    split = SectorModel.from_dem(stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.2) D1 L1\nerror(0.05) D0 D1"), partition=[0, 1])
    options = dict(backend=backend, interface_rule="minsum", repair=None)
    with pytest.raises(ValueError, match="factor through one sector"):
        SectorDecoder(split, direction="logical_support", **options)
    with pytest.raises(ValueError, match="factor through one sector"):
        SectorDecoder._validate_preparation(split, direction="logical_support", **options)
    with pytest.raises(ValueError, match="direction must be"):
        SectorDecoder(split, direction=1, **options)
    default = SectorDecoder(split, **options)
    assert default.explain()["options"]["direction"] == "sector_0_first"
    assert default.pass_plan()["inferred_sector"] == -1 and default.pass_plan()["sectors"] == [0, 1, 0]
    assert SectorDecoder(split, **default.explain()["options"]).pass_plan() == default.pass_plan()
    silent = SectorModel.from_dem(stim.DetectorErrorModel("error(0.1) D0\nerror(0.2) D1"), partition=[0, 1])
    assert SectorDecoder(silent, direction="logical_support", **options).explain()["options"]["direction"] == "logical_support"


# A truncated window's observables factor through neither sector, so every window ends on the full model's:
# X memory keeps 0-1-0 (the sector_0_first fallback, same bytes), Z memory runs 1-0-1 in every window.
@pytest.mark.parametrize("name,sector", [("superdense_uniform_d3_p1e-3", 0),
                                         ("surface_uniform_d3_z_p1e-3", 1)])
def test_windows_end_on_the_full_models_sector(name, sector):
    from _helpers import ExecutionProfile, WindowOptions
    from ldpc.window import detector_rounds_from_coordinates
    circuit = packaged_circuit(name)
    rounds = np.asarray(detector_rounds_from_coordinates(circuit, time_coordinate=2))
    model = SectorModel.from_circuit(circuit)
    assert model.native.logical_sector == sector
    shots = circuit.compile_detector_sampler(seed=5).sample(300).astype(np.uint8)
    payloads = []
    for options in ({}, dict(direction="logical_support"), dict(direction=("sector_0_first", "sector_1_first")[sector])):
        compiled = DecodingPlan("vibe", options=dict(method="sector_passing", interface_rule="minsum", **options),
                                window=WindowOptions(2)).compile(
            model, detector_rounds=rounds - rounds.min(), execution=ExecutionProfile("scalar", 1, {}))
        windows = len(compiled._decoder._inners)
        assert windows > 1
        assert all(compiled.pass_plan(window=i)["sectors"] == [sector, sector ^ 1, sector] for i in range(windows))
        payloads.append(np.asarray(compiled.batch_decode(shots)))
    assert all(np.array_equal(payloads[0], other) for other in payloads[1:])


def test_windowed_logical_support_by_name_refuses_split_observables():
    from _helpers import ExecutionProfile, WindowOptions
    # L0 runs through the X detectors, L1 through the Z detectors, over three rounds.
    split = SectorModel.from_dem(stim.DetectorErrorModel("\n".join(
        ["error(0.1) D0 D2 L0", "error(0.1) D2 D4 L0", "error(0.1) D1 D3 L1", "error(0.1) D3 D5 L1"] +
        [f"error(0.05) D{d}" for d in range(6)])), partition=[0, 1, 0, 1, 0, 1])
    assert split.native.logical_sector == -2
    rounds, execution = np.array([0, 0, 1, 1, 2, 2]), ExecutionProfile("scalar", 1, {})
    omitted = DecodingPlan("vibe", options=dict(method="sector_passing", interface_rule="minsum"), window=WindowOptions(2)).compile(
        split, detector_rounds=rounds, execution=execution)
    assert [inner.explain()["options"]["direction"] for inner in omitted._decoder._inners] == ["sector_0_first", "sector_0_first"]
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", direction="logical_support", interface_rule="minsum"),
                        window=WindowOptions(2))
    with pytest.raises(ValueError, match="factor through one sector"):
        plan.compile(split, detector_rounds=rounds, execution=execution)


def test_split_model_windows_refuse_named_logical_support():
    from _helpers import ExecutionProfile, WindowOptions
    # L0 lives in the first round's X detector and L1 in the last round's Z detector, so no
    # one-round window sees both observables.
    split = SectorModel.from_dem(stim.DetectorErrorModel("\n".join(
        ["error(0.1) D0 L0", "error(0.1) D5 L1"] + [f"error(0.05) D{d}" for d in range(1, 5)])),
        partition=[0, 1, 0, 1, 0, 1])
    rounds, execution = np.array([0, 0, 1, 1, 2, 2]), ExecutionProfile("scalar", 1, {})
    with pytest.raises(ValueError, match="factor through one sector") as direct:
        SectorDecoder(split, direction="logical_support", interface_rule="minsum", repair=None)
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", direction="logical_support", interface_rule="minsum"),
                        window=WindowOptions(1))
    with pytest.raises(ValueError) as windowed:
        plan.compile(split, detector_rounds=rounds, execution=execution)
    assert str(windowed.value) == str(direct.value)
    omitted = DecodingPlan("vibe", options=dict(method="sector_passing", interface_rule="minsum"), window=WindowOptions(1)).compile(
        split, detector_rounds=rounds, execution=execution)
    assert len(omitted._decoder._inners) > 1
    assert {inner.explain()["options"]["direction"] for inner in omitted._decoder._inners} == {"sector_0_first"}


def test_windows_accept_logical_support_where_the_direct_decoder_does():
    from _helpers import ExecutionProfile, WindowOptions
    # L0 factors through both sectors (one parent touches an X and a Z detector): not split.
    both = SectorModel.from_dem(stim.DetectorErrorModel("\n".join(
        ["error(0.1) D0 D1 L0"] + [f"error(0.05) D{d}" for d in range(2, 6)])), partition=[0, 1, 0, 1, 0, 1])
    assert both.native.logical_sector == -1
    SectorDecoder(both, direction="logical_support", interface_rule="minsum", repair=None)
    compiled = DecodingPlan("vibe", options=dict(method="sector_passing", direction="logical_support", interface_rule="minsum"),
                            window=WindowOptions(1)).compile(
        both, detector_rounds=np.array([0, 0, 1, 1, 2, 2]), execution=ExecutionProfile("scalar", 1, {}))
    assert len(compiled._decoder._inners) > 1


@pytest.mark.parametrize("options", [dict(passes=0), dict(passes=1), dict(passes=2.5),
                                    dict(passes=9, iterations_per_pass=[1, 1, 1, 1, 1, 1, 0, 0, 0]), dict(iterations_per_pass=[0, 0, 0]),
                                    dict(iterations_per_pass=[])])
def test_invalid_pass_budgets_refuse(options):
    model = SectorModel.from_circuit(surface("z"))
    for door in (SectorDecoder, ldpc.Vibe):
        with pytest.raises((ValueError, TypeError)):
            door(model, **options)


def test_proof_helpers_reject_nonbinary_assignments_and_graph_indices():
    model = SectorModel.from_dem(stim.DetectorErrorModel("error(0.1) D0 L0"), partition=[0])
    with pytest.raises(ValueError, match="binary"):
        model.native.verify_syndrome([2], [0])
    with pytest.raises(ValueError, match="binary"):
        model.native.verify_syndrome([0], [2])
    with pytest.raises(ValueError, match="binary"):
        model.native.configuration_cost([2])
    for index in (0.5, "1"):
        with pytest.raises((TypeError, ValueError)):
            model.sector_matrix(index, rewritten=True)


def test_per_path_plans_are_independent_only_when_every_path_is():
    model = SectorModel.from_circuit(surface("z"))
    mixed = dict(backend="scalar", ensemble_size=2, local_check_interval=1,
                 _path_visit_options=[[2, 2, 0], [3, 3, 1]])
    for inert in (dict(warm=False), dict(stop_at_first_valid=True)):
        SectorDecoder._validate_preparation(model, **mixed, **inert)
        owner = SectorDecoder(model, **mixed, **inert)
        assert "soft paths use" in owner.explain()["description"]
        assert "path 1" in owner.explain()["description"]
        independent = dict(mixed, _path_visit_options=[[2, 2, 0], [2, 3, 1]])
        with pytest.raises(ValueError, match="no-exchange mode"):
            SectorDecoder(model, **independent, **inert)


@pytest.mark.parametrize("direction,first", [("sector_0_first", 0), ("sector_1_first", 1)])
def test_iterations_per_pass_are_the_prepared_visit_counts(direction, first):
    model = SectorModel.from_circuit(surface("z"))
    common = dict(direction=direction, repair=None, backend="scalar")
    passes = SectorDecoder(model, passes=4, iterations_per_pass=[1, 4, 2, 3], **common)
    plan = passes.pass_plan()
    assert passes.explain()["options"]["iterations_per_pass"] == [1, 4, 2, 3]
    assert plan["iterations_per_pass"] == [1, 4, 2, 3] and plan["sectors"] == [first ^ (k & 1) for k in range(4)]
    # The first sector owns visits 0 and 2, the second visits 1 and 3.
    assert plan["iterations_per_sector"] == ((3, 7) if first == 0 else (7, 3))
    assert SectorDecoder(model, **common).explain()["options"]["iterations_per_pass"] == [3, 5, 2]


def test_per_pass_limits_set_the_work_executed():
    circuit = surface("z", 0.02)
    model = SectorModel.from_circuit(circuit)
    shots = circuit.compile_detector_sampler(seed=3).sample(40).astype(np.uint8)
    nonzero = shots[shots.any(axis=1)]
    assert len(nonzero) > 10
    profile = [1, 3, 1, 2]
    options = dict(passes=4, ensemble_size=2, local_check_interval=0, direction="sector_0_first", repair=None,
                   stop_at_first_valid_path=False, backend="scalar", interface_rule="minsum")
    custom = SectorDecoder(model, iterations_per_pass=profile, **options)
    even = SectorDecoder(model, **options)  # the default 5 iterations per sector, 10 a path
    complete = {"custom": 0, "even": 0}
    for syndrome in nonzero[:10]:  # one worker: a path team re-derives the last path of an unresolved shot
        for name, decoder, per_path in (("custom", custom, sum(profile)), ("even", even, 10)):
            decoder.decode(syndrome, num_threads=1)
            counters = decoder.counters
            # Any shot runs every visit of both paths but one the unique-optimum exit ends, which runs the visits
            # before its cut in path order: a custom profile's iterations are then its full paths' and the cut path's
            # prefix.
            passes = counters["passes_run"]
            if passes == 4 * 2:
                assert counters["iterations_executed"] == per_path * 2
                complete[name] += 1
            elif name == "custom":
                assert counters["iterations_executed"] == sum(profile) * (passes // 4) + sum(profile[:passes % 4])
            else:
                assert counters["iterations_executed"] < per_path * 2
    assert complete["custom"] > 0 and complete["even"] > 0


@pytest.mark.parametrize("options,message", [
    (dict(passes=3, iterations_per_pass=[1, 2]), "one entry per visit"),
    (dict(passes=3, iterations_per_pass=[1, 0, 2]), r"entry must be >= 1"),
    (dict(passes=3, iterations_per_pass=[1, 2, 3], local_check_interval=4), "local_check_interval"),
    (dict(passes=3, ensemble_size=2, iterations_per_pass=[1, 2, 3], _path_visit_options=[[3, 2, 0], [3, 2, 1]]),
     "path_visit_options"),
])
def test_iterations_per_pass_refusals(options, message):
    model = SectorModel.from_circuit(surface("z"))
    with pytest.raises(ValueError, match=message):
        SectorDecoder(model, backend="scalar", **options)
    if hasattr(ldpc._core, "_SectorDecoderCuda"):  # the shared validator refuses before any device work
        with pytest.raises(ValueError, match=message):
            SectorDecoder._validate_preparation(model, backend="cuda", **options)


def test_the_plan_forwards_iterations_per_pass():
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", passes=3, iterations_per_pass=[1, 2, 3]))
    assert plan.options["iterations_per_pass"] == (1, 2, 3)


@pytest.mark.parametrize("basis,first", [("x", 0), ("z", 1)])
def test_vibe_plans_three_passes_per_path_with_one_budget_source(basis, first):
    model = SectorModel.from_circuit(surface(basis))
    dec = ldpc.Vibe(model)
    assert dec.ensemble_size == 8
    assert dec.explain()["options"]["passes"] == 3
    assert dec.explain()["options"]["iterations_per_pass"] == [1, 2, 4]
    for path in range(dec.ensemble_size):
        plan = dec.pass_plan(path)
        assert plan["sectors"] == [first, 1 - first, first]
        assert plan["iterations_per_pass"] == [1, 2, 4]
        assert plan["iterations_per_sector"] == ((5, 2) if first == 0 else (2, 5))
        assert plan["marginal"] == [True, True, False]
        assert plan["can_stop"] == [False, True, True]


@pytest.mark.parametrize("backend", ["scalar", "cuda"])
def test_one_based_visits_accept_the_last_int_iteration(backend):
    # Each singleton check proves its own decision on the first iteration.
    model = SectorModel.from_dem(stim.DetectorErrorModel(
        "error(0.1) D0 L0\nerror(0.1) D1"), partition=[0, 1])
    limit = int(np.iinfo(np.int32).max)
    options = dict(ensemble_size=1, iterations_per_pass=[limit] * 3, local_check_interval=1,
                   direction="sector_0_first", repair=None, interface_rule="minsum")
    decoder = (cuda_owner(model, **options) if backend == "cuda"
               else SectorDecoder(model, backend=backend, **options))
    assert decoder.pass_plan()["iterations_per_sector"] == (2 * limit, limit)
    shots = np.array([[1, 1], [0, 1], [1, 0]], dtype=np.uint8)
    np.testing.assert_array_equal(decoder.batch_decode_correction(shots), shots)
