"""``explain(shots, entry_point=)`` names the route of a call before it runs, and ``ldpc.capabilities()`` lists every vector
object of the build. Both are held to what runs: the counters of the decode that follows, the dispatchers' own probes and the
sources of the tree."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import ldpc
from _circuits import sampled_problem, surface_circuit
from _helpers import (
    counters_of, decoder_named, DecodingPlan, EnsembleBpDecoder, ensemble_native, ExecutionProfile, f32_node_lane_object,
    INT16_SCALAR_ORACLE_REASON, int16_store_available, is_unavailable_isa_refusal, owner_plan, process_scalar_capped,
    RepairOptions, route_name, route_object_runs)

ROOT = Path(__file__).resolve().parents[2]
SURFACE, BB72 = "surface_uniform_d5_x_p1e-3", "bb72_uniform_d6_p1e-3_x"
PRECISIONS = ["f32", "f64", "i16", "i8"]
VECTOR_BYTES = {"avx512": 64, "avx2": 32, "neon": 16}
TEAM, COHORT = "PathParallelLatency", "AsyncMemberCohort"  # one shot on a team of the members, and batches
X86_VECTOR = ldpc.simd_backend() in ("avx2", "avx512")


def ensemble(precision: str, axis: str = "horizontal", name: str = "EnsembleBpDecoder", circuit: str = SURFACE, **options):
    """An ensemble on a sampled circuit and one of its shots with a detection. Skips where the store has no object."""
    matrix, probabilities, syndromes = sampled_problem(circuit)
    keywords = dict(channel_probs=probabilities, max_iterations=4, ensemble_size=4, layered=True, collect_statistics=True, seed=7)
    try:
        decoder = decoder_named(name)(matrix, precision=precision, axes=[axis], **{**keywords, **options})
    except (RuntimeError, ValueError) as error:
        if is_unavailable_isa_refusal(str(error)) or "requires a build with OpenMP" in str(error):
            pytest.skip(str(error))
        raise
    return decoder, np.ascontiguousarray(next(row for row in syndromes if row.any()))


def forced(decoder) -> bool:
    return decoder._simd_mode == ensemble_native.SerialEnsembleSimdMode.Force


# The table of the objects ---------------------------------------------------------------------------------------------


def test_every_row_of_the_table_has_one_form_and_stands_once() -> None:
    rows, families = ldpc.capabilities(), {"bp", "ensemble", "lsd", "sector"}
    names = ("family", "precision", "route", "axis", "isa", "object")
    assert rows and len({tuple(row[name] for name in names) for row in rows}) == len(rows)
    for row in rows:
        assert set(row) == {*names, "used_by", "lane_width", "compiled", "runtime_available", "ensemble_constraints"}
        assert row["family"] in families and row["used_by"] and set(row["used_by"]) <= families
        assert len(set(row["used_by"])) == len(row["used_by"])
        assert row["isa"] in VECTOR_BYTES and row["lane_width"] >= 1 and row["runtime_available"] <= row["compiled"]
    rows[0].clear()  # the caller's own
    assert len(ldpc.capabilities()[0]) == 11


@pytest.mark.skipif(not X86_VECTOR, reason="certifies the x86 objects")
def test_every_avx2_source_is_a_row_of_the_table_that_runs() -> None:
    rows = [row for row in ldpc.capabilities() if row["isa"] == "avx2"]
    assert all(row["runtime_available"] for row in rows)
    assert all(row["compiled"] for row in ldpc.capabilities() if row["isa"] != "neon")
    sources = {path.stem for path in (ROOT / "src_cpp").rglob("*.cpp")}  # some AVX2 objects do not say so in their name
    assert {name for name in sources if "avx2" in name} <= {row["object"] for row in rows} <= sources


def test_every_neon_object_has_its_row_on_every_build() -> None:
    names = ("family", "precision", "route", "axis", "object", "lane_width")
    assert {("bp", "i16", "edge", "horizontal", "horizontal_edge_neon", 8),
            ("bp", "f64", "edge", "horizontal", "horizontal_edge_neon", 2),
            ("ensemble", "i16", "edge", "horizontal", "serial_ensemble_edge_i16_neon", 8),
            ("sector", "f32", "sector_single_shot", "any", "sector_simd_neon", 1),
            ("sector", "f64", "sector_lanes", "any", "sector_simd_neon", 2)} <= {
                tuple(row[name] for name in names) for row in ldpc.capabilities() if row["isa"] == "neon"}


#: Dispatchers that answer "compiled" with whether the object runs.
FOLDED = {"simd_executor_avx2",
          "simd_executor_avx512", "serial_ensemble_avx512_i16", "serial_ensemble_vertical_avx2", "serial_ensemble_vertical_avx512",
          "serial_ensemble_nodelane_i8_avx2", "vertical_wave_i16_avx2", "serial_ensemble_edge_i16_neon", "simd_executor_neon"}


def test_the_table_agrees_with_the_dispatcher_of_every_object() -> None:
    probes, rows = ldpc._core._route_object_probes(), ldpc.capabilities()
    whole_route = "vertical_cross_shot_i16"  # one probe for every object of that route
    vertical = [row for row in rows if (row["precision"], row["route"], row["axis"]) == ("i16", "cross_shot", "vertical")]
    assert vertical and probes[whole_route][1] == any(row["runtime_available"] for row in vertical)
    for name, (compiled, runs) in probes.items():
        matching = [row for row in rows if row["object"] == name]
        assert matching or name == whole_route, name
        for row in matching:
            assert row["runtime_available"] == runs and (name in FOLDED or row["compiled"] == compiled), row
    unprobed = {row["object"] for row in rows if row["isa"] in ("avx2", "avx512") and row["compiled"]} - set(probes)
    assert unprobed <= {"serial_ensemble_vertical_crossshot_i16", "serial_ensemble_vertical_crossshot_avx512_i16"}
    # the gate of the engine, and the two that the tests skip by
    for axis, gate in (("vertical", ldpc._core.vertical_cross_shot_int16_available()), ("horizontal", int16_store_available())):
        assert route_object_runs(family="ensemble", precision="i16", route="cross_shot", axis=axis) == gate


# One shot through an ensemble -----------------------------------------------------------------------------------------


def timed_node_lane(readback) -> bool:
    """The int8 store times its node lane at construction, so two equal decoders may differ there; their rows are the same."""
    node = readback["routes"]["node_lane"]
    return "Int8" in readback["configured_executor"] and (
        node["adopted"] or node["reason"].startswith("the construction-time calibration"))


def without_timed_node_lane(readback) -> dict:
    if not timed_node_lane(readback):
        return readback
    return {**readback, **dict.fromkeys(("effective_executor", "effective_executor_reason", "isa", "lane_width"), "timed"),
            "routes": {**readback["routes"], "node_lane": "timed", "bp": "timed"}}


def assert_ran(readback, decoder) -> None:
    """The counters of the shot that ran name the object and the reasons that ``readback`` named before it."""
    counters, routes = counters_of(decoder), readback["routes"]
    node, wave = routes["node_lane"], routes["vertical_wave"]
    assert node["reason"] == counters["node_lane_decline_reason"] and node["adopted"] == (node["consulted"] and not node["reason"])
    assert not wave["consulted"] or wave["reason"] == counters["vertical_wave_decline_reason"]
    assert not readback["object_prepared"] or readback["effective_executor"] == route_name(counters)


@pytest.mark.parametrize("entry", ["batch", "single"])
@pytest.mark.parametrize("name", ["EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder"])
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("members", [1, 4])
@pytest.mark.parametrize("policy", [TEAM, COHORT])
def test_one_shot_runs_what_explain_names_for_its_entry(entry, name, precision, axis, members, policy) -> None:
    options = dict(ensemble_size=members, _execution_policy=policy if members > 1 else "ShotParallel")
    decoder, shot = ensemble(precision, axis, name, **options)
    readback = decoder.explain(1, entry_point=entry)
    decoder.batch_decode(shot[None], num_threads=1) if entry == "batch" else decoder.decode(shot)
    assert_ran(readback, decoder)
    if members == 1 and precision in ("f32", "f64"):  # it runs the class it stands for, and asks none of these
        assert not readback["routes"]["node_lane"]["consulted"] and not readback["routes"]["vertical_wave"]["consulted"]
        bare, _ = ensemble(precision, axis, **options)
        assert bare.explain(1, entry_point=entry)["effective_executor"] == readback["effective_executor"]


@pytest.mark.parametrize("circuit", [SURFACE, BB72])
@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("precision", PRECISIONS)
def test_statistics_change_no_route(circuit, axis, precision) -> None:
    options = dict(name="EnsembleBpLsdDecoder", circuit=circuit, correction_limit=1, _execution_policy=TEAM)
    counted, shot = ensemble(precision, axis, **options)
    silent, _ = ensemble(precision, axis, **options, collect_statistics=False)
    one, other = (decoder.explain(1, entry_point="single") for decoder in (counted, silent))
    assert timed_node_lane(one) == timed_node_lane(other) and without_timed_node_lane(one) == without_timed_node_lane(other)
    assert one["routes"]["repair"]["consulted"]
    counted.decode(shot)
    assert_ran(one, counted)


@pytest.mark.parametrize("backend", ["avx2", "scalar"])
@pytest.mark.parametrize("precision", ["f32", "i16"])
def test_a_new_cap_prepares_its_route_at_once(backend, precision) -> None:
    decoder, shot = ensemble(precision, _execution_policy=TEAM)
    try:
        decoder._set_backend_request(backend)
    except RuntimeError as error:
        if is_unavailable_isa_refusal(str(error)):
            pytest.skip(str(error))
        raise
    prepared = decoder.counters["preparations_performed"]
    readback = decoder.explain(1, entry_point="single")
    decoder.decode(shot)
    assert decoder.counters["preparations_performed"] == prepared
    assert_ran(readback, decoder)


@pytest.mark.parametrize("precision", PRECISIONS)
def test_the_vertical_wave_is_asked_for_int16_members_alone(precision) -> None:
    decoder, _ = ensemble(precision, "vertical", _execution_policy=TEAM)
    wave = decoder.explain(1, entry_point="single")["routes"]["vertical_wave"]
    assert wave["consulted"] == (precision == "i16") and wave["object"] is None


def test_a_batch_of_one_at_int16_runs_the_route_of_a_single_shot() -> None:
    """Never a tile of one lane: the int16 row object fills the same lanes, so the record of the route tells them apart."""
    decoder, shot = ensemble("i16", ensemble_size=2)
    if not forced(decoder):
        pytest.skip("the int16 store is not forced on this configuration")
    readback = decoder.explain(1)
    assert readback["object_prepared"]
    assert readback["effective_executor"] == decoder.explain(1, entry_point="single")["effective_executor"]
    if process_scalar_capped():
        assert (readback["effective_executor"], readback["effective_executor_reason"]) == ("Scalar w1", INT16_SCALAR_ORACLE_REASON)
    decoder.batch_decode(shot[None], num_threads=1)
    assert_ran(readback, decoder)
    assert not readback["routes"]["cross_shot"]["consulted"] and not decoder.explain(1)["routes"]["cross_shot"]["consulted"]


@pytest.mark.parametrize("wide", [False, True], ids=["rows of two bits", "rows of sixteen bits and more"])
def test_the_int16_row_object_runs_from_its_least_row_length_on(wide: bool) -> None:
    matrix, probabilities, syndromes = sampled_problem(SURFACE)
    shot = next(row for row in syndromes if row.any())
    if not wide:
        matrix = np.eye(23, 24, dtype=np.uint8) + np.eye(23, 24, 1, dtype=np.uint8)
        probabilities, shot = [0.02] * 24, matrix[:, [3, 11]].sum(axis=1).astype(np.uint8)
    assert (matrix.sum(axis=1).max() >= 16) == wide
    try:  # orders drawn at random leave the node lane too few checks a wave, so the member kernel runs
        decoder = EnsembleBpDecoder(matrix, channel_probs=probabilities, max_iterations=4, ensemble_size=4, layered=False,
                                    precision="i16", collect_statistics=True, seed=7, axes=["horizontal"])
    except (RuntimeError, ValueError) as error:
        if not is_unavailable_isa_refusal(str(error)):
            raise
        pytest.skip(str(error))
    if not forced(decoder):
        pytest.skip("the int16 store is not forced on this configuration")
    readback = decoder.explain(1, entry_point="single")
    assert not readback["routes"]["node_lane"]["adopted"]
    decoder.decode(np.ascontiguousarray(shot))
    assert_ran(readback, decoder)
    vector = {"neon": {"Neon w8"}, "avx2": {"Avx2 w16"}, "avx512": {"Avx2 w16", "Avx512 w32"}}.get(ldpc.simd_backend())
    assert readback["effective_executor"] in (vector if wide and vector and not process_scalar_capped() else {"Scalar w1"})


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("policy", [TEAM, COHORT])
def test_the_int16_store_under_a_scalar_cap_names_its_scalar_form(axis, policy) -> None:
    decoder, shot = ensemble("i16", axis, _execution_policy=policy)
    decoder._set_backend_request("scalar")
    for shots in (1, 3):
        readback = decoder.explain(shots)
        assert readback["effective_executor_reason"] == INT16_SCALAR_ORACLE_REASON
        assert not readback["routes"]["cross_shot"]["consulted"] and (shots > 1 or readback["effective_executor"] == "Scalar w1")
    decoder.batch_decode(np.repeat(shot[None], 3 if policy == COHORT else 1, axis=0), num_threads=1)
    counters = counters_of(decoder)
    assert (route_name(counters), counters["auto_fallback_reason"]) == ("Scalar w1", INT16_SCALAR_ORACLE_REASON)


@pytest.mark.skipif(ldpc.simd_backend() != "avx2", reason="the AVX2-only host's declined node lane")
def test_an_avx2_host_names_why_the_f32_node_lane_does_not_run() -> None:
    matrix, probabilities, syndromes = sampled_problem(SURFACE)
    options = dict(max_iterations=4, ensemble_size=4, layered=True, seed=24301)
    decoder = DecodingPlan("vibe", "f32", options=options, repair=RepairOptions("lsd")).compile(
        matrix, channel_probs=probabilities, execution=ExecutionProfile(
            options={"collect_statistics": True, "_execution_policy": TEAM}))
    readback = decoder.explain(1, entry_point="single")
    node = readback["routes"]["node_lane"]
    assert node["consulted"] and not node["adopted"] and (readback["isa"], readback["lane_width"]) == ("avx2", 8)
    # the layers of this circuit do not fill two tiles of sixteen lanes
    assert ("the mean commuting wave is below twice the vector width" if f32_node_lane_object() in ("avx512", "avx2")
            else "the required SIMD ISA is unavailable to the node-lane backend") in node["reason"]
    decoder.decode(next(row for row in syndromes if row.any()))
    assert decoder.diagnostics["native"]["counters"]["node_lane_decline_reason"] == node["reason"]


# Single shots on a team of the members, and batches ---------------------------------------------------------------------


@pytest.mark.parametrize("circuit", [SURFACE, BB72, "superdense_uniform_d5_p1e-3"])
@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("policy", [TEAM, COHORT])
def test_an_ensemble_runs_an_object_of_the_table_or_says_why_not(policy, precision, axis, circuit) -> None:
    """A repair, and the way it solves its clusters, moves no route of BP. An int8 decoder times its node lane itself."""
    routes, sentence = (("cross_shot",), "auto_fallback_reason") if policy == COHORT else (
        (("node_lane", "edge", "intra_frame"), "node_lane_decline_reason") if axis == "horizontal"
        else (("vertical_wave",), "vertical_wave_decline_reason"))
    listed = {f"{row['isa'].capitalize()}{'NodeLane' if row['route'] == 'node_lane' else ''} w{row['lane_width']}"
              for row in ldpc.capabilities() if row["runtime_available"] and "ensemble" in row["used_by"]
              and row["precision"] == precision and row["route"] in routes and row["axis"] in (axis, "any")}
    ran = set()
    for name, options in (("EnsembleBpDecoder", {}), ("EnsembleBpOsdDecoder", {}), *(
            ("EnsembleBpLsdDecoder", {"_tail_solver": solver}) for solver in ensemble_native.SerialEnsembleTailSolver)):
        decoder, shot = ensemble(precision, axis, name, circuit, _execution_policy=policy, correction_limit=1, **options)
        decoder.decode(shot) if policy == TEAM else decoder.batch_decode(sampled_problem(circuit)[2][:64], num_threads=4)
        counters = counters_of(decoder)
        ran.add(route_name(counters))
        assert ran <= listed | {"Scalar w1"} and (route_name(counters) in listed or counters[sentence] or not listed), (name, ran)
    assert len(ran) == 1 or (policy, precision, axis) == (TEAM, "i8", "horizontal"), ran


# Batches --------------------------------------------------------------------------------------------------------------


def test_the_route_of_an_ensemble_batch_is_chosen_by_the_call() -> None:
    decoder, _ = ensemble("f32", ensemble_size=2)
    readback = decoder.explain(64)
    assert readback["effective_executor"] is None and not readback["object_prepared"]
    assert readback["routes"]["cross_shot"]["consulted"] and readback["routes"]["node_lane"]["reason"]
    assert decoder.explain(0)["effective_executor"] == "empty"


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("family", ["bp", "bp_lsd", "bp_osd"])
def test_a_batch_of_one_path_runs_the_instructions_that_explain_names(family, precision) -> None:
    matrix, probabilities, syndromes = sampled_problem(SURFACE)
    decoder = owner_plan(family, precision, options=dict(max_iterations=4)).compile(
        matrix, channel_probs=probabilities, execution=ExecutionProfile(num_threads=1))
    native, readback, single = decoder._decoder, decoder.explain(256), decoder.explain(1, entry_point="single")
    assert readback["object_prepared"] and readback["routes"]["bp"]["isa"] == readback["isa"]
    assert ("repair" in readback["routes"]) == (family != "bp")
    assert single["entry_point"] == "single" and ("intra_frame" in single["routes"]) == (precision in ("i16", "i8"))
    assert decoder.explain(12)["routes"] == native.explain(12, num_threads=1)["routes"]  # the thread count of the plan
    decoder.batch_decode(syndromes[:256])
    record = decoder.diagnostics["native"]
    assert not [key for key in record if key.startswith("_")]
    if precision in ("i16", "i8"):
        assert single["routes"]["intra_frame"]["isa"] == native._single_shot_backend
        assert record["last_batch_native_backend"] in (readback["isa"], None, "no-work")
    elif readback["isa"] != "scalar":
        assert record["last_flat_batch_used_native"]
        assert native._last_flat_batch_native_vector_bytes == VECTOR_BYTES[readback["isa"]]


@pytest.mark.parametrize("name", ["BpDecoder", "BpLsdDecoder"])
def test_explain_cuts_a_batch_as_the_call_does_at_every_thread_count(name) -> None:
    matrix, probabilities, syndromes = sampled_problem(SURFACE)
    rows = np.ascontiguousarray(syndromes[syndromes.any(axis=1)])
    decoder = decoder_named(name)(matrix, channel_probs=probabilities, max_iterations=8, precision="f32")
    if not decoder.explain(256)["routes"]["cross_shot"]["adopted"]:
        pytest.skip("no native vector batch on this host")
    for shots in (6, 7, 12, 24, 36, 48, 96):
        for threads in (1, 2, 3, 6):
            in_lanes = decoder.explain(shots, num_threads=threads)["routes"]["cross_shot"]["consulted"]
            decoder.batch_decode(rows[:shots], num_threads=threads)
            assert decoder._last_flat_batch_used_native == in_lanes, (shots, threads)


def test_int8_vertical_batches_run_in_lanes_past_rows_that_a_byte_can_index() -> None:
    listed = {(row["isa"], row["lane_width"]) for row in ldpc.capabilities() if row["runtime_available"]
              and (row["family"], row["precision"], row["route"]) == ("bp", "i8", "cross_shot")}
    if process_scalar_capped():
        listed = set()
    matrix, probabilities, syndromes = sampled_problem("superdense_uniform_d5_p1e-3")
    assert matrix.sum(axis=1).max() == 280
    shots = np.ascontiguousarray(syndromes[syndromes.any(axis=1)][:256])
    cross = ldpc.BpDecoder(matrix, channel_probs=probabilities, max_iterations=8, schedule="SerialVerticalBitwise",
                           precision="i8").explain(len(shots))["routes"]["cross_shot"]
    assert (cross["isa"], cross["lane_width"]) in listed if listed else not cross["adopted"]
    for members in (1, 8):
        decoder, _ = ensemble("i8", "vertical", circuit="superdense_uniform_d5_p1e-3", max_iterations=8, ensemble_size=members)
        decoder.batch_decode(shots, num_threads=1)
        counters = counters_of(decoder)
        ran = counters["selected_backend"].name.lower(), int(counters["selected_vector_width"])
        assert ran in listed if listed else ran[0] == "scalar"


def test_explain_refuses_a_shape_that_its_entry_does_not_take() -> None:
    matrix, probabilities, _ = sampled_problem(SURFACE)
    for decoder in (ldpc.BpDecoder(matrix, channel_probs=probabilities, max_iterations=2), ldpc.Vibe(surface_circuit()),
                    ldpc.Vibe(surface_circuit(), window=2)):
        for shots, entry in ((0, "single"), (2, "single"), (1, "stream")):
            with pytest.raises(ValueError, match="entry_point"):
                decoder.explain(shots, entry_point=entry)


# The compiled plan ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family, precision, options, expected", [
    ("bp", "f32", {}, "SerialHorizontalCheckwise"), ("bp", "i16", {}, "SerialHorizontalCheckwise"),
    ("bp", "i8", {}, "SerialHorizontalCheckwise"), ("ensemble_bp", "f32", {}, "SerialHorizontalCheckwise"),
    ("bp", "f32", dict(schedule="SerialVerticalBitwise"), "SerialVerticalBitwise"),
    ("bp", "f32", dict(layered=True), "SerialHorizontalCheckwise")])
def test_the_explanation_of_a_plan_names_its_schedule(family, precision, options, expected) -> None:
    matrix, probabilities, _ = sampled_problem(SURFACE)
    decoder = owner_plan(family, precision, options=dict(max_iterations=3, **options)).compile(
        matrix, channel_probs=probabilities)
    readback = decoder.explain(8)
    assert readback["inference"]["resolved_schedule"] == expected == readback["executors"][0]["schedule"]
    assert family != "bp" or decoder._decoder.schedule.name == expected
