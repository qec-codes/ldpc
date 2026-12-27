"""The settings that ``ldpc.Vibe`` chooses where a call names none.

Sector passing runs eight paths of three passes with an LSD-0 repair and 32 refinements, and a circuit without two sectors
the whole matrix with three settings. The recipes stand here as literals. A keyword replaces its part of the recipe. Where
both sectors carry observables, and where no split does, the paths follow the model.
"""
from __future__ import annotations

import functools
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

import ldpc
from ldpc import recommended
from ldpc._runtime import cpu_affinity as _cpu_affinity
from _circuits import both_sides_dem, circuit as packaged_circuit, circuit_syndromes, colour_only, sample, unclassified_circuit
from _helpers import (
    DecodingPlan, drain, ensemble_native, EnsembleBpLsdDecoder, ExecutionProfile, hamming74_pcm, int16_store_available,
    patch_sector_decoder, quantization_outcomes, RepairOptions, resolved_team_width, rows_and_flags, rows_and_routes,
    SectorDecoder, single_error_syndromes, skip_without_cuda, WindowOptions)
from _subprocess import run_ldpc_python

HAMMING = hamming74_pcm()
ONE_LAYER = np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)  # its two checks are disjoint
TWO_LAYERS = np.array([[1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 1, 1]], dtype=np.uint8)

#: What Vibe names on the whole matrix of a circuit without two sectors.
THREE = dict(max_iterations=5, min_sum_normalization=0.875, refinement=32)
SECTOR_RECIPE = dict(
    layered=True, min_sum_normalization=0.875, ensemble_size=8, prior_policy=["feedback", "hard_reweight"] * 4,
    hard_reweight_weight=0.75, proof="logical_sector", stop_at_first_valid=True, iterations_per_pass=[1, 2, 4],
    llr_history="round_minimum", refinement=32, precision="i16")
FOUR_PATHS = dict(SECTOR_RECIPE, ensemble_size=4, prior_policy=["feedback", "hard_reweight"] * 2)
#: CUDA takes the recipe on its own store.
CUDA_RECIPE = {key: value for key, value in SECTOR_RECIPE.items() if key != "precision"}


def matrix(pcm=HAMMING, **keywords):
    """Vibe on a matrix with the three settings."""
    return ldpc.Vibe(pcm, **{"channel_probs": 0.05, **THREE, **keywords})


def options(decoder) -> dict:
    return decoder.explain()["options"]


def note(decoder) -> str:
    return decoder.explain().get("note") or ""


@functools.lru_cache(maxsize=None)
def memory():
    return packaged_circuit("surface_uniform_d3_z_p1e-2")


@functools.lru_cache(maxsize=None)
def model_of(name: str = ""):
    from ldpc.sector import SectorModel

    return SectorModel.from_circuit(packaged_circuit(name) if name else memory())


def rounds_of(problem) -> np.ndarray:
    from ldpc.window import detector_rounds_from_coordinates

    return np.asarray(detector_rounds_from_coordinates(problem, time_coordinate=2))


def same_batch(got, want, shots) -> None:
    for a, b in zip(*(rows_and_routes(decoder.batch_decode(shots, details=True)) for decoder in (got, want))):
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# On a matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["greedy", "time_split_three"])
def test_a_circuit_without_two_sectors_decodes_its_whole_matrix_with_the_three_settings(name: str) -> None:
    circuit = unclassified_circuit(name)
    model = ldpc.dem.compile_dem(circuit)
    decoder = ldpc.Vibe(circuit)
    given = ldpc.Vibe(model.check_matrix, channel_probs=model.channel_probs, logical_observables=model.logical_observables, **THREE)
    for each in (decoder, given):
        assert isinstance(each, EnsembleBpLsdDecoder) and each.ensemble_size == 2
        assert {key: getattr(each, key) for key in THREE} == THREE
    assert note(decoder).startswith("whole matrix: no sector model") and decoder.configuration() == {}
    shots = circuit_syndromes(circuit, 300, seed=3)
    np.testing.assert_array_equal(decoder.batch_decode_correction(shots), given.batch_decode_correction(shots))
    named = ldpc.Vibe(circuit, max_iterations=7, min_sum_normalization=0.75, refinement=0, ensemble_size=3)
    assert (named.max_iterations, named.min_sum_normalization, named.refinement, named.ensemble_size) == (7, 0.75, 0, 3)
    full = ldpc.Vibe(circuit, method="full")
    assert (full.max_iterations, full.min_sum_normalization, full.refinement) == (30, 1.0, 0) and not note(full)


@pytest.mark.parametrize("keywords,words", [
    (dict(ensemble_size=0), "at least 1"), (dict(ensemble_size=True), "must be an integer"),
    (dict(ensemble_size="2"), "must be an integer"),
    *((dict(seed=seed), "seed must be") for seed in (2**64, 1.9, "7"))], ids=str)
def test_a_wrong_size_or_seed_is_refused(keywords, words) -> None:
    with pytest.raises(ValueError, match=words):
        matrix(**keywords)


@pytest.mark.parametrize("name", ["surface_uniform_d3_x_p1e-3", "bb72_uniform_d6_p1e-3_x", "superdense_uniform_d5_p1e-3"])
def test_a_matrix_decoder_satisfies_the_syndromes_of_each_code(name: str) -> None:
    case = sample(name)
    shots = case.syndromes[:16]
    decoder = matrix(case.pcm, channel_probs=case.channel_probs)
    assert decoder._effective_distinct_schedules == 2
    rows = decoder.batch_decode(shots, num_threads=2)
    np.testing.assert_array_equal(rows @ case.pcm.T & 1, shots)
    np.testing.assert_array_equal([decoder.decode(shot) for shot in shots], rows)


def test_a_matrix_takes_one_prior_or_one_a_column() -> None:
    shots = np.asarray(single_error_syndromes(HAMMING), dtype=np.uint8)
    rows = [matrix(channel_probs=priors).batch_decode(shots) for priors in (0.05, [0.05] * 7)]
    np.testing.assert_array_equal(rows[0], np.eye(7))
    np.testing.assert_array_equal(rows[1], np.eye(7))


@pytest.mark.parametrize("pcm,size,layers", [(ONE_LAYER, 2, 1), (TWO_LAYERS, 3, 2)], ids=["one layer", "two layers"])
def test_a_matrix_with_fewer_layer_orders_than_members_refuses_layers(pcm, size, layers) -> None:
    assert ldpc._core.layered_layer_count(pcm) == layers
    decoder = matrix(pcm, ensemble_size=size)
    assert (decoder.layered, decoder.ensemble_size) == (False, size)
    np.testing.assert_array_equal(np.asarray(decoder.decode(np.eye(len(pcm), dtype=np.uint8)[0])) @ pcm.T & 1, np.eye(len(pcm))[0])
    with pytest.raises(RuntimeError, match="distinct layer orders available from L"):
        matrix(pcm, ensemble_size=size, layered=True)


@pytest.mark.parametrize("precision", ["f32", "i16"])
def test_the_scalar_backend_word_and_the_process_cap_give_one_decoder(precision) -> None:
    if precision == "i16" and not int16_store_available():
        pytest.skip("the i16 store is unavailable on this CPU")
    code = f"""
import hashlib, warnings, numpy as np, ldpc
warnings.simplefilter("ignore")
pcm = np.array({HAMMING.tolist()}, np.uint8)
syndromes = ((np.random.default_rng(45).random((400, 7)) < 0.2).astype(np.uint8) @ pcm.T % 2).astype(np.uint8)
rows = ldpc.Vibe(pcm, channel_probs=0.05, max_iterations=5, precision={precision!r}, **NAMED)
rows = rows.batch_decode_correction(syndromes)
DIGEST = hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()
print(DIGEST)
"""
    here: dict = {}
    with warnings.catch_warnings():
        exec(code.replace("**NAMED", "backend='scalar'"), here)
    capped = run_ldpc_python(code.replace("**NAMED", ""), env=dict(os.environ, LDPC_SIMD_BACKEND="scalar"))
    assert capped.returncode == 0, capped.stderr
    assert capped.stdout.split()[-1] == here["DIGEST"]


@pytest.mark.parametrize("keyword,value", [
    ("collect_statistics", True), ("_node_lane_mode", ensemble_native.SerialEnsembleNodeLaneMode.Off),
    ("_chunk_byte_budget", ensemble_native.SerialEnsembleChunkByteBudget.Default),
    ("_tail_solver", ensemble_native.SerialEnsembleTailSolver.Serial), ("bits_per_step", 2), ("_candidate_tie_shift", 1)])
def test_an_option_of_the_matrix_ensemble_reads_back(keyword, value) -> None:
    assert getattr(matrix(**{keyword: value}), keyword) == value


def test_explicit_members_replace_the_generated_ones() -> None:
    for pcm, named in ((HAMMING, matrix(ensemble_size=3).members), (ONE_LAYER, matrix(ONE_LAYER).members)):
        decoder = matrix(pcm, _members=named)
        assert decoder.ensemble_size == len(named)
        assert [(m.axis, list(m.order)) for m in decoder.members] == [(m.axis, list(m.order)) for m in named]
    for beside in ({"ensemble_size": 2}, {"seed": 7}):
        with pytest.raises(ValueError, match="explicit members cannot be combined"):
            matrix(_members=named, **beside)


def test_the_repair_is_timed_only_where_statistics_are_asked_for() -> None:
    for statistics in (False, True):
        # Unnormalised min-sum leaves this syndrome to the repair.
        decoder = matrix(min_sum_normalization=1.0, collect_statistics=statistics)
        decoder.decode([1, 1, 1])
        assert decoder.lsd_invocations == 1 and (decoder.counters["repair_solve_seconds"] > 0.0) is statistics


def test_the_affinity_of_the_process_is_read_before_the_extension_loads() -> None:
    """The import order is the mechanism, so the order is pinned."""
    source = Path(__file__).resolve().parents[2].joinpath("python/ldpc/__init__.py").read_text(encoding="utf-8")
    assert source.index("from ._runtime import cpu_affinity") < source.index("from ._core import")
    startup = _cpu_affinity.STARTUP_CPUS
    assert startup is None or (startup and min(startup) >= 0)


def test_the_published_names() -> None:
    assert sorted(recommended.__all__) == ["BatchSize", "RefinementWarning", "Tuned", "TunedSetting", "batch_size", "tune"]
    assert issubclass(recommended.RefinementWarning, UserWarning)


# ---------------------------------------------------------------------------
# What is refused, and in which words
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind,keywords,error,words", [
    ("matrix", {}, ValueError, "^A check matrix needs its error probabilities: give channel_probs"),
    ("circuit", dict(ensemble_size=0), ValueError, "ensemble_size must be at least 1"),
    ("circuit", dict(channel_probs=0.01), ValueError,
     "^Vibe: channel_probs: the circuit or detector error model carries its priors: omit it$"),
    ("circuit", dict(error_rate=0.01), TypeError, "error_rate"),
    *(("unclassified", keywords, ValueError, f"^Vibe: {words}: the detectors do not split into two sectors, so the whole matrix "
       f"is decoded.*method='full'") for keywords, words in (
           (dict(backend="cuda"), "backend='cuda'"), (dict(repair="osd"), "repair='osd'"), (dict(repair=None), "repair=None"),
           (dict(window=2), "detector_rounds= and window="))),
    ("offset", {}, ValueError, "^Vibe: this circuit has a fault above probability 1/2"),
], ids=str)
def test_a_call_that_cannot_be_built_is_refused_before_a_device_is_touched(kind, keywords, error, words) -> None:
    if kind == "matrix":
        problem = HAMMING
    elif kind == "circuit":
        problem = memory()
    else:
        stim = pytest.importorskip("stim")
        problem = unclassified_circuit("greedy")
        if kind == "offset":  # a fault that flips a new observable alone: probability 0.1 and an offset of one
            qubit, observable = problem.num_qubits, problem.num_observables
            problem += stim.Circuit(f"R {qubit}\nX_ERROR(0.9) {qubit}\nM {qubit}\nOBSERVABLE_INCLUDE({observable}) rec[-1]")
            assert ldpc.dem.compile_dem(problem.detector_error_model()).logical_offset[observable] == 1
    with pytest.raises(error, match=words):
        ldpc.Vibe(problem, **keywords)


def test_a_model_that_names_colours_alone_is_refused() -> None:
    dem = colour_only(packaged_circuit("superdense_uniform_d5_p1e-3")).detector_error_model()
    with pytest.raises(ValueError, match="^Vibe: this detector error model cannot be split into its sectors without the circuit"):
        ldpc.Vibe(dem)


# ---------------------------------------------------------------------------
# On a problem with a sector model
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", [
    "superdense_uniform_d5_p1e-3", "bb72_uniform_d6_p1e-3_x", "bb90_uniform_d10_p3e-3_x",
    "bb144_uniform_d12_p1e-3_xz"])  # two sectors and one, one observable and up to twelve, to 1,728 detectors
def test_the_sector_recipe_is_one_on_every_code(name: str) -> None:
    model = model_of(name)
    one_sector = np.bincount(model.partition.labels, minlength=2).min() == 0
    path = dict(stop_at_first_valid_path=True) if one_sector else {}  # nothing to exchange: the first path that works wins
    assert recommended._sector_options(model, False, False)[0] == dict(SECTOR_RECIPE, **path)
    assert recommended._sector_options(model, False, True)[0] == CUDA_RECIPE
    assert recommended._sector_options(model, True, False)[0] == SECTOR_RECIPE


@pytest.mark.parametrize("name", ["superdense_uniform_d5_p1e-3", "bb72_uniform_d6_p1e-3_x"])
def test_vibe_on_a_circuit_is_the_decoder_that_the_recipe_names(name: str) -> None:
    circuit, model = packaged_circuit(name), model_of(name)
    path = {} if name[0] == "s" else dict(stop_at_first_valid_path=True)
    direct = SectorDecoder(model, **SECTOR_RECIPE, **path, **({} if path else dict(_commit_columns=b"")))
    for decoder in (ldpc.Vibe(circuit), ldpc.Vibe(model), ldpc.Vibe(circuit, refinement=32)):
        assert isinstance(decoder, SectorDecoder)
        assert {key: options(decoder)[key] for key in SECTOR_RECIPE} == SECTOR_RECIPE
        assert ("the first path that works wins" in note(decoder) and "two repairs run" in note(decoder)) is bool(path)
        same_batch(decoder, direct, circuit_syndromes(circuit, 300, seed=901))
    with quantization_outcomes() as found:
        ldpc.Vibe(circuit)
    assert found and all(owner["level"] == "info" for owner in found)  # its fraction loses nothing to speak of


def _on_a_device(build):
    skip_without_cuda()
    try:
        return build()
    except (RuntimeError, ValueError) as error:
        if any(text in str(error).lower() for text in ("no cuda-capable device", "driver version", "busy or unavailable")):
            pytest.skip(str(error))
        raise


@pytest.mark.parametrize("name", ["", "bb72_uniform_d6_p1e-3_x"], ids=["two sectors", "one sector"])
def test_cuda_builds_the_recipe_on_its_float_store(name: str) -> None:
    model = model_of(name)
    built = _on_a_device(lambda: ldpc.Vibe(model, backend="cuda"))
    assert options(built)["precision"] != "i16" and options(built)["refinement"] == 32
    assert ("each path is repaired" in note(built)) is bool(name)
    direct = SectorDecoder(model, **CUDA_RECIPE, backend="cuda", **({} if name else dict(_commit_columns=b"")))
    same_batch(built, direct, circuit_syndromes(packaged_circuit(name) if name else memory(), 64, seed=902))


def test_the_sector_route_reaches_cuda(monkeypatch) -> None:
    class Built:  # Vibe registers the type of every decoder it returns
        pass

    built = []
    monkeypatch.setattr(ldpc._decoders.vibe.Vibe, "_sector_passing",
                        staticmethod(lambda *a, **k: built.append(k["backend"]) or Built()))
    assert isinstance(ldpc.Vibe(model_of(), backend="cuda"), Built) and built == ["cuda"]


@pytest.mark.parametrize("keywords", [
    dict(iterations_per_pass=[1, 2, 1]), dict(prior_policy="feedback"), dict(refinement=8), dict(ensemble_size=4),
    dict(ensemble_size=4, prior_policy=["hard_reweight", "feedback"] * 2)], ids=str)
def test_a_keyword_replaces_that_part_of_the_sector_recipe(keywords) -> None:
    decoder = ldpc.Vibe(memory(), **keywords)
    expected = {**(FOUR_PATHS if "ensemble_size" in keywords else SECTOR_RECIPE), **keywords}
    assert {key: options(decoder)[key] for key in expected} == expected


def test_the_sector_recipe_at_another_precision_or_size() -> None:
    assert options(ldpc.Vibe(memory(), precision="f32"))["precision"] == "f32"
    for window in (False, True):
        assert recommended._sector_options(model_of(), window, False, size=4)[0] == FOUR_PATHS
        assert recommended._sector_options(model_of(), window, False, size=1)[0]["prior_policy"] == ["feedback"]


@pytest.mark.parametrize("keywords,repair,description", [
    (dict(axes="flooding", iterations_per_pass=[1, 2, 4]), "every_path", "one path"),
    (dict(ensemble_size=1), "every_path", "one path"),
    (dict(_failure_aggregate="first_two"), "rows: first_two", "the average of paths 0 and 1"),
    (dict(_failure_aggregate="combined"), "rows: combined, secs", "the combination of all paths")], ids=str)
def test_the_note_on_one_sector_names_the_repair_that_runs(keywords, repair, description) -> None:
    facts = ldpc.Vibe(model_of("bb72_uniform_d6_p1e-3_x"), **keywords).explain()
    assert facts["repair"] == repair and description in facts["note"] and "two repairs run" not in facts["note"]


#: Keywords of Vibe on the sector route.
_MERGED = [
    {}, {"iterations_per_pass": [2, 3, 1]}, {"prior_policy": "fixed_marginals"}, {"ensemble_size": 3}, {"ensemble_size": 8},
    {"repair": "osd"}, {"repair": None}, {"repair": None, "llr_history": "round_minimum"},
    {"stop_at_first_valid_path": False}, {"precision": "f32"}, {"seed": 5}, {"passes": 4, "iterations_per_pass": [1, 2, 4, 2]},
    {"prior_policy": ["feedback"] * 3}, {"ensemble_size": 2, "prior_policy": "hard_reweight", "iterations_per_pass": [1, 2, 1]},
]


@pytest.mark.parametrize("name", ["surface_uniform_d3_z_p1e-2", "superdense_uniform_d3_p1e-3", "bb72_uniform_d6_p1e-3_x", "both sides"])
@pytest.mark.parametrize("backend", ["auto", "cuda"])
def test_vibe_builds_the_sector_decoder_with_the_merged_recipe(name, backend, monkeypatch) -> None:
    """``_sector_passing_keywords`` is the merge that the plans read, and Vibe hands its answer on."""
    from ldpc.sector import SectorModel

    class Capture:
        def __init__(self, model, **keywords):
            self.keywords = keywords

        def explain(self, shots=0, entry_point="batch", num_threads=0):
            return {}

    model = SectorModel.from_dem(both_sides_dem(joined=True)) if name == "both sides" else model_of(name)
    patch_sector_decoder(monkeypatch, Capture)
    for case in _MERGED:
        named = dict(case)
        own = {key: named.pop(key) for key in ("ensemble_size", "repair", "precision", "seed") if key in named}
        built = ldpc.Vibe(model, backend=backend, **own, **named)
        merged, text = recommended._sector_passing_keywords(
            model, size=own.get("ensemble_size"), repair=own.get("repair", "lsd"), precision=own.get("precision"),
            seed=own.get("seed"), backend=backend, options=named)
        assert (built.keywords, built.explain().get("note")) == (merged, text), case
        assert merged.get("refinement") == (32 if own.get("repair", "lsd") == "lsd" else None), case


def test_a_named_size_or_a_named_list_sizes_the_cohort_of_a_window_recipe() -> None:
    for keywords, paths, policies in (({}, 8, ["feedback", "hard_reweight"] * 4), (dict(size=6), 6, ["feedback", "hard_reweight"] * 3),
                                      (dict(options={"prior_policy": ["feedback"] * 6}), 6, ["feedback"] * 6)):
        merged, _ = recommended._sector_passing_keywords(model_of(), window=True, **keywords)
        assert (merged["ensemble_size"], merged["prior_policy"]) == (paths, policies)


# ---------------------------------------------------------------------------
# A recipe in a decoding plan
# ---------------------------------------------------------------------------


def _compiled(plan, backend, **keywords):
    execution = ExecutionProfile(backend)
    build = lambda: plan.compile(model_of(), execution=execution, **keywords)
    return _on_a_device(build) if backend == "cuda" else build()


@pytest.mark.parametrize("paths", [8, 4])
@pytest.mark.parametrize("backend", ["auto", "cuda"])
def test_a_plan_with_a_recipe_decodes_and_streams_as_the_decoder_it_names(backend, paths) -> None:
    from ldpc.window import SlidingWindowDecoder

    skip_without_cuda(backend)
    model, rounds, shots = model_of(), rounds_of(memory()), circuit_syndromes(memory(), 16, seed=4)
    recipe, _note = recommended._sector_options(model, True, False, size=paths)
    window = WindowOptions(window=2, commit=1, rounds=int(rounds.max()) + 1)
    if backend == "cuda":
        with pytest.raises(ValueError, match="hard-reweight and per-path paths.*; omit precision"):
            _compiled(DecodingPlan("vibe", options={**recipe, "method": "sector_passing"}, window=window), backend,
                      detector_rounds=rounds)
        del recipe["precision"]
    own = dict(recipe, **({"backend": "cuda"} if backend == "cuda" else {}))
    for kind, beside in ((window, {"detector_rounds": rounds}), (None, {})):
        plan = DecodingPlan("vibe", options={**recipe, "method": "sector_passing"}, window=kind)
        assert "llr_history" not in plan.options and "precision" not in plan.options
        assert (plan.repair.llr_history, plan.precision) == ("round_minimum", recipe.get("precision"))
        compiled = _compiled(plan, backend, **beside)
        direct = (SectorDecoder(model, **own) if kind is None else
                  SlidingWindowDecoder._from_sector(model, rounds, window=2, commit=1, **own))
        assert compiled.explain(8)["logical"] is True
        rows, flags = rows_and_flags(compiled.batch_decode(shots, details=True))
        np.testing.assert_array_equal(rows, direct.batch_decode(shots))
        if kind is not None:
            for inner in compiled._decoder._inners:
                assert (options(inner)["proof"], options(inner)["llr_history"]) == ("logical_sector", "round_minimum")
            with compiled.start_stream(len(shots)) as session:
                final, final_flags, live = drain(session, shots, compiled._decoder.plan, rounds)
            for got, want in ((final, rows), (live, rows), (final_flags, flags)):
                np.testing.assert_array_equal(got, want)


def test_a_sector_plan_takes_one_precision_and_one_history() -> None:
    def plan(without: str = "", **keywords):
        recipe = {key: value for key, value in FOUR_PATHS.items() if key != without}
        return DecodingPlan("vibe", options={**recipe, "method": "sector_passing"}, **keywords)

    repair = RepairOptions("lsd", llr_history="round_minimum")
    assert plan() == plan("precision", precision="i16") == plan(precision="i16") == plan("llr_history", repair=repair) == plan(repair=repair)
    with pytest.raises(ValueError, match=r"options\['precision'\] = 'i16' conflicts with DecodingPlan\(precision='f32'\)"):
        plan(precision="f32")
    with pytest.raises(ValueError, match="hard-reweight and per-path paths.*; omit precision"):
        plan().compile(model_of(), execution=ExecutionProfile("cuda"))
    with pytest.raises(ValueError, match="a sector-route plan takes one history"):
        plan(repair=RepairOptions("lsd", llr_history="final"))
    with pytest.raises(ValueError, match="spell repair"):
        DecodingPlan("vibe", options={"llr_history": "round_minimum"}, repair=RepairOptions("lsd"))


# ---------------------------------------------------------------------------
# Models whose observables need both sectors, or that no split serves
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,p", [(name, p) for name in ("surface_twins_d3", "surface_twins_d3_z") for p in ("0.0001", "0.003")])
def test_a_circuit_that_no_split_serves_is_decoded_in_one_sector(name, p) -> None:
    """Two faults share their detectors and differ in the observable. Every path is soft and proves the whole syndrome,
    the cheapest proven candidate is published, and the decoder says why."""
    from ldpc.sector import SectorModel

    circuit = packaged_circuit(name, p=p)
    decoder = ldpc.Vibe(circuit)
    assert type(decoder).__name__ == "_SectorDecoder" and note(decoder) == recommended._SPLIT_NOTE
    assert list(decoder._model.partition.counts) == [circuit.num_detectors, 0]
    assert {key: options(decoder)[key] for key in ("proof", "stop_at_first_valid", "prior_policy")} == {
        "proof": "syndrome", "stop_at_first_valid": False, "prior_policy": ["feedback"] * 8}
    given = SectorModel.from_circuit(circuit, partition=np.zeros(circuit.num_detectors, np.uint8))
    same_batch(decoder, ldpc.Vibe(given), circuit_syndromes(circuit, 300, seed=7))
    windowed = ldpc.Vibe(circuit, detector_rounds=rounds_of(circuit), window=2)
    assert windowed.batch_decode(circuit_syndromes(circuit, 50, seed=7)).shape == (50, 1)


def test_an_observable_that_needs_both_sectors_is_decoded_on_the_whole_syndrome_at_every_door() -> None:
    """The parity of an X and a Z surface-code memory side by side: two sectors, soft paths, the lowest weight wins."""
    pytest.importorskip("sinter")
    from ldpc._sector import split
    from ldpc.sector import SectorModel
    from ldpc.sinter_decoder import SinterDecoder

    dem = both_sides_dem(joined=True)
    model = SectorModel.from_dem(dem)
    assert int(model._native.logical_sector) == -2 and not split._no_split_certifies(model.parents)
    shots = dem.compile_sampler(seed=7).sample(48)[0]
    for keywords in ({}, {"method": "sector_passing"}):
        worker = SinterDecoder(ldpc.Vibe, **keywords).compile_decoder_for_dem(dem=dem)
        predicted = worker.decode_shots_bit_packed(bit_packed_detection_event_data=np.packbits(shots, axis=1, bitorder="little"))
        np.testing.assert_array_equal(np.unpackbits(predicted, axis=1, bitorder="little")[:, :1],
                                      ldpc.Vibe(dem, **keywords).batch_decode(shots))
        for decoder in (ldpc.Vibe(dem, **keywords), ldpc.Vibe(model, **keywords), worker._decoder):
            assert type(decoder).__name__ == "_SectorDecoder" and decoder.model.partition.counts == (24, 24)
            assert {key: options(decoder)[key] for key in ("proof", "stop_at_first_valid", "prior_policy", "passes",
                                                           "iterations_per_pass")} == dict(
                proof="syndrome", stop_at_first_valid=False, prior_policy=["feedback"] * 8, passes=4, iterations_per_pass=[1, 2, 4, 2])
            assert note(decoder).startswith(recommended._SPLIT_NOTE)
    # A named first-valid selection publishes the lowest path that proves, and the note says so.
    first, given = (ldpc.Vibe(problem, stop_at_first_valid_path=True) for problem in (dem, model))
    assert options(first)["stop_at_first_valid_path"] is True
    assert note(first) == note(ldpc.Vibe(dem, _path_refill=True)) == recommended._SPLIT_FIRST_VALID_NOTE + recommended._BOTH_SIDES_NOTE
    np.testing.assert_array_equal(first.batch_decode(shots), given.batch_decode(shots))


#: Keywords, the passes and their limits where both sectors carry observables, and those elsewhere (None: the same).
_FOUR, _THREE = (4, [1, 2, 4, 2]), (3, [1, 2, 4])
_PASS_PLANS = [
    *((keywords, _FOUR, _THREE) for keywords in (
        {}, dict(ensemble_size=2), dict(ensemble_size=1), dict(_direction="sector_1_first"),
        dict(prior_policy="feedback"), dict(proof="syndrome"), dict(repair=None))),
    (dict(passes=3), _THREE, None), (dict(max_iterations=5), (4, [5] * 4), (3, [5] * 3)),
    (dict(max_iterations=5, ensemble_size=1), (4, [5] * 4), (3, [5] * 3)),
    (dict(iterations_per_pass=[3, 5, 2]), (3, [3, 5, 2]), None),
    (dict(passes=4, iterations_per_pass=[1, 2, 4, 4]), (4, [1, 2, 4, 4]), None),
    (dict(passes=5, max_iterations=2), (5, [2] * 5), None),
]


@pytest.mark.parametrize("name", ["both_sides", "one_side", "one_sector"])
def test_a_fourth_pass_runs_where_both_sectors_carry_observables_and_a_named_plan_is_the_callers(name) -> None:
    def plan(decoder):
        return options(decoder)["passes"], options(decoder)["iterations_per_pass"], list(decoder.pass_plan(0)["sectors"])

    dem = (both_sides_dem(joined=True) if name == "both_sides" else
           (memory() if name == "one_side" else packaged_circuit("surface_twins_d3")).detector_error_model())
    for keywords, both, elsewhere in _PASS_PLANS:
        decoder = ldpc.Vibe(dem, **keywords)
        passes, limits = both if name == "both_sides" or elsewhere is None else elsewhere
        count, read, sectors = plan(decoder)
        assert (count, read) == (passes, limits), keywords
        assert sectors == [sectors[0], 1 - sectors[0]] * (passes // 2) + [sectors[0]] * (passes % 2), keywords
        fourth = name == "both_sides" and elsewhere is not None
        assert note(decoder).endswith(recommended._BOTH_SIDES_NOTE) is fourth, keywords
        record = decoder.configuration()  # the named keywords alone, which build the same plan again
        assert set(record) == set(keywords)
        assert plan(ldpc.Vibe.from_configuration(dem, record)) == (count, read, sectors), keywords
    with pytest.raises(ValueError, match=r"^Vibe: passes=4 needs a BP budget of its own"):
        ldpc.Vibe(dem, passes=4)


def test_the_fourth_pass_decodes_alike_at_one_thread_on_a_team_and_in_a_batch() -> None:
    """The last pass moves answers, so the comparison reads it."""
    dem = both_sides_dem(8e-3, joined=True)
    shots = np.ascontiguousarray(dem.compile_sampler(seed=11).sample(4000)[0], np.uint8)
    decoder = ldpc.Vibe(dem)
    rows, details = decoder.batch_decode(shots, details=True, num_threads=1)
    started = decoder.counters["paths_started"]  # a path a settled shot cuts runs fewer than its four passes
    assert 3 * started < decoder.counters["passes_run"] <= 4 * started
    workers = 1
    for threads in (1, 8):
        for index in range(0, 600, 5):
            np.testing.assert_array_equal(decoder.decode(shots[index], num_threads=threads), rows[index])
            assert bool(decoder.last_result["valid"]) == bool(details.converged[index]), (threads, index)
            workers = max(workers, decoder.counters["workers_used"])
    # The path team, one worker a physical core, ran wherever the host grants one.
    assert workers > 1 or ldpc._core._one_worker_a_core(resolved_team_width(8)) == 1
    again, flags = ldpc.Vibe(dem, iterations_per_pass=[1, 2, 4, 2]).batch_decode(shots, details=True, num_threads=8)
    np.testing.assert_array_equal(again, rows)
    np.testing.assert_array_equal(flags.converged, details.converged)
    assert (ldpc.Vibe(dem, passes=3).batch_decode(shots) != rows).any()


def test_every_window_of_a_both_sided_problem_runs_the_four_passes() -> None:
    from ldpc.sector import SectorModel

    dem = both_sides_dem(4e-3)
    shots = np.ascontiguousarray(dem.compile_sampler(seed=3).sample(64)[0], np.uint8)
    for keywords, plan in (({}, _FOUR), (dict(ensemble_size=4), _FOUR), (dict(passes=3), _THREE),
                           (dict(max_iterations=2), (4, [2] * 4))):
        windowed = ldpc.Vibe(dem, detector_rounds=rounds_of(dem), window=2, **keywords)
        for inner in windowed._decoder._inners:
            assert (options(inner)["passes"], options(inner)["iterations_per_pass"]) == plan
        rows = windowed.batch_decode(shots, num_threads=1)
        np.testing.assert_array_equal(windowed.batch_decode(shots, num_threads=4), rows)
        np.testing.assert_array_equal([windowed.decode(shot) for shot in shots[:16]], rows[:16])
    merged, _ = recommended._sector_passing_keywords(SectorModel.from_dem(dem), window=True)
    assert (merged["passes"], merged["iterations_per_pass"], merged["ensemble_size"]) == (*_FOUR, 8)


# ---------------------------------------------------------------------------
# Hard paths: none may read the sector that carries the observables
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["superdense_uniform_d5_p3e-3", "surface_uniform_d5_z_p3e-3"])
@pytest.mark.parametrize("keywords", [
    {}, dict(_direction="alternate"), dict(_direction="sector_0_first"), dict(_direction="sector_1_first"),
    dict(_direction="ALTERNATE", ensemble_size=3), dict(passes=3, _direction="alternate", max_iterations=4),
    dict(passes=4, iterations_per_pass=[2, 1, 2, 4]), dict(passes=4, _direction="alternate", max_iterations=4),
    dict(passes=5, iterations_per_pass=[3, 5, 3, 4, 3], ensemble_size=4)], ids=str)
def test_no_hard_path_of_the_recipe_reads_the_sector_carrying_the_observables(name, keywords) -> None:
    """The native pass plan is the reference, on a circuit of each logical sector: a path is hard where the recipe says so
    and no pass of its plan reads that sector. The decoders of a window run the same policies."""
    circuit = packaged_circuit(name)
    decoder = ldpc.Vibe(circuit, **keywords)
    expected = []
    for path in range(options(decoder)["ensemble_size"]):
        plan = decoder.pass_plan(path)
        logical = plan["inferred_sector"]
        assert logical == int("_z_" in name)
        reads = any(not marginal and sector != logical for marginal, sector in zip(plan["marginal"], plan["sectors"]))
        expected.append("hard_reweight" if path % 2 and not reads else "feedback")
    policies = options(decoder)["prior_policy"]
    assert policies == expected and (keywords or policies == ["feedback", "hard_reweight"] * 4)
    windowed = ldpc.Vibe(circuit, detector_rounds=rounds_of(circuit), window=4, **{"ensemble_size": len(policies), **keywords})
    assert all(options(inner)["prior_policy"] == policies for inner in windowed._decoder._inners)
    same_batch(decoder, ldpc.Vibe(circuit, **keywords, prior_policy=policies), circuit_syndromes(circuit, 128, seed=5))


@pytest.mark.parametrize("keywords,policies", [
    ({}, ["feedback", "hard_reweight"]), (dict(_direction="alternate"), ["feedback"] * 2),
    (dict(passes=4, iterations_per_pass=[2, 1, 2, 4]), ["feedback"] * 2)], ids=["stock", "alternate", "passes=4"])
def test_the_policies_of_a_named_plan_are_one_rule_at_every_door(keywords, policies) -> None:
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder

    circuit = packaged_circuit("superdense_uniform_d5_p3e-3")
    dem, model = circuit.detector_error_model(), model_of("superdense_uniform_d5_p3e-3")
    resolved = [options(ldpc.Vibe(problem, **keywords)) for problem in (circuit, dem, model)]
    task, windows = (SinterDecoder(ldpc.Vibe, **keywords, **window).compile_decoder_for_dem(dem=dem) for window in ({}, dict(window=4)))
    resolved += [options(task._decoder), *(options(inner) for inner in windows._decoder._decoder._inners)]
    resolved += [recommended._sector_passing_keywords(
        model, window=window, backend="cuda", options={key.lstrip("_"): value for key, value in keywords.items()})[0]
        for window in (False, True)]
    for read in resolved:
        assert read["prior_policy"] == policies * (len(read["prior_policy"]) // 2)
    # A named policy is the caller's, whatever the plan reads.
    for named in (["feedback", "hard_reweight"] * 4, "hard_reweight"):
        assert options(ldpc.Vibe(circuit, **keywords, prior_policy=named))["prior_policy"] == named
