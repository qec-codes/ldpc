"""Windows on the public classes, and a two-sector model on them: each call is held to the private plan it stands for, written
out by hand, and to an anchor that no plan builds: one window over every round gives the rows of the call without a window."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import ldpc
from _circuits import circuit as packaged_circuit
from _helpers import CompiledPlan, DecodingPlan, ExecutionProfile, NO_CORRECTION, raised, RepairOptions, WindowOptions

stim = pytest.importorskip("stim")

from ldpc._decoders.composed import check_keywords, route_problem
from ldpc.dem import compile_dem
from ldpc.recommended import _sector_options
from ldpc.sector import SectorModel
from ldpc.window import detector_rounds_from_coordinates

BP = {"BpDecoder": None, "BpLsdDecoder": "lsd", "BpOsdDecoder": "osd"}
SINGLE = (*BP, "LsdDecoder", "OsdDecoder")
PREDICTIONS = ("batch_decode",)
BOTH = ("batch_decode", "batch_decode_correction")
SECTOR = {"method": "sector_passing"}


def problem_of(name: str, count: int = 120) -> SimpleNamespace:
    circuit = packaged_circuit(name)
    rounds = np.asarray(detector_rounds_from_coordinates(circuit, time_coordinate=2))
    return SimpleNamespace(
        circuit=circuit, dem=circuit.detector_error_model(decompose_errors=False), rounds=rounds, every=int(rounds.max()) + 1,
        model=SectorModel.from_circuit(circuit), matrices=compile_dem(circuit.detector_error_model(decompose_errors=False)),
        shots=np.ascontiguousarray(circuit.compile_detector_sampler(seed=23).sample(count), np.uint8))


@pytest.fixture(scope="module")
def d3() -> SimpleNamespace:
    return problem_of("superdense_uniform_d3_p3e-3")


def same(left, right, shots: np.ndarray, entries=BOTH) -> None:
    """The same rows and proofs from both on each entry, one shot at a time too."""
    for entry in entries:
        (rows, details), (want, proofs) = (getattr(d, entry)(shots, num_threads=1, details=True) for d in (left, right))
        np.testing.assert_array_equal(rows, want)
        np.testing.assert_array_equal(details.converged, proofs.converged)
        single = entry.removeprefix("batch_")
        for index in (0, 5, len(shots) - 1):
            np.testing.assert_array_equal(getattr(left, single)(shots[index]), want[index])


def on_matrix(plan: DecodingPlan, p, **more):
    return plan.compile(p.matrices.check_matrix, channel_probs=p.matrices.channel_probs,
                        logical_observables=p.matrices.logical_observables, detector_rounds=p.rounds, **more)


def repaired(method: str | None, **fields):
    return RepairOptions("none") if method is None else RepairOptions(method, **fields)


# A window of a class is the plan's window ----------------------------------------------------------------------------

#: (class, its keywords, the plan)
CLASS_WINDOWS = [
    ("BpDecoder", dict(max_iterations=8), dict(family="bp")),
    ("BpDecoder", dict(max_iterations=8, schedule="SerialVerticalBitwise"), dict(family="bp")),
    ("BpLsdDecoder", dict(max_iterations=8), dict(family="bp", repair=RepairOptions("lsd"))),
    ("BpLsdDecoder", dict(max_iterations=8, precision="i16"), dict(family="bp", precision="i16", repair=RepairOptions("lsd"))),
    ("BpLsdDecoder", dict(max_iterations=8, refinement=4, bits_per_step=2),
     dict(family="bp", repair=RepairOptions("lsd", refinement=4, bits_per_step=2))),
    ("BpOsdDecoder", dict(max_iterations=8), dict(family="bp", repair=RepairOptions("osd"))),
    ("BpOsdDecoder", dict(max_iterations=8, schedule="SingleScanFlooding"), dict(family="bp", repair=RepairOptions("osd"))),
    ("LsdDecoder", {}, dict(family="lsd")), ("LsdDecoder", dict(precision="f64"), dict(family="lsd", precision="f64")),
    ("OsdDecoder", {}, dict(family="osd")),
    *(("Vibe", dict(method="full", repair=method, max_iterations=6, ensemble_size=3, seed=5),
       dict(family="vibe", repair=repaired(method), options=dict(max_iterations=6, ensemble_size=3, seed=5)))
      for method in ("lsd", "osd", None))]


@pytest.mark.parametrize("name, keywords, plan", CLASS_WINDOWS, ids=lambda value: value if isinstance(value, str) else None)
@pytest.mark.parametrize("window, commit", [(2, 1), (3, 2)])
def test_a_window_of_a_class_is_the_window_of_its_plan(name, keywords, plan, window, commit, d3) -> None:
    cls, words = getattr(ldpc, name), dict(detector_rounds=d3.rounds, window=window, commit=commit, **keywords)
    options = {key: value for key, value in keywords.items() if key in ("max_iterations", "schedule")}
    reference = on_matrix(DecodingPlan(**{"options": options, **plan}, window=WindowOptions(window, commit)), d3)
    composed = cls(d3.circuit, **words)
    assert isinstance(composed, CompiledPlan) and composed._plan == reference._plan
    same(composed, reference, d3.shots)
    same(cls(d3.matrices.check_matrix, channel_probs=d3.matrices.channel_probs,
             logical_observables=d3.matrices.logical_observables, **words), reference, d3.shots)


@pytest.mark.parametrize("name, keywords", [
    *((name, dict(max_iterations=8, layered=layered)) for name in BP for layered in (None, True)), ("LsdDecoder", {}), ("OsdDecoder", {}),
    *(("Vibe", dict(method="full", repair=method, max_iterations=6, ensemble_size=3, seed=5)) for method in ("lsd", "osd", None))],
    ids=str)
def test_one_window_over_every_round_is_the_call_without_a_window(name: str, keywords: dict, d3) -> None:
    whole = getattr(ldpc, name)(d3.circuit, **keywords)
    full = getattr(ldpc, name)(d3.circuit, detector_rounds=d3.rounds, window=d3.every, **keywords)
    assert full.explain()["window"]["full"]
    same(full, whole, d3.shots)
    if name in BP:
        assert full._decoder._inners[0].layered == whole.layered


@pytest.mark.parametrize("name", BP)
def test_layers_from_an_iterator_order_every_window_and_every_update(name: str, d3) -> None:
    layers = [[k] for k in reversed(range(len(d3.rounds)))]
    whole = getattr(ldpc, name)(d3.circuit, max_iterations=4, layers=layers)
    full = getattr(ldpc, name)(d3.circuit, max_iterations=4, layers=(iter(layer) for layer in layers), detector_rounds=d3.rounds,
                               window=d3.every)
    same(full, whole, d3.shots)
    for decoder in (full, whole):
        decoder.update_channel_probs(0.02)
    same(full, whole, d3.shots)


@pytest.mark.parametrize("name", sorted(set(BP) - {"BpDecoder"}))
def test_a_two_sector_model_decodes_its_parents_as_one_matrix(name: str, d3) -> None:
    cls, plan = getattr(ldpc, name), dict(options={"max_iterations": 8}, repair=RepairOptions(BP[name]))
    built = cls(d3.model, max_iterations=8)
    assert isinstance(built, cls)
    same(built, DecodingPlan("bp", **plan).compile(d3.model), d3.shots)
    same(cls(d3.model, max_iterations=8, detector_rounds=d3.rounds, window=2),
         DecodingPlan("bp", **plan, window=WindowOptions(2)).compile(d3.model, detector_rounds=d3.rounds), d3.shots)
    same(ldpc.Vibe(d3.model, method="full", max_iterations=8, repair=BP[name], seed=3),
         DecodingPlan("vibe", options={"max_iterations": 8, "seed": 3, "ensemble_size": 2}, repair=RepairOptions(BP[name])).compile(
             d3.model), d3.shots)


# The words of a window ------------------------------------------------------------------------------------------------


def budget(cls) -> dict:
    return {} if cls in (ldpc.LsdDecoder, ldpc.Vibe) else dict(max_iterations=4)


@pytest.mark.parametrize("cls", [ldpc.BpDecoder, ldpc.BpLsdDecoder, ldpc.LsdDecoder, ldpc.Vibe])
def test_an_omitted_detector_rounds_is_time_coordinate_2_and_a_word_given_as_none_is_not_named(cls, d3) -> None:
    named = cls(d3.circuit, detector_rounds=d3.rounds, window=3, **budget(cls))
    for problem in (d3.circuit, d3.dem):
        same(cls(problem, window=3, **budget(cls)), named, d3.shots, PREDICTIONS)
    assert not isinstance(cls(d3.circuit, detector_rounds=None, window=None, commit=None, rounds=None, **budget(cls)), CompiledPlan)
    bare = stim.Circuit("X_ERROR(0.1) 0 1\nM 0 1\nDETECTOR(0, 0, 0) rec[-1]\nDETECTOR(1, 0) rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with pytest.raises(ValueError, match=rf"^{cls.__name__}: window=1 with no detector_rounds reads each detector's time coordinate "
                                         "2, and detector 1 lacks a finite time coordinate 2: pass the round of each detector"):
        cls(bare, window=1, **budget(cls))
    for problem, words, message in (
            (d3.matrices.check_matrix, dict(window=2, channel_probs=0.01),
             r"window given without detector_rounds: the window decoder takes detector_rounds and window \(.*detector_rounds_from_coordinates"),
            (d3.circuit, dict(detector_rounds=d3.rounds, commit=1), "detector_rounds, commit given without window"),
            (d3.circuit, dict(detector_rounds=d3.circuit.get_detector_coordinates(), window=3),
             "^detector_rounds takes a list with one round per detector, in detector order; got a dict$"),
            (d3.circuit, dict(_window_chunk_shots=8), "_window_chunk_shots given without detector_rounds and window")):
        with pytest.raises(TypeError, match=message):
            cls(problem, **words, **budget(cls))


#: (class, "circuit" or "matrix", keywords beside a window of two rounds, error, words)
REFUSED = [
    ("BpLsdDecoder", "matrix", dict(channel_llrs=[1.0]), ValueError, "BpLsdDecoder: channel_llrs beside a window: .* pass channel_probs"),
    ("BpDecoder", "circuit", dict(refinement=4), ValueError,
     r"BpDecoder: the keywords \['refinement'\] spell the repair; the repair is the class"),
    ("BpOsdDecoder", "circuit", dict(bits_per_step=2), ValueError, "BpOsdDecoder: .* requires an LSD-0 solver for bits_per_step$"),
    ("LsdDecoder", "circuit", dict(method="full"), ValueError,
     r"LsdDecoder: options \['method'\] choose the route of Vibe, not of family 'lsd'$"),
    ("Vibe", "circuit", dict(num_threads=4), TypeError,
     r"Vibe\(\) got an unexpected keyword 'num_threads': pass it to decode\(\) or batch_decode\(\)"),
    *(("Vibe", "circuit", dict(repair=None, **route, **words), ValueError, "repair|bits_per_step must be an integer")
      for route in ({}, dict(method="full"))
      for words in (dict(bits_per_step="four"), dict(bits_per_step=4), dict(_candidate_tie_shift=1), dict(llr_history="round_minimum"))),
    *(("Vibe", "circuit", dict(precision=precision, fractional_bits=count), ValueError, words) for precision, count, words in (
        (["f32"] * 8, 6, "needs an integer precision"), (["i16"] * 8, 4, "must be from 5 to 8 with precision='i16'"),
        (["i16", "i8"] * 4, 6, "must be from 0 to 3 with precision='i8'")))]


@pytest.mark.parametrize("name, problem, keywords, error, words", REFUSED)
def test_a_window_refuses_in_the_words_of_its_class(name, problem, keywords, error, words, d3) -> None:
    given = d3.circuit if problem == "circuit" else d3.matrices.check_matrix
    more = dict(max_iterations=4) if name in BP else {}
    with pytest.raises(error, match=words) as caught:
        getattr(ldpc, name)(given, detector_rounds=d3.rounds, window=2, **more, **keywords)
    private = ("DecodingPlan", "ExecutionProfile", "RepairOptions", "WindowOptions", "CompiledPlan")
    assert not any(word in str(caught.value) for word in private), str(caught.value)


@pytest.mark.parametrize("name", ["BpDecoder", "BpLsdDecoder", "LsdDecoder", "Vibe"])
def test_one_prior_stands_for_every_column_and_one_fraction_for_every_path(name: str, d3) -> None:
    words = dict(logical_observables=d3.matrices.logical_observables, detector_rounds=d3.rounds, window=2, **budget(getattr(ldpc, name)))
    single, listed = (getattr(ldpc, name)(d3.matrices.check_matrix, channel_probs=given, **words)
                      for given in (0.003, [0.003] * len(d3.matrices.channel_probs)))
    same(single, listed, d3.shots)
    if name == "Vibe":
        for store, count in (("i16", 6), ("i8", 2)):
            listed, single = (ldpc.Vibe(d3.circuit, precision=given, fractional_bits=count, window=2) for given in ([store] * 8, store))
            same(listed, single, d3.shots, PREDICTIONS)
        ldpc.Vibe(d3.circuit, precision=["i16", "f32"] * 4, fractional_bits=6, window=2)


def test_a_window_reads_back_its_plan_and_streams_the_rows_of_a_batch(d3) -> None:
    decoder = ldpc.BpLsdDecoder(d3.circuit, max_iterations=6, detector_rounds=d3.rounds, window=2, _window_chunk_shots=8)
    assert type(decoder).__name__ == "ComposedDecoder"  # the name of the private plan is in no repr
    record = decoder.explain()
    assert record["proof_scope"] == "syndrome" and decoder._plan.window.chunk_shots == decoder.diagnostics["native"]["chunk_shots"] == 8
    assert record["window"] == {"window": 2, "commit": 1, "rounds": d3.every, "count": decoder._decoder.plan.window_count, "full": False}
    assert decoder.diagnostics["native"]["device_bytes_held"] == 0
    with pytest.raises(ValueError):
        decoder.trim()  # a CPU window holds no device storage
    shots = d3.shots[:8]  # a stream holds at most one chunk
    predictions, details = decoder.batch_decode(shots, num_threads=1, details=True)
    with decoder.start_stream(len(shots), num_threads=1) as session:
        assert decoder.counters["threads"] == 1
        for index in range(d3.every):
            session.push_round(index, shots[:, d3.rounds == index])
            while session.decode_ready():
                session.pop_committed()
        streamed, proved = session.finish()
    np.testing.assert_array_equal(streamed, predictions)
    np.testing.assert_array_equal(proved, details.converged)


# The sector route -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("paths", [8, 4])
def test_a_sector_window_takes_the_window_recipe(paths: int, d3) -> None:
    named = {} if paths == 8 else {"ensemble_size": paths}
    options = {**_sector_options(d3.model, True, False, size=paths)[0], **SECTOR}
    composed = ldpc.Vibe(d3.circuit, detector_rounds=d3.rounds, window=2, **named)
    reference = DecodingPlan("vibe", options=options, window=WindowOptions(2)).compile(d3.model, detector_rounds=d3.rounds)
    same(composed, reference, d3.shots, PREDICTIONS)
    assert composed.explain()["proof_scope"] == "logical_sector" == reference._decoder.proof_scope
    with pytest.raises(ValueError, match=NO_CORRECTION):
        composed.batch_decode_correction(d3.shots)
    # One window over every round is the sector route at that recipe, with every path run. The recipe of a whole problem is the
    # same, but for its early stop.
    more = problem_of("superdense_uniform_d3_p3e-3", 8000).shots
    full = ldpc.Vibe(d3.circuit, detector_rounds=d3.rounds, window=d3.every, **named)
    want = DecodingPlan("vibe", options=options).compile(d3.model).batch_decode(more, num_threads=1)
    np.testing.assert_array_equal(full.batch_decode(more, num_threads=1), want)
    assert full.explain()["path_capacity"]["paths"] == paths
    every_path = ldpc.Vibe(d3.circuit, stop_at_first_valid_path=False, **named)
    np.testing.assert_array_equal(every_path.batch_decode(more, num_threads=1), want)


def test_a_sector_window_takes_named_keywords(d3) -> None:
    keywords = dict(ensemble_size=2, proof="syndrome", iterations_per_pass=[2, 3, 1])
    recipe = {"layered": True, "min_sum_normalization": 0.875, "prior_policy": ["feedback", "hard_reweight"],
              "hard_reweight_weight": 0.75, "stop_at_first_valid": True}
    plan = DecodingPlan("vibe", precision="i16", options={**SECTOR, **recipe, **keywords}, window=WindowOptions(2),
                        repair=RepairOptions("osd", llr_history="round_minimum"))
    same(ldpc.Vibe(d3.model, detector_rounds=d3.rounds, window=2, repair="osd", **keywords),
         plan.compile(d3.model, detector_rounds=d3.rounds), d3.shots)


#: What a sector plan runs where it names nothing; Vibe's recipe differs from each of them.
ENGINE = {"iterations_per_pass": [3, 5, 2], "min_sum_normalization": 1.0, "prior_policy": "feedback", "proof": "syndrome",
          "_stop_at_first_valid": False, "llr_history": "final", "refinement": 0}


@pytest.mark.parametrize("options, repair, named", [
    ({}, None, {}), ({}, RepairOptions("osd"), {"repair": "osd"}), ({}, RepairOptions("none"), {"repair": None}),
    # beside the round-minimum history and on hard paths the omitted store is float, int16 on the soft paths of a mixed cohort
    ({}, RepairOptions("lsd", llr_history="round_minimum"), {"llr_history": "round_minimum", "precision": "f32"}),
    ({"prior_policy": "hard_reweight"}, None, {"precision": "f32"}),
    ({"prior_policy": ["feedback", "hard_reweight"]}, None, {"precision": ["i16", "f32"]}),
    ({"ensemble_size": 2, "iterations_per_pass": [2, 3, 1]}, None, {})], ids=str)
def test_a_sector_plan_is_vibe_with_the_defaults_of_the_engine(options: dict, repair, named: dict, d3) -> None:
    reference = DecodingPlan("vibe", options={**SECTOR, **options}, repair=repair).compile(d3.model)
    composed = ldpc.Vibe(d3.model, **{**ENGINE, **options, **named, "stop_at_first_valid_path": False})  # a plan runs every path
    assert composed.explain()["options"] == reference._decoder.explain()["options"]
    same(composed, reference, d3.shots)


def test_the_defaults_of_the_engine_hold_in_a_window_and_on_one_sector_and_none_is_the_recipes(d3) -> None:
    same(ldpc.Vibe(d3.model, detector_rounds=d3.rounds, window=2, **ENGINE),
         DecodingPlan("vibe", options=SECTOR, window=WindowOptions(2)).compile(d3.model, detector_rounds=d3.rounds), d3.shots)
    circuit = packaged_circuit("bb72_uniform_d6_p1e-3_x")  # one sector holds every detector: the recipe stops at the first valid path
    one, shots = SectorModel.from_circuit(circuit), circuit.compile_detector_sampler(seed=23).sample(40).astype(np.uint8)
    engine = DecodingPlan("vibe", options=SECTOR).compile(one)
    assert ldpc.Vibe(one, **ENGINE).explain()["options"] != engine._decoder.explain()["options"]
    composed = ldpc.Vibe(one, **ENGINE, stop_at_first_valid_path=False)
    assert composed.explain()["options"] == engine._decoder.explain()["options"]
    same(composed, engine, shots)
    want = DecodingPlan("vibe", options=SECTOR).compile(d3.model)._decoder.explain()["options"]
    for key in ENGINE:
        assert ldpc.Vibe(d3.model, **{k: v for k, v in ENGINE.items() if k != key}).explain()["options"] != want, key


# The check of the Sinter parent, which has no problem yet ------------------------------------------------------------


@pytest.mark.parametrize("name, keywords", [
    ("BpDecoder", dict(max_iterations=4, max_iteration=4)), ("LsdDecoder", dict(layered=True)),
    ("BpLsdDecoder", dict(max_iterations=4, commit=1)), ("BpLsdDecoder", dict(max_iterations=4, method="nonsense")),
    ("BpLsdDecoder", dict(max_iterations=4, partition=[0, 1])), ("BpLsdDecoder", dict(window=0)),
    ("BpLsdDecoder", dict(window=2, commit=5)), ("BpLsdDecoder", dict(method="sector_passing", window=0)),
    ("BpLsdDecoder", dict(max_iterations=4, candidate_budget=1)), ("BpOsdDecoder", dict(max_iterations=4, candidate_budget=1)),
    *(("BpLsdDecoder", dict(max_iterations=4, refinement=value)) for value in (True, np.bool_(True), "4")),
    ("OsdDecoder", dict(window=2.5)),
    *(("Vibe", keywords) for keywords in (
        dict(method="full", max_iterations=4, partition=[0, 1]),
        dict(method="sector_passing", message_precision="i16", chunk_shots=4), dict(message_frac_bits=3, _cooperative_threads=64),
        dict(detector_rounds=[0, 1]),
        dict(method="sector_passing", max_iterations=4, iterations_per_pass=[1, 2, 4]),
        dict(ensemble_size=0, method="full", max_iterations=4),
        dict(window=2, rounds=0), dict(method="full", window=2, commit=5)))], ids=str)
def test_the_check_without_a_problem_refuses_as_the_class_does_on_a_model(name: str, keywords: dict, d3) -> None:
    cls, given = getattr(ldpc, name), dict(keywords)
    refusal = raised(lambda: check_keywords(cls, keywords, route_problem(cls, keywords)))
    assert keywords == given  # the caller's mapping is not changed
    assert refusal is not None and refusal == raised(lambda: cls(d3.dem, **keywords))
    if "refinement" in keywords:
        assert refusal[1] == f"{name}: refinement must be an integer; got {keywords['refinement']!r}"


@pytest.mark.parametrize("name, keywords, problem, supplied", [
    ("BpLsdDecoder", dict(max_iterations=4), "pcm", False), ("BpLsdDecoder", dict(method="full"), "pcm", False),
    ("BpLsdDecoder", dict(method="sector_passing"), "sector_model", False),
    ("BpOsdDecoder", dict(max_iterations=4, detector_rounds=[0, 1], window=2, commit=1), "pcm", False),
    ("BpLsdDecoder", dict(max_iterations=4, window=2), "pcm", True),  # the rounds come with each task
    ("BpLsdDecoder", dict(max_iterations=4, window=2), "pcm", False),  # or from its time coordinate 2
    ("LsdDecoder", {}, "pcm", False), ("OsdDecoder", {}, "pcm", False), ("Vibe", {}, None, False),
    ("Vibe", dict(method="sector_passing", ensemble_size=4), "sector_model", False),
    ("Vibe", dict(method="full", max_iterations=4, repair="osd"), "pcm", False),
    ("Vibe", dict(method="sector_passing", partition=[0, 1]), "sector_model", False),
    ("Vibe", dict(_tail_solver="Serial"), None, False)], ids=str)  # an omitted route may be the matrix one, which takes the hook
def test_the_check_names_the_problem_of_a_route_and_passes_a_valid_call(name, keywords, problem, supplied) -> None:
    cls, given = getattr(ldpc, name), dict(keywords)
    assert route_problem(cls, keywords) == problem
    check_keywords(cls, keywords, problem, rounds_supplied=supplied)
    assert keywords == given


# CUDA -----------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["BpLsdDecoder", "BpOsdDecoder"])
def test_on_cuda_a_window_is_the_window_of_its_plan(name: str, d3) -> None:
    from _helpers import sector_cuda_owner

    sector_cuda_owner(d3.model, interface_rule="minsum")  # skips without a device
    cuda = ExecutionProfile(backend="cuda")
    composed = getattr(ldpc, name)(d3.circuit, max_iterations=6, backend="cuda", detector_rounds=d3.rounds, window=2)
    same(composed, on_matrix(DecodingPlan("bp", options={"max_iterations": 6}, window=WindowOptions(2),
                                          repair=RepairOptions(BP[name])), d3, execution=cuda), d3.shots[:64])
    recipe = {**_sector_options(d3.model, True, True)[0], **SECTOR}
    same(ldpc.Vibe(d3.circuit, backend="cuda", detector_rounds=d3.rounds, window=2),
         DecodingPlan("vibe", options=recipe, window=WindowOptions(2)).compile(d3.model, detector_rounds=d3.rounds, execution=cuda),
         d3.shots[:64], PREDICTIONS)
