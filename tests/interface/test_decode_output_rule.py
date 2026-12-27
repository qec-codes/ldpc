"""What a call returns, by one rule on every route.

``decode`` and ``batch_decode`` return the observable predictions where the decoder has observables, and the corrections
where it has none; ``decode_correction`` and ``batch_decode_correction`` always return the corrections. A prediction is
the observable matrix times the correction over GF(2). ``details=True`` adds one ``BatchDetails``, whose ``converged`` says of
each shot whether its correction satisfies the syndrome; a field the route has nothing for is ``None``.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _circuits import parent_matrices, surface_circuit, surface_sample
from _helpers import (all_syndromes, chain_problem, decoder_named, DecodingPlan, ExecutionProfile, int16_store_available,
                      packed_logical, RepairOptions, row_and_flag, SectorDecoder, WindowOptions)
from ldpc.sector import SECTOR_ROUTES, SectorModel
from ldpc.window import SlidingWindowDecoder, _SlidingWindowPlan

stim = pytest.importorskip("stim")
CUDA = "cuda" in ldpc._decoder_support_matrix()["BpDecoder"]
needs_cuda = pytest.mark.skipif(not CUDA, reason="optional CUDA build is disabled")
UNRESOLVED = SECTOR_ROUTES.index("unresolved")


def model_of(text: str, partition) -> SectorModel:
    return SectorModel._from_dem(stim.DetectorErrorModel(text), partition=partition, decomposition="parent")


# The eight classes on a matrix ---------------------------------------------------------------------------------------

REPAIR_ONLY = ("OsdDecoder", "LsdDecoder")
CLASSES = {
    "BpDecoder": dict(max_iterations=4), "OsdDecoder": {}, "LsdDecoder": {}, "BpOsdDecoder": dict(max_iterations=4),
    "BpLsdDecoder": dict(max_iterations=4),
    **{name: dict(max_iterations=4, ensemble_size=2, member_cutoff="complete_round")
       for name in ("EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder")}}


@pytest.fixture(scope="module")
def surface():
    """A distance-3 model at an error rate where BP fails and clusters merge, and 49 syndromes, the first of them zero."""
    matrices, syndromes, _ = surface_sample(distance=3, shots=48, seed=17, p=0.08)
    return matrices, np.vstack([np.zeros_like(syndromes[:1]), syndromes])


def observables_of(width: str, matrices) -> np.ndarray:
    """The model's own observable, or random rows over the same bits, more than one word of them."""
    if width == "real1":
        return np.asarray(matrices.logical_observables, np.uint8)
    rows, seed = {"wide6": (6, 101), "over64": (70, 202)}[width]
    return (np.random.default_rng(seed).random((rows, matrices.check_matrix.shape[1])) < 0.25).astype(np.uint8)


@pytest.mark.parametrize("name, precision, width", [
    (name, precision, width) for name in CLASSES for precision in ("f32", "f64", "i16", "i8")
    for width in (("real1", "wide6", "over64") if precision[0] == "f" else ("wide6",))
    if precision[0] == "f" or name not in REPAIR_ONLY])
def test_a_class_returns_the_projection_with_observables_and_the_correction_without(name, precision, width, surface) -> None:
    if precision == "i16" and name.startswith("Ensemble") and not int16_store_available():
        pytest.skip("the int16 serial-ensemble object is unavailable in this build or CPU")
    matrices, syndromes = surface
    observables = observables_of(width, matrices)

    def build(**observed):
        return decoder_named(name)(matrices.check_matrix, precision=precision, channel_probs=matrices.channel_probs,
                                   **CLASSES[name], **observed)

    plain, observed = build(), build(logical_observables=observables)
    assert not plain.has_logical_observables and observed.has_logical_observables

    def one_by_one(decoder, entry):
        shots = [(entry(syndrome=row), decoder.converged, getattr(decoder, "bp_converged", None), getattr(decoder, "iter", None))
                 for row in syndromes]
        return [np.array(column) for column in zip(*shots)]

    corrections, proved, bp_proved, iterations = one_by_one(plain, plain.decode)
    np.testing.assert_array_equal(proved, (corrections @ matrices.check_matrix.T % 2 == syndromes).all(axis=1))
    if name in ("BpDecoder", "EnsembleBpDecoder"):
        assert proved[0] and not proved.all()  # the shots that a solver repairs in the other classes
    else:
        assert proved.all() and (name in REPAIR_ONLY or not bp_proved.all())
    predictions = corrections @ observables.T % 2
    assert predictions.any()
    for decoder, single, batch, want in (
            (plain, "decode_correction", "batch_decode", corrections), (observed, "decode", "batch_decode", predictions),
            (observed, "decode_correction", "batch_decode_correction", corrections),
            (plain, "decode", "batch_decode_correction", corrections)):
        rows, flags, *_ = one_by_one(decoder, getattr(decoder, single))
        np.testing.assert_array_equal(rows, want)
        np.testing.assert_array_equal(flags, proved)
        for threads in (1, np.int64(2), 4):
            np.testing.assert_array_equal(getattr(decoder, batch)(syndromes, num_threads=threads), want)
            rows, details = getattr(decoder, batch)(syndromes, num_threads=threads, details=True)
            np.testing.assert_array_equal(rows, want)
            np.testing.assert_array_equal(details.converged, proved)
            assert type(details) is ldpc.BatchDetails and details.converged.dtype == np.bool_ and details.route is None
            if name in REPAIR_ONLY:
                assert details.iterations is None
            else:
                np.testing.assert_array_equal(details.iterations, iterations)
            if name.startswith("Ensemble"):  # -1 where no member's own correction satisfies the syndrome
                np.testing.assert_array_equal(details.selected_member >= 0, proved if name == "EnsembleBpDecoder" else bp_proved)
            else:
                assert details.selected_member is None
    packed = np.packbits(syndromes, axis=1, bitorder="little")
    for threads in (1, 2, 4):
        for decoder, want in ((observed, predictions), (plain, corrections)):
            np.testing.assert_array_equal(packed_logical(decoder, packed, num_threads=threads),
                                          np.packbits(want, axis=1, bitorder="little"))


@pytest.mark.parametrize("name", [name + precision for name in CLASSES for precision in ("@f32", "@f64")]
                         + ["BpDecoder@i16", "BpDecoder@i8"])
def test_the_observables_are_a_matrix_over_the_bits_of_the_problem(name) -> None:
    matrix, observables = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], np.uint8), np.array([[1, 0, 0, 1], [0, 1, 0, 0]], np.uint8)

    def build(**given):
        return decoder_named(name)(matrix, channel_probs=0.1, **CLASSES[name.partition("@")[0]], **given)

    assert (build().has_logical_observables, build().logical_count) == (False, 0)
    for form in (observables, ldpc.PCM(2, 4, [0, 2, 3], [0, 3, 1])):
        decoder = build(logical_observables=form)
        assert (decoder.has_logical_observables, decoder.logical_count) == (True, 2)
        assert [decoder.decode(row).tolist() for row in ([0, 0, 0], [1, 0, 0])] == [[0, 0], [1, 0]]
    for width in (3, 5):
        with pytest.raises(RuntimeError, match="bit_count"):
            build(logical_observables=np.ones((2, width), np.uint8))
    with pytest.raises(ValueError, match="at least one row"):
        build(logical_observables=np.empty((0, 4), np.uint8))


@needs_cuda
@pytest.mark.parametrize("name, precision", [(name, precision) for name in CLASSES for precision in ("f32", "i16")
                                             if precision == "f32" or name not in REPAIR_ONLY])
def test_a_cuda_class_follows_the_same_rule(name, precision, surface) -> None:
    matrices, syndromes = surface
    observables = observables_of("wide6", matrices)
    plain, observed = (decoder_named(name)(matrices.check_matrix, backend="cuda", precision=precision,
                                           channel_probs=matrices.channel_probs, **CLASSES[name], **given)
                       for given in ({}, {"logical_observables": observables}))
    corrections = plain.batch_decode(syndromes)
    assert type(corrections) is np.ndarray and corrections.shape == (len(syndromes), matrices.check_matrix.shape[1])
    iterations = observed.batch_decode(syndromes, details=True)[1].iterations
    for decoder, single, batch, want in ((observed, "decode", "batch_decode", corrections @ observables.T % 2),
                                         (observed, "decode_correction", "batch_decode_correction", corrections),
                                         (plain, "decode_correction", "batch_decode_correction", corrections)):
        assert type(getattr(decoder, batch)(syndromes)) is np.ndarray
        np.testing.assert_array_equal(getattr(decoder, batch)(syndromes), want)
        np.testing.assert_array_equal([getattr(decoder, single)(row) for row in syndromes], want)
        rows, details = getattr(decoder, batch)(syndromes, details=True)
        np.testing.assert_array_equal(rows, want)
        assert type(details) is ldpc.BatchDetails and details.route is None
        assert details.converged is None or details.converged.shape == (len(syndromes),)
        assert details.selected_member is None or name.startswith("Ensemble")
        if name in REPAIR_ONLY:
            assert details.iterations is None and details.converged.dtype == np.bool_
        elif decoder is observed:
            np.testing.assert_array_equal(details.iterations, iterations)
            assert iterations.shape == (len(syndromes),) and iterations.dtype == np.int32


# The routes on a circuit, a model or a window, and compiled plans ------------------------------------------------------

CHAIN_L = np.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], np.uint8)
CYCLE = np.eye(7, dtype=np.uint8) | np.roll(np.eye(7, dtype=np.uint8), 1, axis=1)  # one syndrome in two has no solution
CYCLE_L = np.array([[1, 0, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 0, 1]], np.uint8)
SECTOR = dict(method="sector_passing", interface_rule="minsum", ensemble_size=2, passes=3, iterations_per_pass=[2, 3, 1],
              layered=False)
#: Six detectors over three rounds; two mechanisms are certain, one of them without a detector, and one never fires.
ROUNDS_MODEL = """error(0.8) D0 D1 L0
    error(0.12) D0 D2 L0\nerror(0.09) D2 D4 L1\nerror(0.04) D4 L0\nerror(0.11) D1 D3 L1\nerror(0.08) D3 D5 L0
    error(0.06) D5 L1\nerror(0.13) D2 L0\nerror(0.75) L1\nerror(1) D0 L0\nerror(0) D1 L1"""


def cycle_window(observed: bool, backend: str):
    given = {"logical_observables": CYCLE_L} if observed else {}
    decoder = SlidingWindowDecoder(
        _SlidingWindowPlan(CYCLE, range(7), window=7),
        lambda pcm, p: ldpc.BpLsdDecoder(pcm, channel_probs=p, max_iterations=7, backend=backend, **given),
        channel_probs=[0.1] * 7, **given)
    return decoder, all_syndromes(7), CYCLE, CYCLE_L


def chain(observed: bool, build):
    matrix, probabilities, syndromes = chain_problem()
    given = {"logical_observables": CHAIN_L} if observed else {}
    return build(matrix, channel_probs=probabilities, **given), syndromes, matrix, CHAIN_L


def compiled(plan, backend: str, **rounds):
    options = {"chunk_shots": 3, "use_cuda_graph": True} if backend == "cuda" else {}
    return lambda problem, **given: plan.compile(problem, execution=ExecutionProfile(backend, 1, options=options),
                                                 **rounds, **given)


def rounds_model(build):
    model = model_of(ROUNDS_MODEL, [0, 1, 0, 1, 0, 1])
    return build(model), all_syndromes(6), *parent_matrices(model)


def memory(observed_model: bool, build):
    circuit = surface_circuit(p=1e-2)
    model = SectorModel.from_circuit(circuit)
    shots = circuit.compile_detector_sampler(seed=7).sample(48).astype(np.uint8)
    return build(model if observed_model else circuit), shots, *parent_matrices(model)


#: Each route: a builder of ``(decoder, syndromes, check matrix, observable matrix)``, with or without observables.
MATRIX_ROUTES = {
    "Vibe": lambda observed, backend: chain(observed, lambda h, **k: ldpc.Vibe(h, max_iterations=3, backend=backend, **k)),
    "class window": lambda observed, backend: chain(observed, lambda h, **k: ldpc.BpLsdDecoder(
        h, max_iterations=3, backend=backend, detector_rounds=range(4), window=3, commit=2, **k)),
    "window over a class": cycle_window,
    "plan": lambda observed, backend: chain(observed, compiled(DecodingPlan("lsd"), backend)),
    "plan with a repair": lambda observed, backend: chain(observed, compiled(
        DecodingPlan("bp", repair=RepairOptions("lsd"), options={"max_iterations": 3}), backend)),
    "plan with a window": lambda observed, backend: chain(observed, compiled(
        DecodingPlan("lsd", window=WindowOptions(3, chunk_shots=3)), backend, detector_rounds=range(4)))}
SECTOR_ROUTES_ = {
    "Vibe of a circuit": lambda backend: memory(False, lambda c: ldpc.Vibe(c, ensemble_size=2, proof="syndrome", backend=backend)),
    "Vibe of a circuit in windows": lambda backend: memory(False, lambda c: ldpc.Vibe(
        c, window=2, proof="syndrome", backend=backend)),
    "sector decoder": lambda backend: memory(True, lambda m: SectorDecoder(m, ensemble_size=2, backend=backend)),
    "sector plan": lambda backend: rounds_model(compiled(DecodingPlan("vibe", options=SECTOR), backend)),
    "sector plan with a window": lambda backend: rounds_model(compiled(
        DecodingPlan("vibe", options=SECTOR, window=WindowOptions(2, chunk_shots=3)), backend, detector_rounds=[0, 0, 1, 1, 2, 2]))}


def check_rule(route: str, observed: bool, backend: str) -> None:
    (decoder, syndromes, checks, observables), (other, *_) = (route_of(route, observed, backend) for _ in range(2))
    corrections = np.array([other.decode_correction(row) for row in syndromes])
    proved = (corrections @ checks.T % 2 == syndromes).all(axis=1)
    assert corrections.shape == (len(syndromes), checks.shape[1])
    predictions = corrections @ observables.T % 2 if observed else corrections
    assert predictions.any() and proved.any()
    for method, want in (("decode", predictions), ("decode_correction", corrections)):
        for count in (0, 1, 7, len(syndromes)):
            rows = getattr(decoder, "batch_" + method)(syndromes[:count], num_threads=np.int64(0))
            assert type(rows) is np.ndarray and rows.dtype == np.uint8
            np.testing.assert_array_equal(rows, want[:count])
            rows, details = getattr(decoder, "batch_" + method)(syndromes[:count], details=True)
            np.testing.assert_array_equal(rows, want[:count])
            assert type(details) is ldpc.BatchDetails and details.converged.dtype == np.bool_
            np.testing.assert_array_equal(details.converged, proved[:count])
            if details.route is not None:
                np.testing.assert_array_equal(details.route != UNRESOLVED, proved[:count])
        for index in range(0, len(syndromes), 5):
            np.testing.assert_array_equal(getattr(decoder, method)(syndromes[index]), want[index])
            assert decoder.converged == proved[index] if hasattr(decoder, "converged") else True
    if "plan" in route:
        for correction in (False, True):  # explain prices the entry it names
            record = decoder.explain(7, correction=correction)
            assert record["correction"] is correction and record["logical"] is (observed and not correction)
        with pytest.raises(TypeError, match="correction must be a bool"):
            decoder.explain(correction=1)


CASES = [(route, observed) for routes, given in ((MATRIX_ROUTES, (True, False)), (SECTOR_ROUTES_, (True,)))
         for route in routes for observed in given]
ON_CUDA = ("plan", "plan with a window", "sector plan", "sector plan with a window")


def route_of(route: str, observed: bool, backend: str = "scalar"):
    return MATRIX_ROUTES[route](observed, backend) if route in MATRIX_ROUTES else SECTOR_ROUTES_[route](backend)


@pytest.mark.parametrize("route, observed, backend", [(*case, "scalar") for case in CASES] + [
    pytest.param(*case, "cuda", marks=needs_cuda) for case in CASES if case[0] in ON_CUDA])
def test_a_route_returns_predictions_with_observables_and_corrections_without(route: str, observed: bool, backend: str) -> None:
    check_rule(route, observed, backend)


@pytest.mark.parametrize("route, observed", CASES)
def test_a_batch_takes_its_thread_count_by_keyword_and_details_as_a_bool(route: str, observed: bool) -> None:
    decoder, syndromes, *_ = route_of(route, observed)
    for batch in (decoder.batch_decode, decoder.batch_decode_correction):
        for value in (1, 0, np.True_, "yes", None):
            with pytest.raises(TypeError, match="details must be a bool|incompatible function arguments"):
                batch(syndromes[:3], details=value)
        with pytest.raises(TypeError):
            batch(syndromes[:3], 1)
        with pytest.raises(ValueError, match="num_threads must be non-negative"):
            batch(syndromes[:3], num_threads=-1)


@pytest.mark.parametrize("build", (
    lambda model: SectorDecoder(model, axes="horizontal", ensemble_size=2, passes=2, iterations_per_pass=[1, 1], repair="osd"),
    lambda model: DecodingPlan("lsd").compile(model, execution=ExecutionProfile(backend="scalar", num_threads=1))),
    ids=("sector decoder", "plan"))
def test_a_model_without_observables_gives_the_correction(build) -> None:
    decoder = build(model_of("error(0.1) D0\nerror(0.01) D1\nerror(0.1) D0 D1", [0, 0]))
    rows = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.uint8)
    want = decoder.batch_decode_correction(rows)
    np.testing.assert_array_equal(want @ np.array([[1, 0], [0, 1], [1, 1]]) % 2, rows)
    np.testing.assert_array_equal(decoder.batch_decode(rows), want)
    np.testing.assert_array_equal([decoder.decode(row) for row in rows], want)


@pytest.mark.parametrize("backend", ["scalar", pytest.param("cuda", marks=needs_cuda)])
def test_an_observable_that_a_certain_error_flips_is_predicted_flipped(backend: str) -> None:
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", ensemble_size=2))
    decoder = plan.compile(model_of("error(0.1) D0\nerror(1) L0", [0]), execution=ExecutionProfile(backend=backend))
    rows, details = decoder.batch_decode(np.array([[0], [1]], np.uint8), details=True)
    assert rows.tolist() == [[1], [1]] and details.converged.tolist() == [True, True]


@pytest.mark.parametrize("spelling", ["logical_sector", "LogicalSector", "LOGICAL_SECTOR", "logicalsector"])
def test_a_decoder_that_solves_the_observables_sector_alone_predicts_and_joins_a_correction(spelling: str) -> None:
    circuit = surface_circuit(p=1e-3)
    model = SectorModel.from_circuit(circuit)
    shots = circuit.compile_detector_sampler(seed=7).sample(8).astype(np.uint8)
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", ensemble_size=2, proof=spelling))
    assert plan.options["proof"] == "logical_sector"
    whole = ldpc.Vibe(circuit, ensemble_size=2, proof="syndrome").batch_decode(shots)
    scoped = plan.compile(model)
    for decoder in (scoped, ldpc.Vibe(circuit, ensemble_size=2, proof=spelling), SectorDecoder(model, ensemble_size=2, proof=spelling)):
        np.testing.assert_array_equal(decoder.batch_decode(shots), whole)
        np.testing.assert_array_equal(decoder.decode(shots[0]), whole[0])
        corrections, details = decoder.batch_decode_correction(shots, details=True)
        assert corrections.shape == (len(shots), model.parent_count) and details.converged.all()
        np.testing.assert_array_equal(decoder.decode_correction(shots[0]), corrections[0])
    with pytest.raises(ValueError, match="^num_threads must be non-negative$"):  # another error of the call comes first
        scoped.batch_decode_correction(shots, num_threads=-1)
    assert [scoped.explain(len(shots), correction=word)["logical"] for word in (True, False)] == [False, True]
    with pytest.raises(ValueError, match="proof='logical_sector' solves the sector of the observables: compile it on a problem "
                                         "with observables"):
        plan.compile(model_of("error(0.1) D0\nerror(0.01) D1\nerror(0.1) D0 D1", [0, 0]))


def test_a_shot_reports_its_own_proof_when_another_call_follows_it(monkeypatch) -> None:
    """Another call lands on the plan's decoder right after each native call."""
    decoder = DecodingPlan("vibe", options=dict(SECTOR, ensemble_size=1)).compile(model_of("error(0.1) D0 D1 L0", [0, 1]))
    unresolved, valid = np.array([1, 0], np.uint8), np.array([1, 1], np.uint8)
    runner = decoder._runner
    decode, native = runner.decode, runner._batch_pair

    def interleaved(*args, **kwargs):
        result = native(*args, **kwargs)
        decode(valid)
        return result

    monkeypatch.setattr(runner, "_batch_pair", interleaved)
    assert row_and_flag(decoder.batch_decode, valid)[1] is True
    assert row_and_flag(decoder.batch_decode, unresolved)[1] is False


def test_a_window_over_every_round_runs_a_call_as_explain_prices_it() -> None:
    """It hands its inner decoder the whole call where every shot's proof is the inner's own, and chunks otherwise."""
    circuit = surface_circuit(p=0.01)
    rounds = [int(c[2]) for _, c in sorted(circuit.get_detector_coordinates().items())]
    window = WindowOptions(max(rounds) + 1, chunk_shots=4)
    shots = circuit.compile_detector_sampler(seed=3).sample(6).astype(np.uint8)
    model = SectorModel.from_circuit(circuit)
    checks, observables = parent_matrices(model)
    sector = dict(method="sector_passing", ensemble_size=2)
    for plan, problem, keywords, whole in (
            (DecodingPlan("vibe", options=dict(sector, proof="logical_sector"), window=window), model, {}, True),
            (DecodingPlan("vibe", options=sector, window=window), model, {}, False),
            (DecodingPlan("bp", repair=RepairOptions("lsd"), options=dict(max_iterations=5), window=window), checks,
             dict(channel_probs=[0.01] * checks.shape[1], logical_observables=observables), None)):
        decoder = plan.compile(problem, detector_rounds=rounds, **keywords)
        record = decoder.explain(len(shots))
        if whole is None:
            whole = [executor["shots"] for executor in record["executors"]] == [len(shots)]
        else:
            assert (record.get("scope") == "full-window logical delegation") == whole == ("outer_chunks" not in record)
            if not whole:
                assert record["outer_chunks"] == {"capacity": 4, "full_chunks": 1, "tail_shots": 2}
                assert [inner["shots"] for inner in (*record["executors"], *record["tail_executors"])] == [4, 2]
                assert decoder.explain(len(shots), correction=True)["scope"] == "full-window physical delegation"
        decoder.batch_decode(shots)
        assert decoder._decoder.counters["full_window_bypass"] == whole, plan.options


def test_the_record_of_a_batch_is_built_by_keyword_and_a_field_not_given_is_none() -> None:
    record = ldpc.BatchDetails(route=np.arange(3, dtype=np.uint8))
    np.testing.assert_array_equal(record.route, [0, 1, 2])
    assert record.iterations is None and record.converged is None and record.selected_member is None
