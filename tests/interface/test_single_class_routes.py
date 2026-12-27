"""A circuit on the five single classes: by default its whole matrix, with a route word (``method='sector_passing'``) the
sector-passing decoder of one path that ``ldpc.Vibe`` builds, each held to the other spelling of the same decoder."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import ldpc
from _circuits import surface_circuit
from _helpers import decoder_named, rows_and_routes
from _subprocess import run_ldpc_python

pytest.importorskip("stim")

from ldpc._decoders.keywords import MAX_ITERATIONS
from ldpc.dem import compile_dem
from ldpc.sector import SectorModel
from ldpc.window import detector_rounds_from_coordinates

ROUTED = {"BpDecoder": None, "BpOsdDecoder": "osd", "BpLsdDecoder": "lsd"}
REPAIRS = ("osd", "lsd")
SINGLE = (*ROUTED, "OsdDecoder", "LsdDecoder")
SECTOR = dict(method="sector_passing")
VERTICAL, HORIZONTAL = "SerialVerticalBitwise", "SerialHorizontalCheckwise"


@pytest.fixture(scope="module")
def surface() -> SimpleNamespace:
    """A rotated surface-code memory: both sectors hold detectors, and its Y faults couple them."""
    circuit = surface_circuit(p=3e-3)
    matrices = compile_dem(circuit.detector_error_model(decompose_errors=False))
    return SimpleNamespace(circuit=circuit, dem=circuit.detector_error_model(), model=SectorModel.from_circuit(circuit),
                           matrix=matrices.check_matrix, matrices=matrices,
                           given=dict(channel_probs=matrices.channel_probs, logical_observables=matrices.logical_observables),
                           shots=circuit.compile_detector_sampler(seed=11).sample(300).astype(np.uint8))


def budget(name: str, count: int = 6) -> dict:
    return dict(max_iterations=count) if name in ROUTED else {}


def same_rows(left, right, shots, entries=("batch_decode", "batch_decode_correction")) -> None:
    for entry in entries:
        want = getattr(right, entry)(shots, num_threads=1)
        np.testing.assert_array_equal(getattr(left, entry)(shots, num_threads=1), want)
        for index in (0, 7, len(shots) - 1):
            np.testing.assert_array_equal(getattr(left, entry.removeprefix("batch_"))(shots[index]), want[index])


def same_decoder(left, right, shots) -> None:
    """One type and one record of options, and the same rows, routes and counters."""
    assert type(left) is type(right) and left.explain() == right.explain()
    for got, want in zip(*(rows_and_routes(d.batch_decode(shots, num_threads=1, details=True)) for d in (left, right))):
        np.testing.assert_array_equal(got, want)
    assert left.counters == right.counters
    np.testing.assert_array_equal([left.decode(row) for row in shots[:8]], [right.decode(row) for row in shots[:8]])


# The whole matrix -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SINGLE)
def test_a_circuit_a_model_or_a_prepared_model_is_its_whole_matrix(name: str, surface) -> None:
    cls = decoder_named(name)
    reference = cls(surface.matrix, **surface.given, **budget(name))
    for problem in (surface.circuit, surface.dem, surface.model):
        decoder = cls(problem=problem, **budget(name))
        assert isinstance(decoder, type(reference).__base__) and type(decoder).__name__ == type(reference).__name__
        same_rows(decoder, reference, surface.shots)
    for key in ("channel_probs", "channel_llrs"):
        with pytest.raises(ValueError, match=f"^{name}: {key}: a circuit carries its priors: omit it$"):
            cls(surface.circuit, **budget(name), **{key: [0.01] * surface.circuit.num_detectors})
    with pytest.raises(TypeError, match="error_rate"):  # ldpc 2's word, named as it was typed
        cls(surface.dem, **budget(name), error_rate=0.01)
    observables = np.ones((2, surface.matrices.error_count), np.uint8)  # a named matrix replaces the model's
    assert cls(surface.circuit, **budget(name), logical_observables=observables).decode(surface.shots[0]).shape == (2,)


@pytest.mark.parametrize("name", ROUTED)
def test_an_omitted_method_is_full_and_an_omitted_budget_the_librarys(name: str, surface) -> None:
    cls = decoder_named(name)
    for problem, given in ((surface.circuit, {}), (surface.matrix, dict(channel_probs=0.01))):
        omitted = cls(problem, max_iterations=4, **given)
        for method in ("full", None):
            named = cls(problem, method=method, passes=None, partition=None, max_iterations=4, **given)
            assert type(named) is type(omitted) and named.explain() == omitted.explain()
            same_rows(named, omitted, surface.shots)
    assert cls(surface.circuit).max_iterations == MAX_ITERATIONS
    same_rows(cls(surface.circuit), cls(surface.circuit, max_iterations=MAX_ITERATIONS), surface.shots)


@pytest.mark.parametrize("name, problem, keywords", [
    ("BpDecoder", "circuit", {}), ("BpLsdDecoder", "circuit", {}), ("Vibe", "circuit", dict(method="full")),
    ("Vibe", "model", dict(method="full"))])
def test_an_omitted_budget_is_the_librarys_in_a_window(name: str, problem: str, keywords: dict, surface) -> None:
    if problem == "model":  # which holds no time of its detectors
        keywords = dict(keywords, detector_rounds=detector_rounds_from_coordinates(surface.circuit, time_coordinate=2))
    omitted, named = (getattr(ldpc, name)(getattr(surface, problem), window=2, **keywords, **more)
                      for more in ({}, dict(max_iterations=MAX_ITERATIONS)))
    np.testing.assert_array_equal(omitted.batch_decode(surface.shots), named.batch_decode(surface.shots))


def test_a_matrix_loads_no_module_of_the_models() -> None:
    done = run_ldpc_python("""
import sys, ldpc
h = [[1, 1, 0], [0, 1, 1]]
for cls in (ldpc.BpLsdDecoder, ldpc.BpOsdDecoder, ldpc.BpDecoder):
    cls(h, channel_probs=0.1, max_iterations=2)
ldpc.LsdDecoder(h, channel_probs=0.1)
loaded = {'ldpc.sector', 'ldpc._sector', 'ldpc._decoders.plan', 'ldpc._decoders.plan_options', 'ldpc.dem'} & set(sys.modules)
assert not loaded, loaded
""")
    assert done.returncode == 0, done.stderr


# One path of Vibe -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("repair", REPAIRS)
@pytest.mark.parametrize("keywords", [
    {}, dict(passes=5), dict(axes="vertical"), dict(axes="horizontal"), dict(axes="flooding"), dict(precision="f32"),
    dict(precision="i8"), dict(layered=False), dict(min_sum_normalization=1.0), dict(llr_history="final"), dict(refinement=8),
    dict(refinement=0), dict(proof="syndrome")], ids=str)
def test_max_iterations_is_the_limit_of_each_pass(repair: str, keywords: dict, surface) -> None:
    if keywords.get("refinement") and repair == "osd":
        pytest.skip("only LSD-0 is refined on this route")
    passes = keywords.get("passes", 3)
    one, each = (ldpc.Vibe(surface.circuit, ensemble_size=1, repair=repair, **limit, **keywords)
                 for limit in (dict(max_iterations=3), dict(iterations_per_pass=[3] * passes)))
    assert one.explain()["options"] == each.explain()["options"] and one.pass_plan()["iterations_per_pass"] == [3] * passes
    assert one.refinement == keywords.get("refinement", 32 if repair == "lsd" else 0)
    assert "axes" not in keywords or one.explain()["options"]["axes"] == keywords["axes"]
    same_decoder(one, each, surface.shots)
    same_rows(one, each, surface.shots)


@pytest.mark.parametrize("repair", REPAIRS)
@pytest.mark.parametrize("keywords", [dict(iterations_per_pass=[2, 3, 5]), dict(passes=4, iterations_per_pass=[1, 2, 3, 4]), {}], ids=str)
def test_the_sector_route_is_the_omitted_method_and_its_recipe_has_three_limits(repair: str, keywords: dict, surface) -> None:
    named, omitted = (ldpc.Vibe(surface.circuit, ensemble_size=1, repair=repair, **method, **keywords) for method in (SECTOR, {}))
    assert named.pass_plan()["iterations_per_pass"] == keywords.get("iterations_per_pass", [1, 2, 4])
    same_decoder(named, omitted, surface.shots)


@pytest.mark.parametrize("cls", [ldpc.BpDecoder, ldpc.BpLsdDecoder, ldpc.BpOsdDecoder])
def test_the_limits_of_the_passes_may_come_from_an_iterator(cls, surface) -> None:
    listed, read = (cls(surface.circuit, **SECTOR, iterations_per_pass=given) for given in ([2, 3, 5], iter([2, 3, 5])))
    assert read.pass_plan()["iterations_per_pass"] == [2, 3, 5]
    same_decoder(read, listed, surface.shots)


@pytest.mark.parametrize("keywords, error, words", [
    *((dict(max_iterations=2, passes=passes), ValueError, r"\bpasses\b") for passes in (0, 1, 2**80)),
    *((dict(more, iterations_per_pass={1, 2, 4}), ValueError, "iterations_per_pass") for more in ({}, dict(window=2))),
    *((dict(more, unknown_budget=True), TypeError, "Vibe.*unexpected keyword 'unknown_budget'") for more in ({}, dict(window=2))),
    *((dict(more, axes="flooding"), ValueError, "axes='flooding'.*iterations_per_pass=")
      for more in ({}, dict(window=2)))], ids=str)
def test_vibe_refuses_a_budget_it_cannot_order(keywords: dict, error, words: str, surface) -> None:
    with pytest.raises(error, match=words):
        ldpc.Vibe(surface.circuit, ensemble_size=1, **keywords)


# method= on a BP class ------------------------------------------------------------------------------------------------


def halves(detector: int, coordinates: tuple) -> int:
    return int(coordinates[0] + coordinates[1]) // 2 % 2


@pytest.mark.parametrize("name", ROUTED)
@pytest.mark.parametrize("keywords, vibe", [
    ({}, {}), (dict(schedule=HORIZONTAL), dict(axes="horizontal")), (dict(schedule=VERTICAL), dict(axes="vertical")),
    (dict(schedule=ldpc.BpSchedule.Flooding, max_iterations=3), dict(axes="flooding", max_iterations=3)),
    (dict(schedule="Flooding", iterations_per_pass=[1, 2, 4]), dict(axes="flooding", iterations_per_pass=[1, 2, 4])),
    *((same, same) for same in (dict(passes=4, max_iterations=2, prior_policy="hard_reweight"),
                                dict(precision="f32", layered=False, min_sum_normalization=1.0, backend="scalar"),
                                dict(partition=halves), dict(window=2)))],
    ids=lambda keywords: str({key: getattr(value, "__name__", value) for key, value in keywords.items()}))
def test_a_route_word_builds_the_one_path_of_vibe(name: str, keywords: dict, vibe: dict, surface) -> None:
    for problem in (surface.circuit, surface.dem) if keywords else (surface.circuit, surface.dem, surface.model):
        want = ldpc.Vibe(problem, ensemble_size=1, repair=ROUTED[name], **SECTOR, **vibe)
        got = decoder_named(name)(problem, **SECTOR, **keywords)
        assert got.configuration() == want.configuration()
        same_decoder(got, want, surface.shots)


def test_a_route_word_takes_vibes_refinement_a_subclass_and_a_keyword_given_as_none(surface) -> None:
    class Named(ldpc.BpOsdDecoder):
        pass

    circuit = surface.circuit
    for keywords in (dict(refinement=0), dict(refinement=2000)):
        same_decoder(ldpc.BpLsdDecoder(circuit, **SECTOR, **keywords),
                     ldpc.Vibe(circuit, ensemble_size=1, repair="lsd", **SECTOR, **keywords), surface.shots)
    assert ldpc.BpLsdDecoder(circuit, max_iterations=3).refinement == 0  # the whole matrix keeps the class's own
    same_decoder(Named(circuit, **SECTOR), ldpc.BpOsdDecoder(circuit, **SECTOR), surface.shots)
    with pytest.raises(TypeError, match="^BpOsdDecoder: axes= is a keyword of Vibe"):
        Named(circuit, axes="vertical", **SECTOR)
    none = dict.fromkeys(("window", "commit", "rounds", "detector_rounds", "_window_chunk_shots", "layers"))
    assert ldpc.BpLsdDecoder(circuit, **SECTOR, **none).configuration() == ldpc.BpLsdDecoder(circuit, **SECTOR).configuration()


def vibe_word(key: str, beside: str) -> str:
    return f"{key}= is a keyword of Vibe: call ldpc.Vibe(problem, method='sector_passing', {beside}{key}=...)"


#: (keywords, error, the words after the class's name); {repair!r} is the repair of the class.
REFUSED = [
    (dict(method="vibe"), ValueError, "method must be 'sector_passing' or 'full'; got 'vibe'"),
    (dict(SECTOR, schedule="Flooding"), ValueError,
     "schedule='Flooding' requires an explicit BP budget. Set max_iterations= or iterations_per_pass="),
    (dict(SECTOR, schedule="SingleScanFlooding"), ValueError,
     f"schedule='SingleScanFlooding' does not run with method='sector_passing': use {HORIZONTAL}, {VERTICAL}, Flooding"),
    (dict(SECTOR, schedule="serial"), ValueError, "schedule must name a BpSchedule"),
    (dict(SECTOR, schedule="Flooding", layered=True, max_iterations=3), ValueError,
     "schedule='Flooding' has no order to layer; leave layered at False"),
    (dict(SECTOR, channel_probs=0.01), ValueError, "channel_probs: the circuit or detector error model carries its priors"),
    (dict(SECTOR, logical_observables=[[1]]), ValueError,
     "logical_observables: the circuit or detector error model carries its observables"),
    (dict(SECTOR, passes=5), ValueError, "passes=5 needs a BP budget of its own"),
    (dict(SECTOR, max_iter=5), TypeError, "'max_iter' is ldpc2's keyword; pass max_iterations="),
    *((dict(SECTOR, **{key: value}), TypeError, vibe_word(key, beside)) for key, value, beside in (
        ("ensemble_size", 2, "repair={repair!r}, "), ("axes", "vertical", "repair={repair!r}, "),
        ("repair", "lsd", "ensemble_size=1, "), ("repair", None, "ensemble_size=1, "),
        ("proof", "syndrome", "ensemble_size=1, repair={repair!r}, "))),
    *((dict(SECTOR, **{key: value}), TypeError, f"{key}= is a keyword of the whole matrix: omit it with method='sector_passing'")
      for key, value in (("check_update", "ProductSum"), ("layers", [[0]]))),
    *(({key: value}, TypeError, f"{key}= needs method='sector_passing'") for key, value in (
        ("passes", 3), ("iterations_per_pass", [1, 2, 4]), ("partition", [0, 1]), ("prior_policy", "feedback"),
        ("hard_reweight_weight", 0.5)))]


@pytest.mark.parametrize("name", ROUTED)
@pytest.mark.parametrize("keywords, error, words", REFUSED, ids=lambda value: str(value) if isinstance(value, dict) else None)
def test_a_route_word_is_refused_in_the_name_of_the_class(name: str, keywords: dict, error, words: str, surface) -> None:
    with pytest.raises(error) as caught:
        decoder_named(name)(surface.circuit, **keywords)
    assert str(caught.value).startswith(f"{name}: " + words.replace("{repair!r}", repr(ROUTED[name])))


def test_a_route_word_needs_a_model_a_repair_to_refine_and_a_class_with_a_route(surface) -> None:
    for name in ROUTED:
        with pytest.raises(ValueError, match=f"^{name}: method='sector_passing' needs a sector model"):
            decoder_named(name)(surface.matrix, channel_probs=0.01, **SECTOR)
    with pytest.raises(ValueError, match="^BpOsdDecoder: refinement=8 with repair='osd'"):
        ldpc.BpOsdDecoder(surface.circuit, refinement=8, **SECTOR)
    with pytest.raises(TypeError, match="^BpDecoder: refinement= is a keyword of Vibe"):
        ldpc.BpDecoder(surface.circuit, refinement=0, **SECTOR)
    for name in ("OsdDecoder", "LsdDecoder"):
        with pytest.raises(TypeError, match=rf"^{name}: partition= is not a keyword of {name}: a custom split belongs to the model: "
                                            r"pass SectorModel.from_circuit\(circuit, partition=...\)"):
            decoder_named(name)(surface.circuit, partition=[0])
    for key, value in (("channel_probs", 0.01), ("channel_llrs", [1.0])):
        with pytest.raises(ValueError, match=f"^Vibe: {key}: a detector error model carries its priors: omit it$"):
            ldpc.Vibe(surface.dem, method="full", **{key: value})


@pytest.mark.parametrize("repair", REPAIRS)
def test_on_cuda_a_circuit_is_its_whole_matrix_and_a_route_word_vibes_path(repair: str, surface) -> None:
    from _helpers import sector_cuda_owner

    sector_cuda_owner(surface.model, interface_rule="minsum")  # skips without a device
    cls, shots = decoder_named({"osd": "BpOsdDecoder", "lsd": "BpLsdDecoder"}[repair]), surface.shots[:128]
    options = dict(max_iterations=6, backend="cuda")
    same_rows(cls(surface.circuit, **options), cls(surface.matrix, **surface.given, **options), shots, ("batch_decode_correction",))
    path, reference = (ldpc.Vibe(surface.circuit, ensemble_size=1, repair=repair, backend="cuda", **limit)
                       for limit in (dict(max_iterations=3), dict(iterations_per_pass=[3] * 3)))
    assert path.explain()["options"] == reference.explain()["options"] and path.precision == reference.precision
    np.testing.assert_array_equal(path.batch_decode(shots), reference.batch_decode(shots))
