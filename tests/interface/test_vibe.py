"""``ldpc.Vibe``: one constructor over the matrix ensembles and the sector-passing decoder.

It resolves a problem and its keywords to one decoder. Two ways of saying one thing build the same decoder, by its
resolved options, its counters and its rows; a wrong call is refused in ``Vibe``'s name with the way out.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import inspect
import json
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ldpc
from _circuits import (
    circuit as packaged_circuit, circuit_syndromes, cycle_circuit, numpy_shots, raw_matrices, surface_circuit,
    unclassified_circuit)
from _helpers import (
    BACKEND_CAP_REFUSAL_PHRASES, batch_info, decoder_named, ensemble_native, EnsembleBpLsdDecoder, frozen_stim_inputs_hold,
    int16_store_available, patch_sector_decoder, rows_and_routes, SectorDecoder, work_counters)
from _subprocess import run_ldpc_python
from ldpc._decoders import classes as _classes, keywords as _keywords, records as _records, vibe as _vibe
from ldpc._decoders.keywords import MAX_ITERATIONS, NEW_DOC
from ldpc._decoders.resolve import checked_backend

Warned = ldpc.recommended.RefinementWarning
ROOT = Path(__file__).resolve().parents[2]

_rng = np.random.default_rng(45)
H = np.zeros((12, 20), np.uint8)
for _bit in range(20):
    H[_rng.choice(12, 2, replace=False), _bit] = 1
L = (_rng.random((2, 20)) < 0.3).astype(np.uint8)
S = ((_rng.random((200, 20)) < 0.1).astype(np.uint8) @ H.T % 2).astype(np.uint8)
MATRIX = dict(channel_probs=[0.08] * 20, max_iterations=4)


@functools.lru_cache(maxsize=None)
def problem(kind: str):
    """The problems of this file by name; the surface circuit has two sectors, ``unclassified`` no sector model."""
    from ldpc.sector import SectorModel

    if kind == "matrix":
        return H
    if kind == "circuit":
        return packaged_circuit("surface_uniform_d3_x_p1e-3")
    if kind == "one sector":
        return packaged_circuit("bb72_uniform_d6_p1e-3_x")
    if kind == "unclassified":  # no schema classifies it, and no split in time
        pytest.importorskip("stim")
        return unclassified_circuit("greedy")
    source = problem(kind.rpartition(" ")[0] or "circuit")
    return SectorModel.from_circuit(source) if kind.endswith("model") else source.detector_error_model()


def vibe(kind: str, **keywords):
    return ldpc.Vibe(problem(kind), **{**(MATRIX if kind == "matrix" else {}), **keywords})


def options(decoder) -> dict:
    return decoder.explain()["options"]


def shots(kind: str = "circuit", count: int = 300) -> np.ndarray:
    return circuit_syndromes(problem("circuit" if kind == "model" else kind), count, seed=5)


def window(kind: str = "circuit") -> dict:
    from ldpc.window import detector_rounds_from_coordinates

    return dict(detector_rounds=detector_rounds_from_coordinates(problem(kind), time_coordinate=2), window=2)


def _engine_class(decoder) -> type:
    """The class a decoder is: its own, or the native class it stands for where it is the subclass ``Vibe`` builds to
    carry its configuration."""
    cls = type(decoder)
    base = cls.__mro__[1]
    return base if "configuration" in vars(cls) and cls.__name__ == base.__name__ else cls


def _same_rows(old, new, syndromes: np.ndarray, **entry) -> None:
    for a, b in zip(batch_info(old, syndromes, **entry), batch_info(new, syndromes, **entry), strict=True):
        np.testing.assert_array_equal(a, b)


def _same_matrix_decoder(old, new) -> None:
    assert _engine_class(new) is _engine_class(old) and isinstance(new, ldpc.Vibe)
    _same_rows(old, new, S)
    # Vibe's decoder also names its route: the matrix as given.
    assert dict(old.explain(), route=_records.MATRIX_ROUTE) == new.explain()


def _same_sector_passing_decoder(old, new, syndromes: np.ndarray, *, recipe: bool) -> None:
    """The same decoder: under the recipe, whose logical-sector proof publishes predictions only, also the same
    supplied keywords and ``explain()``."""
    assert type(new) is type(old) and isinstance(new, ldpc.Vibe)
    for method in ("batch_decode",) if recipe else ("batch_decode", "batch_decode_correction"):
        for a, b in zip(*(rows_and_routes(getattr(decoder, method)(syndromes, details=True)) for decoder in (old, new))):
            np.testing.assert_array_equal(a, b)
    assert options(old) == options(new) and work_counters(old) == work_counters(new)
    if recipe:
        assert old.explain() == new.explain()


# ---------------------------------------------------------------------------
# What a call builds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,own,keywords", [
    ("EnsembleBpDecoder", {}, dict(repair=None)),
    ("EnsembleBpLsdDecoder", {}, dict(refinement=0)),
    ("EnsembleBpLsdDecoder", {}, dict(method="full")),
    ("EnsembleBpLsdDecoder", dict(max_iterations=MAX_ITERATIONS), dict(max_iterations=None)),
    ("EnsembleBpLsdDecoder", dict(refinement=32), dict(refinement=32)),
    ("EnsembleBpOsdDecoder", {}, dict(repair="osd")),
    ("EnsembleBpOsdDecoder", dict(refinement=8, ensemble_size=5, seed=3, logical_observables=L, correction_limit=2),
     dict(repair="osd", refinement=8, ensemble_size=5, seed=3, logical_observables=L, correction_limit=2)),
    ("EnsembleBpLsdDecoder", dict(precision="i16", ensemble_size=3), dict(precision="i16", ensemble_size=3)),
])
def test_a_matrix_builds_the_ensemble_class_its_repair_names(name: str, own: dict, keywords: dict) -> None:
    if keywords.get("precision") == "i16" and not int16_store_available():
        pytest.skip("the CPU int16 ensembles need the int16 object, absent from a SIMD-disabled build")
    _same_matrix_decoder(decoder_named(name)(H, **{**MATRIX, **own}), vibe("matrix", **keywords))


def test_the_matrix_defaults() -> None:
    decoder = vibe("matrix")
    assert type(decoder).__name__ == "_EnsembleBpLsdDecoderF32"
    assert (decoder.ensemble_size, decoder.refinement, decoder.correction_limit) == (2, 0, 1)
    for count in (0, 4, np.int64(4), np.int32(0)):
        assert vibe("matrix", refinement=count).refinement == count


@pytest.mark.parametrize("kind,own,keywords", [
    *(("circuit", {}, {word: None}) for word in ("max_iterations", "iterations_per_pass", "correction_limit")),
    ("circuit", dict(max_iterations=4), dict(max_iterations=4, iterations_per_pass=None)),
    # max_iterations=T is the limit of each pass
    *(("circuit", dict(iterations_per_pass=[3] * passes, **more), dict(max_iterations=3, **more))
      for passes, more in ((3, {}), (3, dict(ensemble_size=1)), (4, dict(passes=4)))),
    # a list, an array, an iterator and an object that has only the sequence protocol say one thing, in any case
    ("circuit", dict(iterations_per_pass=[2, 3, 1]), dict(iterations_per_pass=lambda: iter([2, 3, 1]))),
    ("circuit", dict(iterations_per_pass=[2, 3, 1]), dict(iterations_per_pass=lambda: (ctypes.c_int * 3)(2, 3, 1))),
    ("circuit", dict(axes=["horizontal", "vertical"]), dict(axes=np.array(["horizontal", "vertical"]))),
    ("circuit", dict(prior_policy=["feedback", "hard_reweight"] * 4), dict(prior_policy=["Feedback", "HardReweight"] * 4)),
    # an interface rule for each path is read by float feedback paths alone
    ("circuit", dict(_interface_rule=["exact", "minsum"] * 4, prior_policy=["feedback"] * 8, precision="f32"),
     dict(_interface_rule=["EXACT", "MinSum"] * 4, prior_policy=["feedback"] * 8, precision="f32")),
])
def test_two_ways_of_saying_one_thing_build_one_sector_passing_decoder(kind, own, keywords) -> None:
    keywords = {key: value() if callable(value) else value for key, value in keywords.items()}
    _same_sector_passing_decoder(vibe(kind, **own), vibe(kind, **keywords), shots(kind), recipe=True)


@pytest.mark.parametrize("keywords", [
    dict(refinement=0), dict(ensemble_size=4, repair="osd"), dict(repair=None, seed=7),
    dict(refinement=16, precision="f32", passes=2, iterations_per_pass=[5, 5])], ids=str)
def test_the_sector_recipe_differs_from_the_decoders_own_defaults_in_these_keywords(keywords) -> None:
    own = dict(iterations_per_pass=[3, 5, 2], min_sum_normalization=1.0, prior_policy="feedback", proof="syndrome",
               _stop_at_first_valid=False, llr_history="final")
    # A whole record's paths end early under Vibe, which names no committed column.
    _same_sector_passing_decoder(SectorDecoder(problem("model"), **keywords, _commit_columns=b""),
                                 vibe("model", **{**own, **keywords}), shots(), recipe=False)


def test_the_defaults_of_the_sector_route() -> None:
    read = options(SectorDecoder(problem("model")))  # the decoder's own
    assert {key: read[key] for key in ("ensemble_size", "layered", "passes", "iterations_per_pass", "precision")} == dict(
        ensemble_size=8, layered=True, passes=3, iterations_per_pass=[3, 5, 2], precision="i16")
    for kind in ("circuit", "dem", "model"):
        recipe = vibe(kind)
        assert (options(recipe)["refinement"], options(recipe)["iterations_per_pass"]) == (32, [1, 2, 4])
        asked = vibe(kind, method="sector_passing")
        assert type(asked) is type(recipe) and options(asked) == options(recipe)


@pytest.mark.parametrize("keywords,expected", [
    (dict(ensemble_size=4), dict(ensemble_size=4, prior_policy=["feedback", "hard_reweight"] * 2)),
    (dict(ensemble_size=1), dict(ensemble_size=1, prior_policy=["feedback"])),
    (dict(axes=["horizontal", "vertical"]), dict(ensemble_size=2, prior_policy=["feedback", "hard_reweight"])),
    (dict(ensemble_size=2, prior_policy=["hard_reweight"] * 2), dict(ensemble_size=2, prior_policy=["hard_reweight"] * 2)),
    (dict(ensemble_size=3, prior_policy="feedback"), dict(ensemble_size=3, prior_policy="feedback")),
    (dict(passes=5, max_iterations=3), dict(passes=5, iterations_per_pass=[3] * 5)),
    (dict(passes=5, iterations_per_pass=[2, 3, 2, 2, 1]), dict(passes=5, iterations_per_pass=[2, 3, 2, 2, 1])),
    (dict(iterations_per_pass=[1, 2, 4, 8], passes=4), dict(passes=4)),
    (dict(passes=3), dict(passes=3, iterations_per_pass=[1, 2, 4])),
    (dict(repair=None), dict(repair=None, llr_history="final")),  # only a repair reads the round-minimum history
    (dict(repair=None, llr_history="final"), dict(repair=None, llr_history="final")),
], ids=str)
def test_the_sector_route_reads_back_a_cohort_and_its_budget(keywords, expected) -> None:
    read = options(vibe("model", **keywords))
    assert {key: read[key] for key in expected} == expected


def test_a_decoder_keeps_the_limits_it_was_given() -> None:
    limits = (ctypes.c_int * 3)(1, 2, 4)
    decoder = vibe("circuit", iterations_per_pass=limits)
    limits[2] = 2
    decoder.update_channel_probs(ldpc.dem.compile_dem(problem("circuit")).channel_probs)
    assert decoder.pass_plan()["iterations_per_pass"] == [1, 2, 4]


def test_a_budget_beside_a_window() -> None:
    syndromes, beside = shots(), window()
    named, listed = vibe("circuit", max_iterations=3, **beside), vibe("circuit", iterations_per_pass=[3] * 3, **beside)
    np.testing.assert_array_equal(named.batch_decode(syndromes), listed.batch_decode(syndromes))
    for word in ("max_iterations", "iterations_per_pass"):
        assert vibe("circuit", **beside, **{word: None}).configuration() == vibe("circuit", **beside).configuration()
    vibe("circuit", repair=None, llr_history="final", window=2)


@pytest.mark.parametrize("kind", ["circuit", "dem", "unclassified"])
def test_method_full_decodes_the_model_as_one_matrix(kind: str) -> None:
    matrices = ldpc.dem.compile_dem(problem(kind))
    source = "circuit" if kind == "dem" else kind
    own = dict(channel_probs=matrices.channel_probs, logical_observables=matrices.logical_observables)
    for budget in (dict(max_iterations=5), {}):
        direct = EnsembleBpLsdDecoder(matrices.check_matrix, **own, **(budget or dict(max_iterations=MAX_ITERATIONS)))
        full = vibe(kind, method="full", **budget)
        assert _engine_class(full) is _engine_class(direct) and full.max_iterations == direct.max_iterations
        _same_rows(direct, full, shots(source), correction=True)


def test_a_circuit_with_no_sector_model_is_decoded_as_a_whole_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    from ldpc._sector import split
    from ldpc.sector import SectorModel

    source, calls, original = problem("unclassified"), [], SectorModel.from_circuit.__func__
    monkeypatch.setattr(SectorModel, "from_circuit", classmethod(lambda cls, *a, **k: calls.append(1) or original(cls, *a, **k)))
    decoder = vibe("unclassified")
    assert decoder.has_logical_observables and decoder.explain()["note"].startswith("whole matrix: no sector model (auto: ")
    assert len(calls) == 1  # it is classified once
    # without the split of its mechanisms, which finds two sectors where the coordinates name none
    monkeypatch.setattr(split, "_mechanism_split", lambda records, detectors, observables: {
        "labels": np.zeros(detectors, dtype=np.uint8), "method": "one_sector", "reason": "held off"})
    with pytest.raises(ValueError, match=r"^Vibe: method='sector_passing' found no compatible detector annotations "
                                         r"\(tried: .*\), nor any automatic split \(ldpc\.sector\.find_partition\) "
                                         r"with one logical sector; supply partition= .*or use method='full'$"):
        ldpc.Vibe(source, method="sector_passing")


def test_one_check_has_one_order_and_one_member() -> None:
    """Two members need two distinct orders. The default is the one there is, and two are refused."""
    stim = pytest.importorskip("stim")
    for keywords in ({}, dict(ensemble_size=1)):
        decoder = ldpc.Vibe([[1, 1, 1]], channel_probs=[0.01, 0.1, 0.01], **keywords)
        assert decoder.ensemble_size == 1 and decoder.batch_decode([[1], [0]]).tolist() == [[0, 1, 0], [0, 0, 0]]
    with pytest.raises(ValueError, match="ensemble_size 2 asks for 2 distinct serial schedules"):
        ldpc.Vibe([[1, 1, 1]], channel_probs=0.1, ensemble_size=2)
    circuit = stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    assert ldpc.Vibe(circuit, method="full").decode([1]).tolist() == [1]
    dem = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.05) D0")
    assert ldpc.Vibe(dem).ensemble_size == 1 and ldpc.Vibe(dem).decode([1]).tolist() == [1]
    with pytest.raises(ValueError, match=r"^Vibe: ensemble_size 2 asks for 2 distinct serial schedules on the "
                                         r"horizontal axis; the model's 1 check admits 1 \(1!\)$"):
        ldpc.Vibe(dem, ensemble_size=2)


@pytest.mark.parametrize("backend", ["auto", "cuda"])
def test_an_omitted_correction_limit_is_the_member_count_above_two_members(backend: str) -> None:
    if backend == "cuda" and "cuda" not in ldpc._decoder_support_matrix()["EnsembleBpLsdDecoder"]:
        pytest.skip("the CUDA ensembles were not compiled")
    chain = (np.eye(11, 12, dtype=np.uint8) + np.eye(11, 12, 1, dtype=np.uint8))
    build = dict(channel_probs=[0.08] * 12, max_iterations=5, backend=backend)
    for keywords, expected in ((dict(ensemble_size=1), 1), (dict(ensemble_size=2), 1), (dict(ensemble_size=3), 3),
                               (dict(ensemble_size=8), 8), (dict(axes=["horizontal"] * 3), 3),
                               (dict(ensemble_size=8, correction_limit=2), 2)):
        for cls in (EnsembleBpLsdDecoder, ldpc.Vibe):
            assert cls(chain, **keywords, **build).correction_limit == expected, keywords
    syndromes = np.random.default_rng(14).integers(0, 2, size=(256, 11), dtype=np.uint8)
    omitted, named = (ldpc.Vibe(chain, ensemble_size=4, **limit, **build) for limit in ({}, dict(correction_limit=4)))
    np.testing.assert_array_equal(omitted.batch_decode(syndromes), named.batch_decode(syndromes))


def test_named_members_and_axes() -> None:
    orders = np.random.default_rng(5).permuted([np.arange(H.shape[1])] * 2, axis=1)
    native = [ensemble_native.SerialEnsembleMember(ensemble_native.SerialEnsembleAxis.VerticalBits, order) for order in orders]
    _same_matrix_decoder(vibe("matrix", _members=native),
                         vibe("matrix", _members=[ldpc.Vibe._Member("vertical", order) for order in orders]))
    word, listed = (vibe("matrix", axes=axes) for axes in ("vertical", ["vertical"]))
    _same_matrix_decoder(listed, word)
    assert word.explain() != vibe("matrix").explain()
    with pytest.raises(TypeError, match="axis"):
        ldpc.Vibe._Member(native[0].axis, orders[0])


# ---------------------------------------------------------------------------
# What is refused, and in which words
# ---------------------------------------------------------------------------

_AXIS = ensemble_native.SerialEnsembleAxis.VerticalBits
_LIMITS = ("iterations_per_pass takes one limit a pass (got 10), for example [1, 2, 4] for the three passes; "
           "max_iterations=T is T for every pass")
_BUDGETS = ("max_iterations= and iterations_per_pass= each name the BP iterations of a sector pass on the sector route: pass "
            "one (max_iterations=T is iterations_per_pass=[T] * passes)")
_FIVE_PASSES = ("passes=5 needs a BP budget of its own: beside a named passes= the recipe's limits are "
                "iterations_per_pass=[1, 2, 4]. Name max_iterations= (each pass's limit) or iterations_per_pass= with one "
                "limit a pass")
#: (problem, keywords, error, the words): text that is not a pattern is the whole sentence after ``Vibe: ``.
REFUSED = [
    ("matrix", dict(method="sector_passing"), ValueError, "method='sector_passing' needs a sector model: pass a SectorModel"),
    ("matrix", dict(method=1), ValueError, "method must be 'sector_passing' or 'full'; got 1"),
    ("matrix", dict(repair="unknown"), ValueError, "repair must be None, 'lsd' or 'osd'; got 'unknown'"),
    ("matrix", dict(repair=None, refinement=4), ValueError, "refinement=4 with repair=None: there is no repair to refine"),
    *((kind, {key: value}, ValueError, f"{key} must be an integer; got {value!r}")
      for kind in ("matrix", "circuit") for key in _keywords._INTEGERS for value in (True, np.False_, "3", 2.0)),
    *((kind, {key: value}, ValueError, f"{key} must be True or False; got {value!r}")
      for kind in ("matrix", "circuit") for key in _keywords._FLAGS for value in (1, "yes")),
    ("matrix", dict(refinement=-1), ValueError, "refinement must be in [0, 1024]; got -1"),
    *(("matrix", dict(refinement=count, repair=repair), ValueError,
       f"refinement={count} on the matrix ensemble: it takes at most 1024 witnesses; the CPU sector-passing decoder takes up "
       f"to 4096") for count, repair in ((1025, "lsd"), (2000, "osd"))),
    ("matrix", dict(ensemble_size=0), ValueError, "ensemble_size must be at least 1; got 0"),
    # the other spelling of an order, and what a keyword of the other route is
    ("matrix", dict(check_order=[]), ValueError, "~check_order.*layers=.*horizontal"),
    ("matrix", dict(bit_order=[]), ValueError, "~bit_order.*layers=.*vertical"),
    ("matrix", dict(random_serial_schedule=True), TypeError, "~random_serial_schedule.*layered=False.*seed="),
    ("matrix", dict(random_schedule_seed=1), TypeError, "~random_schedule_seed.*layered=False.*seed="),
    *(("matrix", dict(axes=axes), TypeError, "~axes") for axes in ([_AXIS], np.array([_AXIS], dtype=object))),
    *(("matrix", keywords, ValueError, f"{key} is a keyword of the sector route")
      for key, keywords in (("passes", dict(repair="osd", passes=2)), ("memory_budget", dict(memory_budget=5)),
                            ("passes", dict(passes=3)))),
    ("matrix", dict(passes=3), ValueError, "~the route is the matrix ensemble \\(the problem is a matrix"),
    ("unclassified", dict(passes=3), ValueError,
     "~passes is a keyword of the sector route, and the route is the matrix ensemble \\(whole matrix: no sector model"),
    ("circuit", dict(method="full", passes=3), ValueError,
     "~the route is the matrix ensemble \\(method='full'\\)$"),
    ("matrix", dict(max_iter=4), TypeError, "~max_iter"),
    # one sentence on both routes
    *((kind, dict(backend="gpu"), ValueError,
       "backend must be one of: 'auto', 'scalar', 'neon', 'avx2', 'avx512', 'cuda'; got 'gpu'") for kind in ("matrix", "circuit")),
    *((kind, dict(seed=-1), ValueError, "seed must be in [0, ") for kind in ("matrix", "circuit")),
    *((kind, {key: 1}, TypeError, rf"~^Vibe\(\) got an unexpected keyword '{key}'$")
      for kind in ("matrix", "circuit") for key in ("bogus", "sector_passing")),
    *((kind, {key: []}, TypeError, rf"~^Vibe\(\) got an unexpected keyword '{key}'$")
      for kind in ("matrix", "circuit") for key in ("explicit_orders", "fallback")),
    ("matrix", dict(repair="osd", bits_per_step=2), TypeError, "~unexpected keyword 'bits_per_step'"),
    *(("circuit", {key: 1, **route}, TypeError, "~" + key) for route in ({}, dict(method="full"), dict(window=2))
      for key in ("error_rate", "error_channel", "max_iter", "ms_scaling_factor", "bp_method")),
    # a model carries its priors and observables
    ("model", dict(channel_probs=0.1), ValueError, "channel_probs: the circuit or detector error model carries its priors: omit it"),
    ("model", dict(logical_observables=L), ValueError,
     "logical_observables: the circuit or detector error model carries its observables: omit it"),
    ("circuit", dict(method="full", channel_probs=0.1), ValueError, "channel_probs: a circuit carries its priors: omit it"),
    # the sector route's own
    ("model", dict(_members=[]), ValueError, "~members: sector passing generates its paths"),
    ("model", dict(repair="osd", refinement=4), ValueError,
     "~only LSD-0 is refined there; use BpLsdDecoder, or Vibe with repair='lsd'"),
    *(("circuit", dict(refinement=count), ValueError, "refinement must be in [0, 4096]; got 4097") for count in (4097, np.int64(4097))),
    *(("circuit", dict(layered=1, **more), ValueError, "layered must be True, False or None (auto); got 1") for more in ({}, dict(window=2))),
    ("circuit", dict(repair=None, llr_history="round_minimum"), ValueError,
     "~llr_history='round_minimum' has no effect without a sector repair"),
    ("circuit", dict(passes=5), ValueError, _FIVE_PASSES),
    *(("circuit", dict(passes=count), ValueError, "~^(?!.*needs a BP budget)") for count in (0, 1)),
    *(("circuit", dict(iterations_per_pass=10, **more), ValueError, _LIMITS) for more in ({}, dict(ensemble_size=1))),
    ("circuit", dict(iterations_per_pass=(1, 2, 4), passes=4), ValueError,
     "iterations_per_pass=[1, 2, 4] has 3 entries and passes=4: give one limit a pass, or omit passes="),
    ("circuit", dict(precision="int8"), ValueError, "precision must be one of ['f32', 'f64', 'i16', 'i8']; got 'int8'"),
    ("circuit", dict(precision=["i16", "int8"] * 4), ValueError, "precision takes one of ['f32', 'f64', 'i16', 'i8'] for each path"),
    ("circuit", dict(max_iterations=5, iterations_per_pass=[1, 2, 4]), ValueError, _BUDGETS),
    ("circuit", dict(max_iterations=0), ValueError,
     "max_iterations=0 on the sector route gives each pass no iteration: the sector route needs at least 1"),
    # the whole matrix of a circuit without two sectors is repaired with LSD-0 alone
    *((kind, dict(repair=repair), ValueError, f"~^Vibe: repair={repair!r}: the detectors do not split into two sectors.*method='full'")
      for kind in ("unclassified", "unclassified dem") for repair in ("osd", None)),
]


@pytest.mark.parametrize("kind,keywords,error,words", REFUSED, ids=lambda value: str(value)[:60])
def test_a_wrong_call_is_refused_in_vibes_words(kind: str, keywords: dict, error, words: str) -> None:
    with pytest.raises(error, match=words[1:] if words[0] == "~" else "^Vibe: " + re.escape(words)) as refused:
        vibe(kind, **keywords)
    assert type(refused.value) is error


@pytest.mark.parametrize("repair", ["osd", None])
def test_method_full_builds_the_repair_that_the_default_refuses(repair) -> None:
    vibe("unclassified", method="full", repair=repair, max_iterations=5)


@pytest.mark.parametrize("route", [{}, {"method": "full"}, {"window": 2}], ids=str)
@pytest.mark.parametrize("repair", ["lsd", "osd"])
def test_the_order_and_method_belong_to_the_named_repair(route, repair) -> None:
    vibe("circuit", repair=repair, **route, **{f"{repair}_order": 0, f"{repair}_method": repair.upper() + "_0"})
    with pytest.raises(TypeError, match=repair + "_order"):
        vibe("circuit", repair=repair, **route, **{f"{repair}_order": 1})


def test_a_window_without_two_sectors_is_refused_and_the_route_that_has_one_is_named() -> None:
    stim = pytest.importorskip("stim")
    from ldpc.window import detector_rounds_from_coordinates

    circuit = cycle_circuit(3, twins=True)
    dem = circuit.detector_error_model(decompose_errors=False)
    keywords = dict(detector_rounds=detector_rounds_from_coordinates(dem, time_coordinate=2), window=2, commit=1)
    # The circuit takes the sector windows on one sector; its model without the detector times has no sector model.
    assert ldpc.Vibe(circuit, **keywords).batch_decode(circuit_syndromes(circuit, 20, 4)).shape == (20, 1)
    timeless = stim.DetectorErrorModel(re.sub(r"detector\(([^,)]*),([^,)]*)[^)]*\)", r"detector(\1,\2)", str(dem)))
    with pytest.raises(ValueError, match=r"^Vibe: detector_rounds= and window=: the detectors do not split into two sectors"):
        ldpc.Vibe(timeless, **keywords)
    ldpc.Vibe(timeless, method="full", max_iterations=5, **keywords)


@pytest.mark.parametrize("phrase", BACKEND_CAP_REFUSAL_PHRASES)
def test_a_backend_this_process_cannot_run_is_refused_in_the_registrys_words(phrase: str) -> None:
    def refuse(request: str):
        raise RuntimeError(phrase)

    with pytest.raises(ValueError) as caught:
        checked_backend("Vibe", SimpleNamespace(_resolve_backend_request=refuse), "avx512")
    assert str(caught.value) == f"Vibe: {phrase}"


def test_integer_messages_beside_the_hard_paths_of_cuda_are_refused_by_their_keyword(monkeypatch) -> None:
    def refuse(*_, **__):
        raise ValueError("CUDA sector: per-path policies and prior_policy = hard_reweight require floating local state")

    patch_sector_decoder(monkeypatch, refuse)
    with pytest.raises(ValueError, match="^Vibe: precision='i16' with backend='cuda' needs prior_policy='feedback': omit"):
        vibe("circuit", backend="cuda", precision="i16")


def test_the_problem_goes_by_position_or_by_its_name() -> None:
    assert ldpc.Vibe(problem=H, **MATRIX).configuration() == vibe("matrix").configuration()
    built = ldpc.Vibe.from_configuration(problem=H, configuration=dict(max_iterations=4), channel_probs=0.08)
    assert built.max_iterations == 4
    for call in (lambda: ldpc.Vibe(pcm=H, **MATRIX),
                 lambda: ldpc.Vibe.from_configuration(pcm=H, configuration={"max_iterations": 4}, channel_probs=0.08)):
        with pytest.raises(TypeError, match=r"missing 1 required positional argument: 'problem'"):
            call()
    from ldpc.sector import SectorModel

    with pytest.raises(TypeError, match=r"^SectorModel: use SectorModel.from_circuit\(circuit\) or "):
        SectorModel(problem("circuit"))


# ---------------------------------------------------------------------------
# The default refinement where a CUDA owner refuses it; stand-ins raise the owners' words, so no device is touched
# ---------------------------------------------------------------------------

CUDA_REFINEMENT_REFUSAL = ("CUDA LSD: refinement runs on the ordinary, wide and wider kernels only: bits_per_step=1, "
                           "no lsd_local_columns, no more checks than bits and at most 22,528 checks (8,192 above 512 "
                           "cooperative_threads, 2,048 at 32)")
SECTOR_REFINEMENT_REFUSAL = ("sector: refinement does not combine with repair_prior_residual (the refinement scores "
                             "by the priors the residual shifts the repair input against)")
REPAIR_BUDGET_REFUSAL = "CUDA repair_workspace_budget_bytes cannot fit one solver slot and admission cursor"
REMEDY = ": the default refinement=32 needs a refined repair slot; pass refinement=0, or a larger repair_memory"
#: Failures of the device or its memory: none refuses the refinement, though the last names it.
DEVICE_FAILURES = (ValueError("CUDA sector: automatic workspace growth exceeds free device memory"),
                   ValueError("CUDA repair workspace cannot fit one solver slot in free device memory"),
                   ValueError("reset sector refinement counts: out of memory"), RuntimeError("out of device memory"))


@pytest.fixture
def unwarned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_vibe, "_SLOT_FALLBACKS_WARNED", set())


@pytest.mark.parametrize("refusal,resolved", [
    (ValueError(CUDA_REFINEMENT_REFUSAL), True), (ValueError(SECTOR_REFINEMENT_REFUSAL), True),
    (TypeError("SectorDecoder got an unexpected keyword argument 'refinement'"), True),
    *((failure, False) for failure in DEVICE_FAILURES)], ids=str)
def test_an_omitted_refinement_that_is_refused_becomes_order_0_and_says_why(unwarned, refusal, resolved) -> None:
    calls = []

    def construct(count: int, note: str | None):
        calls.append(count)
        if count:
            raise refusal
        return count, note

    if resolved:
        with pytest.warns(Warned, match="refinement resolved to 0") as caught:  # once a process for each reason
            for _ in range(2):
                assert _vibe._refined(construct, 32, True) == (0, f"refinement resolved to 0: {refusal}")
        assert sum(issubclass(warning.category, Warned) for warning in caught) == 1
        assert _vibe._refined(construct, 0, True) == (0, None)
        calls.clear()
    with pytest.raises(type(refusal)) as raised:  # a named count is the caller's, and a device failure no refusal
        _vibe._refined(construct, 32, not resolved)
    assert raised.value is refusal and calls == [32]


def test_each_refusal_that_vibe_reads_is_its_owners_own_text() -> None:
    """The fallback reads refusals by their words, so a reworded one fails here."""
    source = ROOT / "src_cpp/ldpc/decoders"
    kernels, combination = _vibe._REFINEMENT_REFUSALS
    for words, path in ((combination, "sector/shared/sector_options.hpp"),
                        (_vibe._REPAIR_BUDGET_REFUSAL, "core/gpu/repair_workspace.hpp"),
                        (_vibe._AUTOMATIC_SLOT_SHORTFALLS[0], "sector/gpu/sector_decoder_kernel_policy.inc")):
        lines = [line for line in (source / path).read_text(encoding="utf-8").splitlines() if words in line]
        assert lines and all("throw" in line.lower() for line in lines), (path, words)
    assert re.search(rf'kLsdRefineRefusal =\s*"CUDA LSD: {kernels}:', (source / "core/gpu/repair_decoder.hpp").read_text("utf-8"))
    assert "throw std::invalid_argument(kLsdRefineRefusal)" in (source / "core/gpu/repair_decoder.inc").read_text("utf-8")
    bindings = (ROOT / "src_python/ldpc_sector_bindings.cpp").read_text(encoding="utf-8")
    assert f"value_error(\"{_vibe._UNKNOWN_SECTOR_KEYWORD}'\" + name + \"'\")" in bindings
    assert _vibe._refuses_refinement(TypeError(f"{_vibe._UNKNOWN_SECTOR_KEYWORD}'refinement'"))


def test_the_sector_route_falls_back_and_the_matrix_route_has_no_refinement_to_drop(monkeypatch, unwarned) -> None:
    calls = []

    class Refusing(SectorDecoder):
        error = SECTOR_REFINEMENT_REFUSAL

        def __init__(self, model, **keywords):
            calls.append(keywords.get("refinement"))
            if keywords.get("refinement"):
                raise ValueError(self.error)
            super().__init__(model, **keywords)

    patch_sector_decoder(monkeypatch, Refusing)
    with pytest.warns(Warned, match="refinement resolved to 0: sector: refinement does not"):
        decoder = vibe("model")
    assert options(decoder)["refinement"] == 0
    assert decoder.explain()["note"] == f"refinement resolved to 0: {SECTOR_REFINEMENT_REFUSAL}"
    with pytest.raises(ValueError, match="refinement does not combine with"):
        vibe("model", refinement=8)
    Refusing.error = str(DEVICE_FAILURES[0])
    calls.clear()
    with pytest.raises(ValueError, match="exceeds free device memory"):
        vibe("model")
    assert calls == [32]

    classes = dict(_classes.central_decoder_classes(ldpc._core))
    stock = classes["EnsembleBpLsdDecoder"]

    class Lane(stock):
        def __new__(cls, *args, **keywords):
            if keywords.get("refinement"):
                raise ValueError("refinement: this lane cannot refine")
            return stock(*args, **keywords)

    monkeypatch.setattr(_classes, "central_decoder_classes", lambda core: {**classes, "EnsembleBpLsdDecoder": Lane})
    decoder = vibe("matrix")
    assert decoder.refinement == 0 and "note" not in decoder.explain()
    with pytest.raises(ValueError, match="this lane cannot refine"):
        vibe("matrix", refinement=32)


def test_a_named_repair_budget_too_small_for_the_default_refinement_names_the_remedy(monkeypatch) -> None:
    built, refused = [], []

    class Owner:
        def __init__(self, model, **keywords):
            built.append(keywords.get("repair_workspace_budget_bytes"))
            if keywords.get("refinement"):
                refused.append(ValueError(REPAIR_BUDGET_REFUSAL))
                raise refused[-1]

        def explain(self):
            return {}

    patch_sector_decoder(monkeypatch, Owner)
    told = REPAIR_BUDGET_REFUSAL.replace("repair_workspace_budget_bytes", "repair_memory")  # the caller's word
    with pytest.raises(ValueError) as raised:
        vibe("model", backend="cuda", repair_memory=4096)
    assert str(raised.value) == told + REMEDY
    assert raised.value.__cause__ is refused[0] and built == [4096]  # one construction
    assert isinstance(vibe("model", backend="cuda", repair_memory=4096, refinement=0), Owner)
    with pytest.raises(ValueError) as named:
        vibe("model", backend="cuda", repair_memory=4096, refinement=32)
    assert str(named.value) == told and named.value.__cause__ is None


@pytest.mark.parametrize("shortfall", ["CUDA sector: one shot of this decoder takes 9 MB, more than the free device memory, 4 MB",
                                       REPAIR_BUDGET_REFUSAL])
def test_an_automatic_budget_that_cannot_hold_the_refined_slot_builds_at_order_0(monkeypatch, unwarned, shortfall) -> None:
    """The note names the reason, the record names ``refinement=0`` and the warning comes with the first decoder. A named
    ``memory_budget`` keeps the refusal, with the remedy where the repair's part does not hold the slot; ``'auto'`` is the
    omitted one."""
    class Owner:
        full = True

        def __init__(self, model, **keywords):
            if keywords.get("refinement") or self.full:
                raise ValueError(shortfall)
            self.keywords = keywords

        def explain(self, shots=0, entry_point="batch", num_threads=0):
            return {}

        def configuration(self):
            return _records._configuration(self)

    patch_sector_decoder(monkeypatch, Owner)
    told = shortfall.replace("repair_workspace_budget_bytes", "repair_memory")
    with warnings.catch_warnings(), pytest.raises(ValueError, match="one shot of this decoder takes|cannot fit"):
        warnings.simplefilter("error")
        vibe("model", backend="cuda")
    Owner.full = False
    with pytest.warns(Warned) as caught:
        built = [(budget, vibe("model", backend="cuda", **budget)) for budget in ({}, dict(memory_budget="auto"))]
    assert sum(issubclass(warning.category, Warned) for warning in caught) == 1
    for budget, decoder in built:
        assert "refinement" not in decoder.keywords
        assert decoder.explain()["note"] == (
            f"refinement resolved to 0: the automatic budget cannot hold the refined repair slot ({told})")
        assert decoder.configuration() == {"backend": "cuda", "refinement": 0, **budget}
    with pytest.raises(ValueError, match=f"^{re.escape(told + REMEDY * (shortfall == REPAIR_BUDGET_REFUSAL))}$"):
        vibe("model", backend="cuda", memory_budget=1 << 30)


# ---------------------------------------------------------------------------
# The recorded decoders
# ---------------------------------------------------------------------------

#: The first 16 hex digits of the SHA-256 of the uint8 rows, or of the options as sorted JSON.
RELEASED = {
    "matrix": dict(corrections="0f00f3410509aaae", predictions="c3e80bf9fbbd9208"),
    "circuit": dict(predictions="92c3074fa2e4af3b", options="b01fae2caec726c3"),
}
_STIM_DRAWN_PINS_HOLD = frozen_stim_inputs_hold()  # the surface shots are Stim's seeded draws


def _digest(value) -> str:
    if isinstance(value, dict):
        value = np.frombuffer(json.dumps(value, sort_keys=True, default=str).encode(), np.uint8)
    return hashlib.sha256(np.ascontiguousarray(np.asarray(value, np.uint8)).tobytes()).hexdigest()[:16]


def test_the_decoder_of_a_matrix_is_the_recorded_one() -> None:
    priors = dict(channel_probs=MATRIX["channel_probs"], max_iterations=5, min_sum_normalization=0.875, refinement=32)
    decoder = ldpc.Vibe(H, logical_observables=L, **priors)
    assert _digest(decoder.batch_decode_correction(S)) == RELEASED["matrix"]["corrections"]
    assert _digest(decoder.batch_decode(S)) == RELEASED["matrix"]["predictions"]
    assert (decoder.ensemble_size, decoder.max_iterations, decoder.correction_limit, decoder.failure_aggregate,
            decoder.llr_history, decoder.refinement) == (2, 5, 1, "both", "round_minimum", 32)
    # Above two members under 'combined' no repair row reads the round-minimum history, so the class resolves 'final'.
    for size, aggregate, history in ((4, "combined", "final"), (4, "both", "round_minimum"), (2, "combined", "round_minimum")):
        named = {} if aggregate == "both" else {"_failure_aggregate": aggregate}
        built = ldpc.Vibe(H, ensemble_size=size, **named, **priors)
        assert (built.llr_history, built.failure_aggregate) == (history, aggregate)


def test_the_decoder_of_a_circuit_is_the_recorded_one() -> None:
    from ldpc._sector.keywords import _private_spelling

    for kind in ("circuit", "model", "dem"):
        decoder = vibe(kind)
        rows = decoder.batch_decode(shots())
        assert _digest(rows) == RELEASED["circuit"]["predictions"] or not _STIM_DRAWN_PINS_HOLD
        assert isinstance(options(decoder)["_layered_colouring"], str)
        read = _private_spelling(decoder._resolved_options())  # the record holds the native axis, vectors and colouring
        read["layered_colouring"] = read.pop("_layered_colouring")
        assert _digest(read) == RELEASED["circuit"]["options"]


def test_the_note_on_one_sector_describes_the_selection_that_runs() -> None:
    model = "one sector model"  # every detector is in one sector: nothing to exchange
    assert np.bincount(problem(model).partition.labels, minlength=2).min() == 0
    alone = "sector passing: every detector is in one sector"
    compared = alone + "; stop_at_first_valid_path=False compares "
    for keywords, first, opening in (
            ({}, True, alone + ", so the first path that works wins"),
            (dict(stop_at_first_valid_path=False), False, compared + "all paths"),
            (dict(repair=None), True, alone + ", so the first path that works wins; with repair=None"),
            (dict(repair=None, stop_at_first_valid_path=False), False,
             compared + "the paths that BP solves, the lowest weight wins, and with repair=None")):
        decoder = vibe(model, **keywords)
        note = decoder.explain()["note"]
        assert options(decoder)["stop_at_first_valid_path"] is first and note.startswith(opening)
        unrepaired = "repair" in keywords
        assert ("repair=None" in note) is unrepaired and "repair" in note
        assert not unrepaired or ("two repairs" not in note and "one that BP leaves unsolved" not in note)
        assert ("the first path that works" in note) is first


# ---------------------------------------------------------------------------
# The route a decoder reads back, and Sinter's
# ---------------------------------------------------------------------------

MATRIX_ROUTE, WHOLE, PASSING = _records.MATRIX_ROUTE, _records.WHOLE_MATRIX_ROUTE, _records.SECTOR_PASSING_ROUTE


ON_BOTH_BACKENDS = [
    ("matrix", {}, MATRIX_ROUTE), ("circuit", dict(method="full", max_iterations=5), WHOLE), ("circuit", {}, PASSING),
    ("circuit", dict(window=2), PASSING), ("circuit", dict(window=2, method="full", max_iterations=4), WHOLE)]
CUDA_BUILD = pytest.mark.skipif("cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="optional CUDA build is disabled")


@pytest.mark.parametrize("backend,kind,keywords,route", [
    *(("auto", *cell) for cell in ON_BOTH_BACKENDS), *(pytest.param("cuda", *cell, marks=CUDA_BUILD) for cell in ON_BOTH_BACKENDS),
    ("auto", "matrix", dict(max_iterations=None), MATRIX_ROUTE)], ids=str)
def test_every_decoder_answers_explain_with_its_route(backend, kind, keywords, route) -> None:
    beside = window(kind) if "window" in keywords else {}
    assert vibe(kind, backend=backend, **{**beside, **keywords}).explain()["route"] == route


@pytest.mark.parametrize("cls", [ldpc.BpDecoder, ldpc.BpLsdDecoder, ldpc.BpOsdDecoder, ldpc.LsdDecoder, ldpc.OsdDecoder])
def test_a_single_class_reads_back_its_route_on_a_model(cls) -> None:
    for kind in ("circuit", "dem", "model"):
        assert cls(problem(kind)).explain()["route"] == WHOLE
    assert cls(problem("circuit"), window=2).explain()["route"] == WHOLE
    assert "route" not in cls(H, channel_probs=0.05).explain()


def test_explain_on_a_native_class_that_has_none() -> None:
    """A CUDA class answers with its resolved configuration, the note and the route, and takes what the CPU's takes."""
    class Native:
        _resolved_configuration = {"channel_probs": [0.1, 0.2], "max_iterations": 3}

    for note, source, extra in ((None, None, {}), ("a note", "circuit", {"note": "a note", "route": WHOLE})):
        noted = _records._noted_class(Native, note, source)()
        assert noted.explain() == {**Native._resolved_configuration, **extra}
        assert noted.explain(1, "single", 4) == noted.explain(shots=5, entry_point="batch", num_threads=2)
    for decoder in (vibe("matrix"), noted):
        for arguments, keywords in (((1, "batch", 0, 4), {}), ((), dict(bogus=1))):
            with pytest.raises(TypeError):
                decoder.explain(*arguments, **keywords)
        with pytest.raises(ValueError, match="^entry_point must be batch or single$"):
            decoder.explain(entry_point="invalid")
        with pytest.raises(ValueError, match="^single entry_point requires shots=1$"):
            decoder.explain(2, "single")


def test_the_single_shot_executor_reason_names_the_table_each_local_state_runs() -> None:
    reason = vibe("circuit").explain(1)["effective_executor_reason"]
    assert "integer local state: the width-1 integer table of the same object, else the scalar body" in reason
    assert "float64: the scalar body" in reason


@pytest.mark.parametrize("name", [
    "superdense_cz_d5", "superdense_uniform_d3_p1e-3", "superdense_uniform_d9_p1e-3", "surface_uniform_d5_x_p1e-3", "bb72_cz_d6",
    "bb72_uniform_d6_p1e-3_x", "bb72_uniform_d6_p1e-3_xz", "bb90_uniform_d10_p1e-3_xz", "bb144_uniform_d12_p1e-3_x"])
def test_vibe_and_its_sinter_adapter_take_one_default_route(name: str) -> None:
    """Two sectors from the coordinates, or the whole matrix of a bicycle circuit, whose coordinates name none."""
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder

    dem = packaged_circuit(name).detector_error_model(decompose_errors=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decoder, engine = ldpc.Vibe(dem), SinterDecoder(ldpc.Vibe).compile_decoder_for_dem(dem=dem)._decoder
    assert decoder.explain()["route"] == engine.explain()["route"] == (WHOLE if name.startswith("bb") else PASSING)
    assert type(engine).__name__ == type(decoder).__name__ and isinstance(decoder, SectorDecoder) != name.startswith("bb")


# ---------------------------------------------------------------------------
# How well it decodes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["full", "sector_passing"])
def test_a_repair_solves_what_belief_propagation_leaves_and_most_mistakes_with_it(method: str) -> None:
    """A tenth of these shots is predicted wrongly without a repair and a twenty-fifth with one, LSD or OSD."""
    circuit = surface_circuit(5, p=8e-3)
    events, flips = numpy_shots(raw_matrices(circuit.detector_error_model()), 1500)
    wrong, unsolved = {}, {}
    for repair in (None, "lsd", "osd"):
        rows, details = ldpc.Vibe(circuit, method=method, repair=repair).batch_decode(events, details=True)
        wrong[repair], unsolved[repair] = np.count_nonzero((rows != flips).any(axis=1)), np.count_nonzero(~details.converged)
    assert unsolved[None] > 100 and unsolved["lsd"] == unsolved["osd"] == 0
    assert max(wrong["lsd"], wrong["osd"]) < 0.055 * len(events) and wrong["lsd"] < 0.6 * wrong[None]


# ---------------------------------------------------------------------------
# Models at the edge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["superdense_cz_d5", "bb72_uniform_d6_p1e-3_x"])  # two sectors, and one
@pytest.mark.parametrize("declared", [False, True], ids=["none", "declared but empty"])
def test_a_circuit_without_an_observable_to_predict_is_solved_whole(name: str, declared: bool) -> None:
    """No sector carries an observable, so both are solved and the decoder gives corrections: it is
    ``Vibe(problem, proof="syndrome")``, on the circuit, its sector model and, through Sinter, its detector error model."""
    from ldpc.sector import SectorModel

    stim = pytest.importorskip("stim")
    circuit = stim.Circuit()
    for op in packaged_circuit(name).flattened():
        if op.name != "OBSERVABLE_INCLUDE":
            circuit.append(op)
    if declared:
        circuit.append("OBSERVABLE_INCLUDE", [], 0)
    syndromes = circuit_syndromes(circuit, 64, seed=5)
    model = SectorModel.from_circuit(circuit)
    faults = np.zeros((len(model.parents), circuit.num_detectors), dtype=np.uint8)
    for row, parent in zip(faults, model.parents):
        row[list(parent.detectors)] = 1
    for source in (circuit, model):
        for keywords in ({}, {"method": "sector_passing"}):
            decoder = ldpc.Vibe(source, **keywords)
            assert options(decoder)["proof"] == "syndrome"
            corrections, details = decoder.batch_decode_correction(syndromes, details=True)
            assert details.converged.all()
            np.testing.assert_array_equal(corrections @ faults % 2, syndromes)
            np.testing.assert_array_equal(decoder.batch_decode(syndromes), np.zeros((64, 1)) if declared else corrections)
    np.testing.assert_array_equal(corrections, ldpc.Vibe(model, proof="syndrome").batch_decode_correction(syndromes))
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder

    worker = SinterDecoder(ldpc.Vibe).compile_decoder_for_dem(dem=circuit.detector_error_model())
    predicted = worker.decode_shots_bit_packed(bit_packed_detection_event_data=np.packbits(syndromes, 1, "little"))
    assert predicted.shape == (64, int(declared)) and not predicted.any()


# Three columns have too few orders for two different members, which the constructor says.
@pytest.mark.filterwarnings("ignore:serial ensemble members trace only")
def test_a_model_without_observables_decodes_to_its_corrections_on_the_matrix_route() -> None:
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel("error(0.1) D0\nerror(0.1) D0 D1\nerror(0.1) D1")
    circuit = stim.Circuit("X_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
    for source, keywords, expected in (
            (dem, dict(method="full", max_iterations=3), [[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
            (dem, {}, [[0, 0, 0], [1, 0, 0], [0, 1, 0]]), (circuit, {}, [[0, 0], [1, 0], [1, 1]])):
        decoder = ldpc.Vibe(source, **keywords)
        assert not decoder.has_logical_observables
        for decode in (decoder.batch_decode, decoder.batch_decode_correction):
            assert decode(np.array([[0, 0], [1, 0], [1, 1]], np.uint8)).tolist() == expected


def test_a_circuit_with_pauli_channels_is_read_as_sinter_reads_it() -> None:
    """Biased channels have no exact model: each door takes the one with the parts of a channel as independent errors."""
    stim = pytest.importorskip("stim")
    text = re.sub(r"DEPOLARIZE1\([^)]*\)", "PAULI_CHANNEL_1(0.001, 0.001, 0.02)", str(surface_circuit(p=0.01)))
    pairs = ", ".join(["0.0005"] * 14 + ["0.01"])  # ZZ is the likeliest
    circuit = stim.Circuit(re.sub(r"DEPOLARIZE2\([^)]*\)", f"PAULI_CHANNEL_2({pairs})", text))
    dem = circuit.detector_error_model(approximate_disjoint_errors=True)
    syndromes, flips = circuit.compile_detector_sampler(seed=3).sample(500, separate_observables=True)
    for cls in (ldpc.Vibe, ldpc.BpOsdDecoder):
        predicted = cls(circuit).batch_decode(syndromes)
        np.testing.assert_array_equal(predicted, cls(dem).batch_decode(syndromes))
        assert (predicted != flips).any(axis=1).sum() < flips.any(axis=1).sum() / 2
    read, given = (ldpc.Vibe(source, proof="syndrome").batch_decode_correction(syndromes) for source in (circuit, dem))
    np.testing.assert_array_equal(read, given)
    assert ldpc.dem.compile_dem(circuit).mechanisms == ldpc.dem.compile_dem(dem).mechanisms


@pytest.mark.parametrize("p", [0.7, 1.0])
def test_a_fault_above_one_half_leaves_the_default_paths_soft(p) -> None:
    """The hard paths' rule needs probabilities of at most 1/2. A caller who names them is refused."""
    stim = pytest.importorskip("stim")
    circuit = surface_circuit(rounds=4).flattened()
    tick = [i for i, instruction in enumerate(circuit) if instruction.name == "TICK"][11]
    circuit.insert(tick, stim.CircuitInstruction("X_ERROR", [3], [p]))
    syndromes = circuit_syndromes(circuit, 300, seed=5)
    for source in (circuit, circuit.detector_error_model()):
        for keywords in ({}, {"window": 3}):
            decoder, soft = ldpc.Vibe(source, **keywords), ldpc.Vibe(source, prior_policy="feedback", **keywords)
            np.testing.assert_array_equal(decoder.batch_decode(syndromes), soft.batch_decode(syndromes))
    assert set(options(ldpc.Vibe(circuit))["prior_policy"]) == {"feedback"}
    assert "hard_reweight" in options(ldpc.Vibe(surface_circuit()))["prior_policy"]
    with pytest.raises(ValueError, match="refuses signed priors"):
        ldpc.Vibe(circuit, prior_policy="hard_reweight")
    with pytest.raises(ValueError, match="require prior_policy = hard_reweight"):
        ldpc.Vibe(circuit, hard_reweight_weight=0.5, precision="f32")


# ---------------------------------------------------------------------------
# The class itself
# ---------------------------------------------------------------------------


def test_vibe_is_a_documented_constructor_whose_pages_state_the_librarys_budget() -> None:
    assert ldpc.Vibe.__module__ == "ldpc" and "Vibe" in ldpc.__all__
    assert ldpc.Vibe.__doc__ and ldpc.Vibe.__init__.__doc__ == ldpc.Vibe.__doc__
    assert ldpc.Vibe.__new__.__doc__ == ldpc.BpDecoder.__new__.__doc__ == NEW_DOC
    parameters = inspect.signature(ldpc.Vibe).parameters
    assert next(iter(parameters)) == "problem"
    for key in ("passes", "iterations_per_pass", "proof", "axes", "stream_chunks", "member_cutoff"):
        assert (parameters[key].kind, parameters[key].default) == (inspect.Parameter.KEYWORD_ONLY, None)
    assert f"defaults to {MAX_ITERATIONS} on a matrix" in (ROOT / "docs/options.md").read_text(encoding="utf-8")
    for cls, words in ((ldpc.Vibe, f"Defaults to {MAX_ITERATIONS} on a matrix"),
                       (ldpc.BpDecoder, f"per shot, {MAX_ITERATIONS} by default"),
                       (ldpc.BpLsdDecoder, f"per shot, {MAX_ITERATIONS} by default")):
        assert words in " ".join(cls.__doc__.split())


def test_a_matrix_loads_no_sector_module() -> None:
    result = run_ldpc_python(
        "import sys, ldpc; d = ldpc.Vibe([[1, 1, 0], [0, 1, 1]], channel_probs=0.1, max_iterations=2); "
        "assert isinstance(d, ldpc.Vibe) and isinstance(d, ldpc._EnsembleBpLsdDecoder); "
        "assert 'ldpc.sector' not in sys.modules")
    assert result.returncode == 0, result.stderr
