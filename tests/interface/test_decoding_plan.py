"""The private plan behind windows and composed routes: ``DecodingPlan`` names the inference, ``ExecutionProfile`` the run.

A compiled plan decodes as the class it names, whole and in windows, whatever the batch and the entry. Each
option belongs to one of the two, and an owner that does not take one refuses it before anything is built.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
import os
import platform
import re
from types import SimpleNamespace

import numpy as np
import pytest

import ldpc
import ldpc._decoders.plan_options
from _circuits import circuit as packaged_circuit
from _helpers import (
    chain_problem, CompiledPlan, decoder_named, DecodingPlan, ensemble_native, ExecutionProfile, is_capability_refusal,
    owner_plan, RepairOptions, row_and_flag, rows_and_flags, SectorDecoder, skip_without_cuda, WindowOptions)
from _subprocess import run_ldpc_python
from ldpc._decoders import capabilities
from ldpc._decoders.resolve import LAYERED_INFERRED

MATRIX, PRIORS, SYNDROMES = chain_problem()
OBSERVABLE = np.array([[1, 0, 1, 0, 1]], dtype=np.uint8)
SCALAR = ExecutionProfile(backend="scalar", num_threads=1)
CUDA = ExecutionProfile(backend="cuda")
LSD, OSD = RepairOptions("lsd"), RepairOptions("osd")
ROUND_MINIMUM = RepairOptions("lsd", llr_history="round_minimum")

FAMILIES = {"bp": "BpDecoder", "bp_lsd": "BpLsdDecoder", "bp_osd": "BpOsdDecoder", "lsd": "LsdDecoder", "osd": "OsdDecoder",
            "ensemble_bp": "EnsembleBpDecoder", "ensemble_bp_lsd": "EnsembleBpLsdDecoder", "ensemble_bp_osd": "EnsembleBpOsdDecoder"}


def sector_model(**options):
    """Four detectors, two of each sector and two of each of two rounds, and one observable."""
    stim = pytest.importorskip("stim")
    from ldpc.sector import SectorModel

    dem = stim.DetectorErrorModel("""
        error(0.1) D0 L0
        error(0.08) D1
        error(0.02) D0 D1 L0
        error(0.04) D2 L0
        error(0.06) D3
        error(0.03) D2 D3 L0
    """)
    return SectorModel._from_dem(dem, partition=[0, 1, 0, 1], **options)


def sector_plan(repair=None, window=None, precision=None, **options) -> DecodingPlan:
    return DecodingPlan("vibe", precision=precision, repair=repair, window=window, options={**options, "method": "sector_passing"})


def compiled(plan, execution=SCALAR, **keywords) -> CompiledPlan:
    """A plan on the chain, or on the sector model, with the rounds of its window. Skips where the build lacks a part."""
    sector = plan.options.get("method") == "sector_passing"
    if plan.window is not None:
        keywords.setdefault("detector_rounds", [0, 0, 1, 1] if sector else range(4))
    try:
        return plan.compile(sector_model() if sector else MATRIX, execution=execution,
                            **({} if sector else {"channel_probs": PRIORS}), **keywords)
    except RuntimeError as error:
        if (is_capability_refusal(error) or str(error) == "PathParallelLatency requires a build with OpenMP support"
                or "no cuda-capable device" in str(error).lower()):
            pytest.skip(str(error))
        raise


def same_results(actual, expected) -> None:
    for got, want in zip(rows_and_flags(actual), rows_and_flags(expected), strict=True):
        np.testing.assert_array_equal(got, want)


# ---------------------------------------------------------------------------
# A compiled plan decodes as the class it names
# ---------------------------------------------------------------------------

_BP = dict(max_iterations=5)
_COHORT = [ensemble_native.SerialEnsembleMember(ensemble_native.SerialEnsembleAxis.HorizontalChecks, order)
           for order in ([0, 1, 2, 3], [3, 2, 1, 0])]


@pytest.mark.parametrize("family,options,precision", [
    ("bp", _BP, "f32"), ("bp", dict(max_iterations=6, schedule="SerialVerticalBitwise"), "f32"), ("bp", _BP, "i16"),
    ("bp", dict(_BP, schedule="SerialHorizontalCheckwise"), "i8"), ("bp", dict(max_iterations=0), "f32"),
    ("bp", dict(_BP, layers=[[3], [2], [1], [0]]), "f32"), ("bp", dict(_BP, layers=[[0, 2], [1, 3]]), "f32"),
    ("bp_lsd", _BP, "f32"), ("bp_lsd", _BP, "f64"), ("bp_lsd", _BP, "i8"), ("bp_osd", _BP, "f32"),
    ("bp_osd", dict(_BP, schedule="SingleScanFlooding"), "f32"), ("lsd", {}, "f32"), ("lsd", {}, "f64"),
    ("lsd", dict(bits_per_step=2), "f32"), ("osd", {}, "f32"),
    *((family, dict(_BP, ensemble_size=2, correction_limit=1, schedule="SerialHorizontalCheckwise"), "f32")
      for family in ("ensemble_bp", "ensemble_bp_lsd", "ensemble_bp_osd")),
    pytest.param("ensemble_bp", dict(_BP, members=_COHORT), "f32", id="ensemble_bp-two named orders-f32"),
], ids=str)
def test_a_plan_decodes_as_its_class_under_each_entry(family, options, precision) -> None:
    priors = dict(channel_probs=PRIORS, logical_observables=OBSERVABLE)
    direct = decoder_named(FAMILIES[family])(MATRIX, precision=precision, backend="scalar", **priors, **options)
    plan = owner_plan(family, options=options, precision=precision)
    owner = compiled(plan, ExecutionProfile("scalar", 2), logical_observables=OBSERVABLE)
    assert isinstance(owner, CompiledPlan) and owner.diagnostics["requested"]["num_threads"] == 2
    rows, details = owner.batch_decode_correction(SYNDROMES, details=True)
    np.testing.assert_array_equal(rows, direct.batch_decode_correction(SYNDROMES))
    np.testing.assert_array_equal(details.converged, (rows @ MATRIX.T % 2 == SYNDROMES).all(axis=1))
    np.testing.assert_array_equal([owner.decode_correction(syndrome) for syndrome in SYNDROMES], rows)
    predicted = rows @ OBSERVABLE.T % 2
    same_results(owner.batch_decode(SYNDROMES, details=True), (predicted, details))
    np.testing.assert_array_equal([owner.decode(syndrome) for syndrome in SYNDROMES], predicted)
    assert row_and_flag(owner.batch_decode, SYNDROMES[5])[1] == details.converged[5]


@pytest.mark.parametrize("family,options,precision", [
    ("bp_lsd", dict(_BP, schedule="SerialHorizontalCheckwise"), "f32"), ("ensemble_bp_osd", dict(_BP, ensemble_size=2), "f32"),
    ("bp", dict(_BP, schedule="SerialHorizontalCheckwise"), "i8"),
    *((family, dict(max_iterations=1, ensemble_size=2, seed=69, layered=True, schedule="SerialVerticalBitwise",
                    fractional_bits=fraction), precision)
      for family in ("ensemble_bp_lsd", "ensemble_bp_osd") for precision, fraction in (("i8", 0), ("i8", 2), ("i16", 6)))], ids=str)
def test_a_window_over_every_round_is_the_whole_plan_and_a_shorter_one_proves_its_rows(family, options, precision) -> None:
    plan = owner_plan(family, options=options, precision=precision)
    execution = ExecutionProfile("scalar" if precision == "f32" else "auto", 2)
    whole = compiled(plan, execution, logical_observables=OBSERVABLE)
    for width in (4, 3):
        owner = compiled(replace(plan, window=WindowOptions(width, chunk_shots=3)), execution, logical_observables=OBSERVABLE)
        rows, details = owner.batch_decode_correction(SYNDROMES, details=True)
        np.testing.assert_array_equal(details.converged, (rows @ MATRIX.T % 2 == SYNDROMES).all(axis=1))
        predicted, again = owner.batch_decode(SYNDROMES, details=True)
        np.testing.assert_array_equal(predicted, rows @ OBSERVABLE.T % 2)
        np.testing.assert_array_equal(again.converged, details.converged)
        np.testing.assert_array_equal([owner.decode_correction(syndrome) for syndrome in SYNDROMES], rows)
        if width == 4:
            np.testing.assert_array_equal(rows, whole.batch_decode_correction(SYNDROMES))
        assert len(owner.diagnostics["inners"]) == owner._decoder.plan.window_count
        assert {inner.fractional_bits for inner in owner._decoder._inners if "fractional_bits" in options} <= {
            options.get("fractional_bits")}
        assert {inner.precision for inner in owner._decoder._inners} == {precision}


@pytest.mark.parametrize("family", ("bp_lsd", "ensemble_bp_osd", "sector"))
@pytest.mark.parametrize("windowed", (False, True))
@pytest.mark.parametrize("entry", ("batch_decode", "batch_decode_correction"))
def test_batches_of_any_size_decode_as_one_batch_and_own_their_output(family, windowed, entry) -> None:
    if family == "sector":
        plan = sector_plan(RepairOptions("none"), WindowOptions(1) if windowed else None, passes=3, iterations_per_pass=[1, 2, 1],
                           ensemble_size=2)
        observable = {}
    else:
        plan = owner_plan(family, options={"max_iterations": 3}, window=WindowOptions(3) if windowed else None)
        observable = {"logical_observables": OBSERVABLE}
    owner, reference = (compiled(plan, **observable) for _ in range(2))
    counts, native = (0, 1, 9, 3, 0, 16), owner._decoder
    whole = rows_and_flags(getattr(reference, entry)(np.vstack([SYNDROMES[:count] for count in counts]), details=True))
    results = [rows_and_flags(getattr(owner, entry)(SYNDROMES[:count], details=True)) for count in counts]
    # A later call and the owner's release leave each result as it was.
    owner.batch_decode_correction(np.tile(SYNDROMES, (3, 1)))
    assert owner._decoder is native
    del owner, native
    for start, count, result in zip(np.cumsum((0, *counts)), counts, results):
        for value, wanted in zip(result, whole, strict=True):
            np.testing.assert_array_equal(value, wanted[start:start + count])


@pytest.mark.parametrize("family", ("bp_lsd", "bp_osd", "ensemble_bp_lsd", "ensemble_bp_osd"))
def test_a_batch_marks_the_shot_that_no_correction_explains(family) -> None:
    matrix, shots = np.array([[1], [1]], dtype=np.uint8), np.array([[1, 1], [1, 0], [0, 0]], dtype=np.uint8)
    owner = owner_plan(family, options={"max_iterations": 1}).compile(
        matrix, channel_probs=[.1], logical_observables=[[1]], execution=ExecutionProfile("scalar", 2))
    rows, details = owner.batch_decode_correction(shots, details=True)
    np.testing.assert_array_equal(details.converged, [True, False, True])
    np.testing.assert_array_equal((rows @ matrix.T % 2 == shots).all(axis=1), details.converged)
    same_results(owner.batch_decode(shots, details=True), (rows, details))
    one, valid = row_and_flag(owner.batch_decode_correction, shots[1])
    assert not valid and np.array_equal(one, rows[1])


@pytest.mark.parametrize("window", [None, WindowOptions(3)], ids=["whole", "window"])
def test_one_shot_takes_every_form_of_a_row_and_refuses_what_the_batch_refuses(window) -> None:
    owner, row = compiled(DecodingPlan("bp", options={"max_iterations": 4}, repair=LSD, window=window)), SYNDROMES[5]
    correction, satisfied = row_and_flag(owner.batch_decode_correction, row)
    for form in (row, np.repeat(row, 2)[::2], row.astype(bool), row.astype(np.int64), row.tolist()):
        np.testing.assert_array_equal(owner.decode_correction(form), correction)
        assert bool(owner.converged) is satisfied
    for refused in (np.full_like(row, 2), [2] * len(row)):
        with pytest.raises((ValueError, RuntimeError), match="binary"):
            owner.decode_correction(refused)
    with pytest.raises(ValueError, match="one-dimensional"):
        owner.decode(SYNDROMES)
    with pytest.raises(ValueError, match="num_threads"):
        owner.batch_decode(SYNDROMES, num_threads=-1)


def test_a_chunk_cap_of_a_window_changes_no_row_and_holds_the_memory() -> None:
    reference = compiled(DecodingPlan("lsd", window=WindowOptions(3)))
    assert (reference._decoder.chunk_shots, reference._decoder.resolved_chunk_shots) == (None, 1024)
    for cap in (1, 3, 9):
        owner = compiled(DecodingPlan("lsd", window=WindowOptions(3, chunk_shots=cap)))
        assert (owner._decoder.chunk_shots, owner._decoder.resolved_chunk_shots) == (cap, cap)
        same_results(owner.batch_decode(SYNDROMES, details=True), reference.batch_decode(SYNDROMES, details=True))
        retained = owner._decoder.workspace_bytes
        owner.batch_decode(np.tile(SYNDROMES, (4, 1)))
        assert owner._decoder.workspace_bytes == retained


# ---------------------------------------------------------------------------
# One place for each option
# ---------------------------------------------------------------------------


def test_a_plan_copies_its_options_and_cannot_be_changed() -> None:
    order = [[0], [1], [2], [3]]
    options = {"layers": order, "max_iterations": 5}
    plan = DecodingPlan("bp", options=options)
    options["max_iterations"] = 10
    order.reverse()
    assert dict(plan.options) == {"layers": ((0,), (1,), (2,), (3,)), "max_iterations": 5, "layered": True}
    with pytest.raises(TypeError):
        plan.options["max_iterations"] = 20
    with pytest.raises(FrozenInstanceError):
        plan.precision = "f64"


def execution_vocabulary() -> list[str]:
    return sorted({name for row in ldpc._native_core._plan_owner_specs() for name, entry in row["keywords"].items()
                   if entry["scope"] == "execution" and not entry["field"]})


def test_an_execution_key_belongs_in_the_profile_and_any_other_in_the_plan() -> None:
    vocabulary = execution_vocabulary()
    assert {"_simd_mode", "path_refill", "chunk_shots", "repair_pool_budget_bytes", "use_cuda_graph",
            "_execution_policy", "collect_statistics", "collect_posteriors", "stream_chunks", "lsd_local_columns", "lsd_local_rows",
            "lsd_overflow_slots"} <= set(vocabulary)
    for key in (*vocabulary, "backend", "num_threads"):
        with pytest.raises(ValueError, match="ExecutionProfile"):
            DecodingPlan("bp", options={key: 1})
        assert key in ("backend", "num_threads") or ExecutionProfile(options={key: 1}).options[key] == 1
    for key in ("max_iterations", "member_cutoff", "not_a_native_control"):
        with pytest.raises(ValueError, match=rf"^options \['{key}'\] belong in DecodingPlan.options$"):
            ExecutionProfile(options={key: 1})


#: What is refused, by a call that builds or validates a plan, and in which words.
REFUSED = {
    "layered None": (lambda: DecodingPlan("bp", options={"layered": None}), "layered must be explicit"),
    "members beside layered": (lambda: DecodingPlan("vibe", options={"members": _COHORT, "layered": False}),
                               "explicit members cannot be combined with"),
    "sector backend": (lambda: sector_plan(backend="scalar"), "ExecutionProfile"),
    "route word": (lambda: DecodingPlan("vibe", options={"method": "matrix"}),
                   r"^DecodingPlan\('vibe'\): method must be 'sector_passing' or 'full'; got 'matrix'"),
    "route number": (lambda: DecodingPlan("vibe", options={"method": 2}),
                     r"^DecodingPlan\('vibe'\): method must be 'sector_passing' or 'full'; got 2"),
    "route of bp": (lambda: DecodingPlan("bp", options={"method": "full"}),
                    r"^options \['method'\] choose the route of DecodingPlan\('vibe'\), not of family 'bp'$"),
    **{f"{family} {key}": (lambda family=family, key=key: owner_plan(family, precision="f64", options={key: 2}), "direct order-zero")
       for family, key in (("lsd", "osd_order"), ("osd", "osd_order"), ("osd", "bits_per_step"), ("lsd", "repair"))},
    **{f"threads {value}": (lambda value=value: ExecutionProfile(num_threads=value), "num_threads") for value in (True, -1, 1.5, 2**32)},
    **{f"chunk {value}": (lambda value=value: WindowOptions(3, chunk_shots=value), "chunk_shots") for value in (0, -1, True, 1.5)},
    # an owner that does not take a key says which do
    **{f"bp member_cutoff {backend}": (
        lambda backend=backend: DecodingPlan("bp", options=dict(_BP, member_cutoff="complete_round")).validate(
            ExecutionProfile(backend=backend), problem=MATRIX), "member_cutoff is not accepted") for backend in ("scalar", "cuda")},
    **{f"cuda {key}": (lambda key=key: sector_plan().validate(ExecutionProfile(backend="cuda", options={key: 1})),
                       f"{key} is not accepted") for key in ("_force_lane_width", "path_refill")},
    **{f"cuda {family} {key}": (
        lambda family=family, key=key: owner_plan(family, options={} if family == "osd" else _BP).validate(
            ExecutionProfile(backend="cuda", options={key: 8}), problem="pcm"), f"{key} is not accepted")
       for family in ("bp_osd", "ensemble_bp_osd", "osd") for key in ("lsd_local_columns", "lsd_local_rows", "lsd_overflow_slots")},
    "cuda hard paths": (lambda: sector_plan(ROUND_MINIMUM, precision="i16", ensemble_size=2, prior_policy=[
        "feedback", "hard_reweight"]).validate(CUDA), "integer hard-reweight and per-path .*; omit precision"),
    "negative fraction": (lambda: compiled(DecodingPlan("bp", precision="i8", options=dict(_BP, fractional_bits=-1))),
                          "fractional_bits must be a whole number of at least 0, or 'auto'; got -1"),
    "cuda i8 fraction": (lambda: compiled(DecodingPlan("bp", precision="i8", repair=LSD, options=dict(_BP, fractional_bits=7)), CUDA),
                         "must be from 0 to 6 with precision='i8'"),
    **{f"{family} {precision} {door}": (
        lambda family=family, precision=precision, door=door: (
            owner_plan(family, precision=precision).validate() if door == "validate" else compiled(owner_plan(family, precision=precision))),
        rf"{FAMILIES[family]}: precision='{precision}'")
       for family in ("lsd", "osd") for precision in ("i16", "i8") for door in ("validate", "compile")},
    "sector fallback": (lambda: sector_plan(RepairOptions("lsd", _fallback="full")).validate(CUDA, problem="sector_model"),
                        r"stage one 'vibe' \(method='sector_passing'\)"),
    "matrix fallback": (lambda: DecodingPlan("vibe", options=_BP, repair=RepairOptions("lsd", _fallback="full")).validate(problem="pcm"),
                        "stage one 'vibe' on "),
    # a problem the plan does not decode
    "no rounds": (lambda: DecodingPlan("bp", window=WindowOptions(2)).compile(MATRIX, channel_probs=PRIORS),
                  "require explicit detector_rounds"),
    "no window": (lambda: DecodingPlan("bp").compile(MATRIX, channel_probs=PRIORS, detector_rounds=range(4)), "requires WindowOptions"),
    "priors twice": (lambda: DecodingPlan("bp").compile(sector_model(), channel_probs=[.1] * 6), "supplies channel priors"),
    **{f"no budget {family}": (lambda family=family: compiled(owner_plan(family)), ": max_iterations is required$")
       for family in ("bp", "bp_lsd", "ensemble_bp_osd")},
    "check_order": (lambda: compiled(DecodingPlan("bp", options=dict(_BP, check_order=[3, 2, 1, 0]))),
                    "check_order is a second spelling.*layers="),
    "bit_order": (lambda: compiled(DecodingPlan("bp", options=dict(_BP, bit_order=[3, 2, 1, 0]))),
                  "bit_order is a second spelling.*layers="),
    "message_bits": (lambda: compiled(DecodingPlan("bp", options=dict(_BP, message_bits=8))), "message_bits is a second spelling"),
    "message_bits window": (lambda: compiled(DecodingPlan("bp", options=dict(_BP, message_bits=8), window=WindowOptions(3))),
                            "message_bits is a second spelling"),
    "sector repair_policy": (lambda: compiled(sector_plan(ensemble_size=2, repair_policy="every_path")),
                             "^SectorDecoder got an unexpected keyword argument 'repair_policy'$"),
}


@pytest.mark.parametrize("name", REFUSED)
def test_a_plan_that_cannot_run_is_refused_in_words_that_name_the_key(name: str) -> None:
    call, words = REFUSED[name]
    with pytest.raises(ValueError, match=words):
        call()


def test_a_wrong_problem_or_an_unknown_keyword_is_a_type_error() -> None:
    with pytest.raises(TypeError, match=r"^the sector route \(DecodingPlan\('vibe', options=\{'method': 'sector_passing'\}\)\) "
                                        r"requires a SectorModel$"):
        sector_plan().compile(MATRIX, channel_probs=PRIORS)
    for family in ("bp", "ensemble_bp", "ensemble_bp_lsd"):  # a plan holds its options as given; the owner refuses the key
        with pytest.raises(TypeError, match="got an unexpected keyword 'bogus'$"):
            compiled(owner_plan(family, options=dict(_BP, bogus=0)))


@pytest.mark.parametrize("family", [*FAMILIES, "sector"])
def test_an_execution_key_the_owner_does_not_take_is_refused_before_anything_is_built(family) -> None:
    """The native table says which owner takes which key, on which device and at which precision."""
    keywords = {row["family"]: row for row in ldpc._native_core._plan_owner_specs()}[family]["keywords"]
    plan = sector_plan() if family == "sector" else owner_plan(family, options={} if family in ("lsd", "osd") else _BP)
    windowed = replace(plan, window=WindowOptions(2))
    refused = 0
    for key in execution_vocabulary():
        entry = keywords.get(key)
        execution = ExecutionProfile(num_threads=1, options={key: 1})
        if entry is not None and "cpu" in entry["devices"] and plan.precision in (entry["precisions"] or [plan.precision]):
            continue
        refused += 1
        # The refusal names the owner in the plan's words: an ensemble owner as 'vibe', the sector one with its route.
        words = re.escape(f"{ldpc._decoders.plan_options._owner_word(family)}: {key} is not accepted (accepted by: ")
        for call in (lambda: plan.validate(execution, problem=sector_model() if family == "sector" else MATRIX),
                     lambda: compiled(plan, execution), lambda: compiled(windowed, execution)):
            with pytest.raises(ValueError, match=words):
                call()
    assert refused


def test_the_keys_that_an_owner_takes_on_each_backend() -> None:
    rows = capabilities.plan_owner_capabilities(ldpc._core).values()
    cutoff = [row for row in rows if "member_cutoff" in row.keywords]
    assert {row.owner for row in cutoff} >= {"EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder"}
    assert all(row.accepts("member_cutoff", backend, "f32", scope="inference") for row in cutoff for backend in ("cpu", "cuda"))
    for backend in ("scalar", "cuda"):
        execution = ExecutionProfile(backend=backend)
        for cutoff in ("complete_round", "arrival"):
            plan = DecodingPlan("vibe", options=dict(_BP, member_cutoff=cutoff), repair=LSD)
            plan.validate(execution, problem=MATRIX)
        for precision in ("f32", "f64", "i8", "i16"):  # soft sector paths of any precision, one or one a path
            for window in (None, WindowOptions(2)):
                sector_plan(ROUND_MINIMUM, window, precision).validate(execution)
                sector_plan(ROUND_MINIMUM, window, ensemble_size=2, precision=["i16", "f32"]).validate(execution)
    sector_plan(ROUND_MINIMUM, precision="i16", ensemble_size=2, prior_policy=["feedback", "hard_reweight"]).validate(SCALAR)
    sector_plan().validate(ExecutionProfile(backend="scalar", options={"_force_lane_width": 1, "path_refill": 1}))
    arena = {"lsd_local_columns": 8, "lsd_local_rows": 8, "lsd_overflow_slots": 8}
    for family in ("bp_lsd", "ensemble_bp_lsd", "lsd"):
        owner_plan(family, options={} if family == "lsd" else _BP).validate(ExecutionProfile(backend="cuda", options=arena), problem="pcm")
    # Without a problem, a key that any candidate owner takes passes.
    read = DecodingPlan("bp", options=_BP, repair=LSD).validate(ExecutionProfile(options={"repair_pool_budget_bytes": 64}))
    assert set(read["owners"]) == {"bp_lsd"} and read["backend_resolved"] == ldpc._native_core._resolve_backend_request("auto")
    compiled(sector_plan(stop_at_first_valid_path=True), ExecutionProfile(num_threads=1, options={"path_refill": True}))
    # message_bits is a keyword of the CUDA owners: a plan keeps it as written
    assert DecodingPlan("bp", options=dict(_BP, message_bits=8)).options["message_bits"] == 8
    assert sector_plan(message_bits=8).precision is None


@pytest.mark.parametrize("members, named, expected", [
    (1, "ShotParallel", "ShotParallel"), (2, "PathParallelLatency", "PathParallelLatency"), (2, "ShotParallel", "ShotParallel")])
def test_validate_names_the_executor_that_a_cohort_runs(members: int, named: str, expected: str) -> None:
    plan = DecodingPlan("vibe", options=dict(_BP, members=_COHORT[:members]))
    execution = ExecutionProfile(options={"_execution_policy": named})
    assert plan.validate(execution, problem=MATRIX)["_execution_policy"] == (
        compiled(plan, execution)._decoder._execution_policy.name) == expected


def test_the_owner_is_built_with_the_plans_keywords_and_no_others(monkeypatch) -> None:
    calls = []

    def recorded(name):
        native = decoder_named(name)

        def construct(*args, **keywords):
            calls.append(keywords)
            return SimpleNamespace(layered=True) if keywords.get("backend") == "cuda" else native(*args, **keywords)

        construct._ldpc_spec = native._ldpc_spec  # validate reads the owner's precision rule
        monkeypatch.setattr(ldpc, name, construct)

    for name in ("LsdDecoder", "OsdDecoder", "BpLsdDecoder"):
        recorded(name)
    for family in ("lsd", "osd"):  # a solver has no layers
        compiled(owner_plan(family), ExecutionProfile("scalar"))
        assert "layered" not in owner_plan(family).options and "layered" not in calls.pop()
    from ldpc.window import SlidingWindowDecoder

    monkeypatch.setattr(SlidingWindowDecoder, "_initialise", lambda self, *args: None)
    execution = {"collect_posteriors": False, "use_cuda_graph": True, "stream_chunks": True}
    plan = DecodingPlan("bp", precision="i8", options={"max_iterations": 7, "fractional_bits": 2}, repair=LSD)
    compiled(plan, ExecutionProfile("cuda", options=execution))
    expected = dict(execution, backend="cuda", layered=LAYERED_INFERRED, precision="i8", fractional_bits=2, max_iterations=7)
    assert {key: calls[0].get(key) for key in expected} == expected
    calls.clear()
    with pytest.raises(ValueError, match="must be from 0 to 6 with"):
        compiled(replace(plan, options={"max_iterations": 7, "fractional_bits": 7}), ExecutionProfile("cuda"))
    assert not calls


# ---------------------------------------------------------------------------
# The two routes of the family 'vibe'
# ---------------------------------------------------------------------------


def test_a_vibe_plan_runs_the_route_its_options_choose() -> None:
    for options, stage in (({}, "ensemble_bp"), ({"method": "full"}, "ensemble_bp"), ({"method": "sector_passing"}, "sector")):
        plan = DecodingPlan("vibe", options=options)
        assert (plan.family, plan._stage) == ("vibe", stage) and options.items() <= plan.options.items()
    owner = compiled(DecodingPlan("vibe", options=dict(_BP, ensemble_size=2), repair=LSD))
    assert type(owner._decoder).__name__ == "_EnsembleBpLsdDecoderF32" and owner.explain()["inference"]["family"] == "vibe"
    sector = compiled(sector_plan(ensemble_size=2))
    assert type(sector._decoder).__name__ == "_SectorDecoder" and "method" not in sector._decoder.explain()["options"]
    assert sector._plan.options["method"] == "sector_passing"
    # method='full' names the route a plan runs without it, on a sector model too, whole and windowed.
    model, base = sector_model(), dict(_BP, ensemble_size=2)
    for window, rounds in ((None, {}), (WindowOptions(2), {"detector_rounds": [0, 0, 1, 1]})):
        named, bare = (DecodingPlan("vibe", options=options, repair=LSD, window=window).compile(model, **rounds)
                       for options in ({**base, "method": "full"}, base))
        same_results(named.batch_decode_correction(SYNDROMES, details=True), bare.batch_decode_correction(SYNDROMES, details=True))


def test_the_defaults_of_a_sector_plan() -> None:
    plan = sector_plan()
    read = dict(ensemble_size=8, layered=True, stop_at_first_valid_path=False)
    assert {key: plan.options[key] for key in read} == read and plan.repair == LSD
    owner = compiled(plan)
    read.update(interface_rule="exact", repair="lsd")
    assert {key: owner._decoder.explain()["options"][key] for key in read} == read
    assert owner.explain()["repair"]["resolved"]["sector_repair"] == "every_path"
    assert owner.batch_decode(SYNDROMES).shape == (16, 1) and owner.batch_decode(SYNDROMES, details=True)[1].converged.all()
    limited = sector_plan(ensemble_size=2, stop_at_first_valid=True, correction_limit=1)
    assert limited.repair == LSD and compiled(limited).explain()["repair"]["resolved"]["sector_repair"] == "every_path"
    for norms in ([0.75], [0.75, 0.875]):  # a list of one entry a path sizes the cohort
        assert sector_plan(min_sum_normalization=norms).options["ensemble_size"] == len(norms) == (
            SectorDecoder(sector_model(), min_sum_normalization=norms).explain()["options"]["ensemble_size"])
    with pytest.raises(ValueError, match="^min_sum_normalization requires one entry per path$"):
        SectorDecoder(sector_model(), min_sum_normalization=[])
    for cutoff in ("complete_round", "arrival"):
        owner = compiled(sector_plan(ensemble_size=2, stop_at_first_valid=True, correction_limit=1, member_cutoff=cutoff))
        assert owner._decoder.explain()["options"]["member_cutoff"] == owner._plan.options["member_cutoff"] == cutoff


def test_a_sector_plan_is_layered_unless_its_orders_are_named() -> None:
    for plan in (sector_plan(), sector_plan(window=WindowOptions(2))):
        assert plan.options["layered"] is replace(plan).options["layered"] is DecodingPlan("vibe", options=plan.options).options["layered"] is True
    assert sector_plan(layered=False).options["layered"] is False
    assert "layered" not in sector_plan(_explicit_orders=[[0], [0]]).options


@pytest.mark.parametrize("window", [None, WindowOptions(2)], ids=["whole", "window"])
def test_a_sector_plan_reads_back_the_schedule_of_each_axis(window) -> None:
    names = {"horizontal": "SerialHorizontalCheckwise", "vertical": "SerialVerticalBitwise"}
    for axes, expected in ((None, names["horizontal"]), ("vertical", names["vertical"]),
                           (["horizontal", "vertical"], tuple(names.values()))):
        plan = sector_plan(window=window, **({} if axes is None else {"axes": axes}))
        assert compiled(plan).explain()["inference"]["resolved_schedule"] == expected


@pytest.mark.parametrize("options", [
    {}, {"passes": 2}, {"passes": 5, "iterations_per_pass": [3, 4, 2, 3, 2]},
    {"passes": 3, "iterations_per_pass": [3, 6, 3], "ensemble_size": 2, "direction": "alternate",
     "_min_feedback_visits": 1, "stop_at_first_valid": True, "stop_at_first_valid_path": False}], ids=str)
def test_the_pass_plan_of_a_compiled_plan_is_its_decoders_and_a_copy(options) -> None:
    owner = compiled(sector_plan(**options))
    paths = range(owner._decoder.explain()["options"]["ensemble_size"])
    before, description = [owner.pass_plan(path) for path in paths], owner.explain()["description"]
    assert before == [owner._decoder.pass_plan(path) for path in paths]
    assert owner._decoder.explain()["description"] in description and "requested execution: backend=scalar" in description
    owner.batch_decode(SYNDROMES)
    assert [owner.pass_plan(path) for path in paths] == before and owner.explain()["description"] == description
    before[0]["iterations_per_pass"][0] = -1
    assert owner.pass_plan()["iterations_per_pass"][0] > 0


def test_a_pass_plan_states_where_each_pass_reads_and_may_stop() -> None:
    options = dict(passes=3, iterations_per_pass=[3, 6, 3])
    plan = compiled(sector_plan(direction="sector_0_first", _min_feedback_visits=1, stop_at_first_valid=True, **options)).pass_plan()
    expected = dict(sectors=[0, 1, 0], iterations_per_pass=[3, 6, 3], iterations_per_sector=(6, 6), source_generation=[0, 0, 1],
                    feedback_visits=[0, 0, 1], can_stop=[False, False, True])
    assert {key: plan[key] for key in expected} == expected
    windowed = compiled(sector_plan(window=WindowOptions(1), ensemble_size=2, direction="alternate", **options))
    inners = windowed._decoder._inners
    assert repr(windowed._decoder.plan) in windowed.explain()["description"]
    for window, inner in enumerate(inners):
        assert [windowed.pass_plan(path, window=window) for path in range(2)] == [inner.pass_plan(path) for path in range(2)]
    whole, solver = compiled(sector_plan()), compiled(DecodingPlan("lsd"))
    for owner, arguments, keywords, words in (
            (windowed, (), {}, "explicit window index"), (windowed, (), dict(window=len(inners)), "window index is out of range"),
            *((windowed, (), dict(window=wrong), "window") for wrong in (True, -1, 1.5)),
            *((windowed, (wrong,), dict(window=0), "path") for wrong in (True, -1, 1.5)),
            (whole, (), dict(window=0), "window index requires"), (whole, (8,), {}, "path index is out of range"),
            (solver, (), {}, "available on the sector route")):
        with pytest.raises(ValueError, match=words):
            owner.pass_plan(*arguments, **keywords)
    assert "family=lsd" in solver.explain()["description"] and "requested inference options:" in solver.explain()["description"]


def test_a_sector_plan_whole_and_in_windows_and_its_model_as_one_matrix() -> None:
    model = sector_model()
    plan = sector_plan(passes=3, iterations_per_pass=[2, 4, 2], ensemble_size=2, _min_feedback_visits=1)
    owner = compiled(plan, ExecutionProfile("scalar", 2))
    rows, details = owner.batch_decode_correction(SYNDROMES, details=True)
    np.testing.assert_array_equal(details.converged, owner.diagnostics["routes"] != 5)
    np.testing.assert_array_equal([owner.decode_correction(syndrome) for syndrome in SYNDROMES], rows)
    assert owner._decoder.explain()["options"]["_min_feedback_visits"] == 1
    assert owner.diagnostics["native"]["last_result"] == owner._decoder.last_result
    assert compiled(replace(plan, window=WindowOptions(1))).batch_decode(SYNDROMES, details=True)[1].converged.all()
    same_results(compiled(replace(plan, window=WindowOptions(2))).batch_decode_correction(SYNDROMES, details=True), (rows, details))
    checks, observables = np.zeros((6, 4), dtype=np.uint8), np.zeros((6, 1), dtype=np.uint8)
    for column, parent in enumerate(model.parents):
        checks[column, list(parent.detectors)] = 1
        observables[column, list(parent.observables)] = 1
    matrix = DecodingPlan("bp", options=_BP, repair=LSD).compile(model, execution=SCALAR)
    corrections = matrix.batch_decode_correction(SYNDROMES)
    np.testing.assert_array_equal(corrections @ checks % 2, SYNDROMES)
    np.testing.assert_array_equal(matrix.batch_decode(SYNDROMES), corrections @ observables % 2)


def test_a_window_keeps_the_decomposition_of_its_model() -> None:
    plan = sector_plan(window=WindowOptions(1), passes=3, iterations_per_pass=[2, 4, 2])
    owner = plan.compile(sector_model(decomposition="parent", max_row_xors=1), detector_rounds=[0, 0, 1, 1], execution=SCALAR)
    for inner in owner._decoder._inners:
        assert inner.model.census["decomposition"] == "parent" and inner.model._source["max_row_xors"] == 1
        assert inner.model.sector_matrix(0).shape[1] == 2  # two columns with one projection, which a compact graph merges
    assert row_and_flag(owner.batch_decode, np.ones(4, dtype=np.uint8))[1]


# ---------------------------------------------------------------------------
# The backend word
# ---------------------------------------------------------------------------

BACKEND_PLANS = {"bp": DecodingPlan("bp", options=_BP), "ensemble_bp": DecodingPlan("vibe", options=dict(_BP, ensemble_size=2)),
                 "sector": DecodingPlan("vibe", options={"method": "sector_passing"}),
                 "window": DecodingPlan("bp", options=_BP, window=WindowOptions(2))}


def _backend_refusals(backend: str = "avx512") -> list[str]:
    said = []
    calls = [lambda plan=plan: compiled(plan, ExecutionProfile(backend=backend, num_threads=1)) for plan in BACKEND_PLANS.values()]
    for call in (*calls, lambda: sector_plan().validate(ExecutionProfile(backend=backend))):
        with pytest.raises(ValueError) as refused:
            call()
        said.append(str(refused.value))
    return said


def test_a_backend_the_host_or_the_process_excludes_is_refused_in_one_sentence_by_every_owner() -> None:
    code = "import json; from test_decoding_plan import _backend_refusals; print(json.dumps(_backend_refusals()))"
    path = os.pathsep.join([os.path.dirname(__file__), os.environ.get("PYTHONPATH", "")])
    capped = run_ldpc_python(code, env=dict(os.environ, LDPC_SIMD_BACKEND="avx2", OMP_NUM_THREADS="1", PYTHONPATH=path))
    assert capped.returncode == 0, capped.stderr
    said = [json.loads(capped.stdout.strip().splitlines()[-1])]
    try:
        ldpc._native_core._resolve_backend_request("avx512")
    except RuntimeError:
        said.append(_backend_refusals())
    for sentences in said:
        assert len(sentences) == 5 and len(set(sentences)) == 1
        assert sentences[0].startswith("ExecutionProfile: backend='avx512'")


def test_the_neon_word_runs_the_scalar_routes_of_an_x86_host() -> None:
    if platform.machine().lower() not in ("x86_64", "amd64", "i686", "x86"):
        pytest.skip("the NEON cap narrows to scalar routes only on a non-Arm host")
    shots = np.repeat(SYNDROMES, 8, axis=0)
    for name, plan in BACKEND_PLANS.items():
        owner = compiled(plan, ExecutionProfile(backend="neon", num_threads=1, options={"collect_statistics": True} if name == "ensemble_bp" else {}))
        assert (owner.explain()["backend_request"], owner.explain()["backend_resolved"]) == ("neon", "neon"), name
        decoder = owner._decoder._inners[0] if name == "window" else owner._decoder
        decoder.batch_decode(shots[:, :decoder.check_count] if name == "window" else shots, num_threads=1)
        if name == "ensemble_bp":
            assert decoder.counters["selected_backend"] is ensemble_native.SerialEnsembleBackend.Scalar
        elif name == "sector":
            assert owner.diagnostics["native"]["kernel_name"] == "scalar"
        else:
            assert decoder._last_flat_batch_native_vector_bytes == 0
    read = sector_plan().validate(ExecutionProfile(backend="neon"), problem="sector_model")
    assert (read["backend_resolved"], read["owners"]) == ("neon", ("sector",))


# ---------------------------------------------------------------------------
# On a device
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("precision", ["i16", "i8"])
def test_cuda_takes_soft_integer_paths_under_the_round_minimum_history(precision) -> None:
    from ldpc.sector import SectorModel

    skip_without_cuda()
    plan = sector_plan(ROUND_MINIMUM, precision=precision, ensemble_size=2, stop_at_first_valid_path=False, proof="logical_sector",
                       iterations_per_pass=[1, 2, 4])
    owner = plan.compile(SectorModel.from_circuit(packaged_circuit("surface_uniform_d3_z_p1e-2")), execution=CUDA)
    assert (owner._decoder.explain()["options"]["llr_history"], owner._decoder.precision) == ("round_minimum", precision)


@pytest.mark.parametrize("width", [None, 1])
def test_a_float64_sector_plan_decodes_on_cuda_as_on_the_cpu(width) -> None:
    if not hasattr(ldpc._native_core, "_SectorDecoderCudaF64"):
        pytest.skip("native CUDA f64 sector decoding was not compiled")
    skip_without_cuda()
    plan = sector_plan(OSD, None if width is None else WindowOptions(width), "f64", interface_rule="minsum", ensemble_size=1, passes=3,
                       iterations_per_pass=[2, 4, 2], axes="vertical", min_sum_normalization=.7500000000001)
    cpu = compiled(plan)
    gpu = compiled(plan, ExecutionProfile(backend="cuda", options={"chunk_shots": 3, "use_cuda_graph": True, "node_lane_mode": "force"}))
    assert gpu.explain(1)["logical"] and cpu.explain(1)["logical"]
    for shots in (SYNDROMES[:7], SYNDROMES[6::-1].copy(), SYNDROMES[:0], SYNDROMES[:1]):
        expected = cpu.batch_decode(shots, details=True)
        assert expected[0].shape == (len(shots), 1)
        for _ in range(2):
            same_results(gpu.batch_decode(shots, details=True), expected)


@pytest.mark.parametrize("inner,cap,resolved", [(7, None, 7), (7, 3, 3), (7, 11, 7), (None, None, 32768)])
def test_a_cuda_window_runs_the_smaller_chunk_and_reuses_its_graphs(inner, cap, resolved) -> None:
    skip_without_cuda()
    plan = DecodingPlan("bp", options=_BP, window=WindowOptions(3, chunk_shots=cap), repair=LSD)
    options = {"use_cuda_graph": True, **({} if inner is None else {"chunk_shots": inner})}
    owner = compiled(plan, ExecutionProfile("cuda", options=options), logical_observables=OBSERVABLE)
    decoder = owner._decoder
    assert (decoder.chunk_shots, decoder.resolved_chunk_shots) == (cap, resolved)
    rows, details = owner.batch_decode_correction(SYNDROMES, details=True)
    np.testing.assert_array_equal(details.converged, (rows @ MATRIX.T % 2 == SYNDROMES).all(axis=1))
    # The window composed its chunk against free memory at its first call (here every cap fits).
    record = decoder._native.composed_chunk_record
    assert record["chunk"] == resolved and 0 < record["growth"] <= record["budget"]
    # Its two distinct inners share one region: it holds, and prices a full chunk at, less than their sum.
    inners = {id(one): one for one in decoder._inners}.values()
    apart = sum(one.device_workspace_bytes for one in inners)
    assert len(inners) == 2 and decoder.device_bytes_held < apart and (resolved > len(SYNDROMES) or record["growth"] < apart)
    same_results(owner.batch_decode(SYNDROMES, details=True), (rows @ OBSERVABLE.T % 2, details))
    retained = decoder.workspace_bytes, decoder.counters["graph_captures"]
    same_results(owner.batch_decode_correction(SYNDROMES, details=True), (rows, details))
    assert (decoder.workspace_bytes, decoder.counters["graph_captures"]) == retained


def test_a_cuda_sector_window_keeps_its_own_chunk_and_its_decoders() -> None:
    skip_without_cuda()
    plan = sector_plan(RepairOptions("none"), WindowOptions(1, chunk_shots=7), passes=3, ensemble_size=2, iterations_per_pass=[2, 4, 2],
                       interface_rule="minsum")
    owner = compiled(plan, ExecutionProfile("cuda", options={"chunk_shots": 2}))
    assert (owner._decoder.chunk_shots, owner._decoder.resolved_chunk_shots) == (7, 2)
    same_results(owner.batch_decode_correction(SYNDROMES, details=True), compiled(plan).batch_decode_correction(SYNDROMES, details=True))
