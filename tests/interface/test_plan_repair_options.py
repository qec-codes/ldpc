"""The repair of a plan: ``RepairOptions`` is its one spelling, the table ``ldpc._decoders.repair.ADMISSION`` says which first
stage takes which repair on which problem, and every admitted cell decodes as the class it names, on any backend, thread count
and size of a call. A cell without an owner is refused in ``compile()``, before anything is built."""

from __future__ import annotations

from dataclasses import asdict, FrozenInstanceError, replace
from functools import lru_cache
import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import ldpc
import ldpc._decoders.plan_options
from _circuits import parent_matrices, surface_circuit
from _helpers import (chain_problem, COMPOSED_FAMILIES, decoder_named, DecodingPlan, ExecutionProfile, is_unavailable_isa_refusal,
                      owner_plan, RepairOptions, WindowOptions)
from ldpc._decoders import repair as _repair

stim = pytest.importorskip("stim")

from ldpc._sector.model import original_parent_matrices
from ldpc.sector import SectorModel

SPELL = r"spell repair; use DecodingPlan\(repair="
#: The class that runs each first stage with each repair on a whole matrix.
PIPELINES = {("bp", "lsd"): "BpLsdDecoder", ("bp", "osd"): "BpOsdDecoder", ("ensemble_bp", "lsd"): "EnsembleBpLsdDecoder",
             ("ensemble_bp", "osd"): "EnsembleBpOsdDecoder"}


def sector_plan(repair=None, **options) -> DecodingPlan:
    return DecodingPlan("vibe", options={"method": "sector_passing", **options}, repair=repair)


# The options and their one spelling ----------------------------------------------------------------------------------


def test_the_options_of_a_repair_are_checked_and_cannot_be_changed() -> None:
    options = RepairOptions()
    assert asdict(options) == dict(method="lsd", _fallback="none", bits_per_step=1, _candidate_tie_shift=0, llr_history=None, refinement=0)
    with pytest.raises(FrozenInstanceError):
        options.method = "osd"
    for wrong in (dict(method="bposd"), dict(_fallback="full_lsd"), dict(bits_per_step=0), dict(_candidate_tie_shift=-1),
                  dict(method="none", bits_per_step=2)):
        with pytest.raises(ValueError):
            RepairOptions(**wrong)
    for call, words in ((lambda: RepairOptions("lsd", order=1), "order"), (lambda: RepairOptions("lsd", 2), "positional"),
                        (lambda: DecodingPlan("bp", repair="lsd"), "RepairOptions")):
        with pytest.raises(TypeError, match=words):
            call()
    assert not hasattr(ldpc, "RepairOptions")


def test_a_plan_keeps_its_repair_and_none_is_the_plan_without_one() -> None:
    for family in ("bp", "ensemble_bp", "lsd", "osd"):
        assert owner_plan(family, repair=RepairOptions("none")) == owner_plan(family) and owner_plan(family).repair is None
    named = DecodingPlan("bp", options={"max_iterations": 3}, repair=RepairOptions("lsd"))
    assert (named.family, named.repair) == ("bp", RepairOptions("lsd"))
    assert replace(named) == named and replace(named, precision="f64").repair == named.repair
    assert replace(named, window=WindowOptions(2)) == DecodingPlan("bp", options={"max_iterations": 3}, repair=RepairOptions("lsd"),
                                                                   window=WindowOptions(2))
    assert sector_plan().repair == RepairOptions("lsd")
    assert sector_plan(RepairOptions("none")).repair == RepairOptions("none")
    # 'vibe' stands for its two routes; every composed name is an owner's
    options = ldpc._decoders.plan_options
    assert (set(options._PLAN_FAMILIES) - {"vibe"}) | {"ensemble_bp", "sector", *COMPOSED_FAMILIES} == set(options._FAMILIES)


SPELLED = [
    *((family, {key: value}, None, SPELL) for family in ("bp", "ensemble_bp", "sector")
      for key, value in (("repair", "lsd"), ("fallback", "full_lsd"), ("osd_order", 0), ("bits_per_step", 2))),
    ("ensemble_bp", {"refinement": 8}, RepairOptions("lsd"), r"^options \['refinement'\] " + SPELL),
    ("sector", {"refinement": 4}, RepairOptions("lsd", refinement=8),
     r"^options\['refinement'\] = 4 conflicts with RepairOptions\(refinement=8\)"),
    ("bp + RepairOptions('lsd')", {}, None, "^family must be one of ")]


@pytest.mark.parametrize("family, options, repair, words", SPELLED)
def test_an_option_that_spells_the_repair_is_refused(family, options, repair, words) -> None:
    with pytest.raises(ValueError, match=words):
        owner_plan(family, options=options, repair=repair)


def test_the_refinement_of_a_plan_reaches_its_decoder() -> None:
    matrix, probabilities, _ = chain_problem()
    plan = DecodingPlan("vibe", options={"max_iterations": 2}, repair=RepairOptions("lsd", refinement=8, bits_per_step=2))
    decoder = plan.compile(matrix, channel_probs=probabilities)._decoder
    assert (decoder.refinement, decoder.bits_per_step) == (8, 2)
    moved = sector_plan(refinement=4)  # a sector recipe names it among its options
    assert moved.repair.refinement == 4 and "refinement" not in moved.options


@pytest.mark.parametrize("repair, keywords", [
    (RepairOptions("lsd"), dict(repair="lsd", _fallback="none")), (RepairOptions("none"), dict(repair=None, _fallback="none")),
    (RepairOptions("osd", _fallback="full"), dict(repair="osd", _fallback="full_osd")),
    (RepairOptions("lsd", bits_per_step=2), dict(repair="lsd", _fallback="none", bits_per_step=2)),
    (RepairOptions("lsd", refinement=8), dict(repair="lsd", _fallback="none", refinement=8))])
def test_a_repair_and_the_keywords_of_the_sector_decoder_stand_for_each_other(repair, keywords) -> None:
    assert _repair.sector_keywords(repair) == keywords and _repair.from_sector_keywords(**keywords) == repair


# Refusals before anything is built -----------------------------------------------------------------------------------

REFUSED = [
    ("bp", RepairOptions("lsd", _fallback="full"), "f32", "explicit full-matrix fallback"),
    ("bp", RepairOptions("osd", bits_per_step=2), "f32", "LSD-0 solver"),
    ("bp", RepairOptions("lsd", _candidate_tie_shift=1), "i8", "integer messages in BP+LSD")]


@pytest.mark.parametrize("family, repair, precision, missing", REFUSED)
def test_a_cell_without_an_owner_is_refused_before_anything_is_built(family, repair, precision, missing, monkeypatch) -> None:
    for name in ("BpLsdDecoder", "BpOsdDecoder", "_EnsembleBpLsdDecoder", "_EnsembleBpOsdDecoder"):
        monkeypatch.setattr(ldpc, name, lambda *args, **kwargs: pytest.fail("allocated"))
    plan = owner_plan(family, precision=precision, options={"max_iterations": 2}, repair=repair)
    matrix, probabilities, _ = chain_problem()
    with pytest.raises(ValueError, match="^repair is not admitted: stage one ") as refused:
        plan.compile(matrix, channel_probs=probabilities)
    for words in (f"stage one {_repair.stage_word(family)}", f"method '{repair.method}'", missing):
        assert words in str(refused.value)
    if repair._fallback == "full":
        for problem in (None, "pcm", "sector_model"):
            with pytest.raises(ValueError, match=missing):
                plan.validate(problem=problem)


def test_validate_answers_for_a_backend_without_a_problem() -> None:
    cuda = ExecutionProfile(backend="cuda")
    DecodingPlan("vibe", repair=RepairOptions("osd")).validate(cuda)
    fallback = sector_plan(RepairOptions("osd", _fallback="full"))
    fallback.validate()
    with pytest.raises(ValueError, match="CUDA full-matrix fallback"):
        fallback.validate(cuda)
    with pytest.raises(ValueError, match="kind must be one of"):
        DecodingPlan("bp").validate(problem="dem")
    with pytest.raises(TypeError, match="ExecutionProfile"):
        DecodingPlan("bp").validate("scalar")


def test_the_budget_of_the_repair_pool_belongs_to_a_plan_with_a_pool() -> None:
    matrix, probabilities, _ = chain_problem()
    budget = ExecutionProfile(options={"repair_pool_budget_bytes": 64})
    decoder = DecodingPlan("bp", options={"max_iterations": 2}, repair=RepairOptions("lsd")).compile(
        matrix, channel_probs=probabilities, execution=budget)
    assert decoder._decoder.repair_pool_budget_bytes == 64
    for plan in (DecodingPlan("bp", options={"max_iterations": 2}), sector_plan()):
        with pytest.raises(ValueError, match="repair_pool_budget_bytes"):
            plan.validate(budget)


# Every admitted cell --------------------------------------------------------------------------------------------------

#: The first is graphlike; the second has six detectors and mechanisms above one half, doubled, without a detector and of weight three.
MODELS = {
    "small": ("""error(0.1) D0 L0\nerror(0.08) D1\nerror(0.02) D0 D1 L0\nerror(0.04) D2 L0\nerror(0.06) D3
                 error(0.03) D2 D3 L0""", [0, 1, 0, 1]),
    "mixed": ("""error(0.62) D0 D1 L0\nerror(0.11) D0 D1\nerror(0.07) D1 D2\nerror(0.05) D2 D3 L1\nerror(0.09) D3 D4
                 error(0.13) D4 D5 L0\nerror(0.04) D5\nerror(0.03) D0\nerror(0.02) L1\nerror(0.06) D0 D2 D4""", [0, 1, 0, 1, 0, 1])}
CELLS = [(row, method, precision, schedule) for row in _repair.ADMISSION for method in row.methods
         for precision in ("f32", "f64", "i16", "i8") for schedule in ("horizontal", "vertical", "flooding")
         if schedule != "flooding" or row.stage_one == "bp"]
RUNS = [("scalar", 1, 4096), ("scalar", 4, 3), ("avx2", 2, 1), ("avx2", 1, 256), ("auto", 1, 3), ("auto", 4, 256), ("auto", 2, 4096)]


@lru_cache
def problem(name: str) -> SimpleNamespace:
    """The model, its matrix over the parents and every syndrome."""
    text, partition = MODELS[name]
    model = SectorModel.from_dem(stim.DetectorErrorModel(text), partition=partition)
    checks, observables = parent_matrices(model)
    syndromes = np.array(list(itertools.product((0, 1), repeat=len(checks))), np.uint8)
    return SimpleNamespace(model=model, checks=checks, observables=observables, syndromes=syndromes)


def compile_cell(name: str, row, method: str, precision: str = "f32", schedule: str = "horizontal", execution=ExecutionProfile()):
    if row.stage_one == "sector":
        options = dict(passes=3, iterations_per_pass=[1, 2, 1], ensemble_size=2, axes=schedule)
    else:
        options = dict(max_iterations=2, schedule={"horizontal": "SerialHorizontalCheckwise", "vertical": "SerialVerticalBitwise",
                                                   "flooding": "Flooding"}[schedule])
        options.update(dict(ensemble_size=2, correction_limit=1) if row.stage_one == "ensemble_bp" else {})
        options.update({"i8": dict(fractional_bits=2), "i16": dict(fractional_bits=6)}.get(precision, {}))
    plan = owner_plan(row.stage_one, precision=precision, options=options, repair=RepairOptions(method))
    if row.problem == "sector_model":
        return plan.compile(problem(name).model, execution=execution)
    matrix, probabilities, observables = original_parent_matrices(problem(name).model)
    return plan.compile(matrix, channel_probs=probabilities, logical_observables=observables, execution=execution)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("row, method, precision, schedule", CELLS, ids=lambda value: getattr(value, "stage_one", value))
def test_an_admitted_cell_proves_its_rows_and_no_way_to_run_it_changes_one(name, row, method, precision, schedule) -> None:
    given, want = problem(name), None
    for backend, threads, size in RUNS:
        try:
            decoder = compile_cell(name, row, method, precision, schedule, ExecutionProfile(backend, threads))
        except (RuntimeError, ValueError) as error:
            if not is_unavailable_isa_refusal(str(error)):
                raise
            continue  # the host has no such instructions
        rows = []
        for entry in (decoder.batch_decode_correction, decoder.batch_decode):
            parts = [entry(given.syndromes[begin:begin + size], details=True) for begin in range(0, len(given.syndromes), size)]
            rows += [np.concatenate([part for part, _ in parts]), np.concatenate([details.converged for _, details in parts])]
        corrections, proved, predictions, again = rows
        if want is None:
            np.testing.assert_array_equal(proved, (corrections @ given.checks.T % 2 == given.syndromes).all(axis=1))
            np.testing.assert_array_equal(predictions, corrections @ given.observables.T % 2)
            assert proved.any() and decoder.explain()["repair"]["resolved"]["method"] == method
            want = corrections, proved, predictions, proved
        for got, expected in zip(rows, want):
            np.testing.assert_array_equal(got, expected, err_msg=f"{backend}, {threads} threads, calls of {size}")


@pytest.mark.parametrize("stage, method", PIPELINES)
@pytest.mark.parametrize("precision", ["f32", "f64", "i8"])
def test_a_first_stage_with_a_repair_is_the_class_of_that_name(stage, method, precision) -> None:
    matrix, probabilities, syndromes = chain_problem()
    options = {"max_iterations": 1, "schedule": "SerialHorizontalCheckwise"}
    options.update(dict(ensemble_size=2, correction_limit=1) if stage == "ensemble_bp" else {})
    given = dict(channel_probs=probabilities, logical_observables=np.array([[1, 0, 1, 0, 1]], np.uint8))
    plan = owner_plan(stage, precision=precision, options=options, repair=RepairOptions(method)).compile(
        matrix, execution=ExecutionProfile("auto", 2), **given)
    native = decoder_named(PIPELINES[stage, method])(matrix, precision=precision, backend="auto", layered=False, **given, **options)
    for entry in ("batch_decode_correction", "batch_decode"):
        np.testing.assert_array_equal(getattr(plan, entry)(syndromes), getattr(native, entry)(syndromes, num_threads=2))
    assert plan.explain(correction=True)["repair"]["resolved"]["owner"] == PIPELINES[stage, method]


# What a plan reads back -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("row", _repair.ADMISSION, ids=lambda row: f"{row.stage_one}-{row.problem}")
@pytest.mark.parametrize("method", ["lsd", "osd"])
def test_explain_names_the_repair_that_runs(row, method) -> None:
    decoder = compile_cell("mixed", row, method)
    record, words = decoder.explain()["repair"], decoder.explain()["description"]
    assert record["requested"] == asdict(RepairOptions(method))
    resolved = {key: record["resolved"][key] for key in ("owner", "method", "variable_domain", "posterior")}
    assert resolved == {"owner": PIPELINES.get((row.stage_one, method), "SectorDecoder"), "method": method,
                        "variable_domain": row.variable_domain,
                        "posterior": {"bp": "bp_posterior", "ensemble_bp": "aggregate:first_two_normalised:l2",
                                      "sector": "sector_local_posterior"}[row.stage_one]}
    assert f"terminal repair: method={method}" in words
    decoder.batch_decode(problem("mixed").syndromes)
    assert isinstance(decoder.diagnostics["repair"], dict) and decoder.diagnostics["repair"]


def test_explain_of_a_plan_without_a_repair_names_none() -> None:
    matrix, probabilities, _ = chain_problem()
    plain = DecodingPlan("bp", options={"max_iterations": 2}).compile(matrix, channel_probs=probabilities)
    assert plain.explain()["repair"] == {"requested": None, "resolved": None} and plain.diagnostics["repair"] is None


@pytest.mark.parametrize("named, policy", [(None, "best_of_four"), ("combined", "combined_secs"), ("first_two", "first_two_normalised")])
def test_the_posterior_of_an_ensemble_is_named_by_the_rule_that_joins_it(named, policy) -> None:
    matrix = np.eye(8, 9, dtype=np.uint8) + np.eye(8, 9, 1, dtype=np.uint8)  # four distinct members
    options = {"max_iterations": 2, "ensemble_size": 4, **({} if named is None else {"failure_aggregate": named})}
    decoder = DecodingPlan("vibe", options=options, repair=RepairOptions("lsd")).compile(
        matrix, channel_probs=np.linspace(.03, .19, 9), execution=ExecutionProfile(backend="scalar", num_threads=1))
    assert decoder._decoder.explain()["failure_aggregation_policy"] == policy
    assert decoder.explain()["repair"]["resolved"]["posterior"] == f"aggregate:{policy}:l2"
    assert f"posterior=aggregate:{policy}:l2" in decoder.explain()["description"]


@pytest.mark.parametrize("stage, method", PIPELINES)
@pytest.mark.parametrize("kind", ["pcm", "sector_model"])
def test_the_repair_counters_are_those_of_the_last_call(stage, method, kind) -> None:
    circuit = surface_circuit(rounds=4, p=0.02)
    model = SectorModel.from_circuit(circuit)
    shots = circuit.compile_detector_sampler(seed=5).sample(200).astype(np.uint8)
    plan = owner_plan(stage, options={"max_iterations": 2}, repair=RepairOptions(method))
    execution = ExecutionProfile("auto", 1, options={"collect_statistics": True} if stage == "ensemble_bp" else {})
    if kind == "pcm":
        matrix, probabilities, observables = original_parent_matrices(model)
        decoder = plan.compile(matrix, channel_probs=probabilities, logical_observables=observables, execution=execution)
    else:
        decoder = plan.compile(model, execution=execution)

    def repairs() -> int:
        counters = decoder.diagnostics["repair"]
        assert counters[f"{'osd' if method == 'lsd' else 'lsd'}_invocations"] == 0
        if stage == "ensemble_bp":
            assert counters["all_members_failed_shots"] == counters[f"{method}_invocations"]
        return counters[f"{method}_invocations"]

    seen = []
    for rows, entry in ((shots, decoder.batch_decode_correction), (shots[:17], decoder.batch_decode_correction),
                        (shots[:50], decoder.batch_decode)):
        entry(rows)
        seen.append(repairs())
        owner = decoder._decoder  # the class itself, which counts its own failures of the first stage
        owner.batch_decode(rows, num_threads=1)
        assert seen[-1] == (owner.last_batch_bp_failed_shots if stage == "bp" else getattr(owner, f"{method}_invocations"))
    assert seen[0] > seen[1] > 0 and seen[2] > 0
    alone = 0
    for row in shots[:17]:
        decoder.decode(row)
        alone += repairs()
    assert alone == seen[1]
    if stage == "ensemble_bp":
        silent = plan.compile(model, execution=ExecutionProfile(options={"collect_statistics": False}))
        silent.batch_decode(shots)
        counters = silent.diagnostics["repair"]
        assert "all_members_failed_shots" not in counters and counters[f"{method}_invocations"] > 0
