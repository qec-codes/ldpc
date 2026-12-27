"""``fractional_bits=``: the counts that each integer decoder takes, refuses and runs, and the one that ``'auto'`` chooses.

``'auto'`` reads the problem alone (``ldpc._decoders.headroom``): the finest count whose largest posterior holds
``H = max(Lmax, 0.45 X)``, X the scale that the posteriors of the route reach, or a coarser one where its codes would clip a
prior. The kernels publish the scalar rows at every count: ``test_small_batch_routes.py``,
``ensembles/test_ensemble_routes.py`` and ``sector/test_sector_quantization.py``.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import ldpc
from _circuits import format_circuit, format_model, format_parents
from _helpers import (
    EnsembleBpDecoder, ensemble_native, ExecutionProfile, int16_store_or_skip, owner_plan, quantization_outcomes,
    SectorDecoder)
from ldpc._decoders import headroom, quantization
from ldpc._decoders.construct import _quantization_case
from ldpc._decoders.keywords import with_hooks

NO_COUNT = "fractional_bits must be a whole number of at least 0, or 'auto'; got "
FORMS = (True, np.bool_(True), -1, 2.0, np.float64(2.0), "2", "Auto", [0.5, 2])
#: Each integer decoder: its class, precision, problem and options, the counts it takes and the one it runs without a name.
OWNERS = {f"{name} {precision} {problem} {' '.join(options)}".strip(): (name, precision, problem, options, band, default)
          for name, precision, problem, options, band, default in (
    ("BpDecoder", "i8", "matrix", {}, (0, 6), 1), ("BpDecoder", "i16", "matrix", {}, (0, 14), 5),
    ("BpDecoder", "i8", "matrix", {"schedule": "SerialVerticalBitwise"}, (0, 6), 2),
    ("BpDecoder", "i8", "circuit", {"window": 2}, (0, 6), 1),
    ("BpLsdDecoder", "i8", "matrix", {}, (0, 6), 2), ("BpLsdDecoder", "i16", "circuit", {"window": 2}, (0, 14), 5),
    ("BpLsdDecoder", "i8", "circuit", {"method": "sector_passing"}, (0, 3), 1),
    ("BpOsdDecoder", "i8", "matrix", {}, (0, 6), 2), ("BpOsdDecoder", "i16", "matrix", {}, (0, 14), 5),
    ("Vibe", "i8", "matrix", {}, (0, 6), 1), ("Vibe", "i16", "matrix", {}, (5, 8), 5),
    ("Vibe", "i8", "matrix", {"axes": "vertical"}, (0, 6), 2),
    ("Vibe", "i8", "circuit", {}, (0, 3), 1), ("Vibe", "i16", "circuit", {}, (5, 8), 6),
    ("Vibe", "i8", "circuit", {"window": 2}, (0, 3), 1),
    ("Vibe", "i8", "circuit", {"method": "full", "ensemble_size": 1}, (0, 6), 1),
    ("Vibe", "i8", "circuit", {"method": "full", "ensemble_size": 1, "window": 2}, (0, 6), 1))}


def _build(owner, precision=None, **count):
    name, given, problem, options, _, _ = OWNERS[owner]
    matrix, probs, _ = format_parents("surface_d3")
    where = dict(channel_probs=probs) if problem == "matrix" else {}
    return getattr(ldpc, name)(matrix if where else format_circuit("surface_d3"), precision=precision or given, **where,
                               **options, **count)


def _counts(decoder, precision):
    """The counts that the native decoders behind ``decoder`` run."""
    return quantization.readback(decoder, precision=precision)["counts"]


@pytest.mark.parametrize("owner", OWNERS)
@int16_store_or_skip()
def test_a_decoder_runs_the_counts_of_its_range_and_refuses_the_rest(owner):
    name, precision, _, _, (least, most), default = OWNERS[owner]
    assert _counts(_build(owner), precision) == (default,)
    for kind in (int, np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint64):
        assert _counts(_build(owner, fractional_bits=kind(most)), precision) == (most,)
    assert _counts(_build(owner, fractional_bits=least), precision) == (least,)
    for value in FORMS:
        with pytest.raises(ValueError) as error:
            _build(owner, fractional_bits=value)
        assert str(error.value).startswith(f"{name}: {NO_COUNT}")
    for value in (least - 1, most + 1, 10**12):
        if value >= 0:
            with pytest.raises(ValueError) as error:
                _build(owner, fractional_bits=value)
            assert str(error.value) == (f"{name}: fractional_bits must be from {least} to {most} with "
                                        f"precision={precision!r}; got {value}")
    for value in (most, "auto"):
        with pytest.raises(ValueError, match="needs an integer precision: pass precision='i16' or 'i8'"):
            _build(owner, "f32", fractional_bits=value)


@pytest.mark.parametrize("family", ("bp", "ensemble_bp"))
@pytest.mark.parametrize("precision, most", (("i8", 6), ("i16", 14)))
def test_a_cuda_decoder_takes_every_count_of_its_message_width(family, precision, most):
    """The range is checked before the device is asked for."""
    for count in (0, most, most + 1):
        plan = owner_plan(family, precision, dict(max_iterations=8, fractional_bits=count))
        if count <= most:
            plan.validate(ExecutionProfile("cuda"))
        else:
            with pytest.raises(ValueError, match=f"must be from 0 to {most} with precision='{precision}'; got {count}$"):
                plan.validate(ExecutionProfile("cuda"))


@pytest.mark.parametrize("options, inners", (
    (dict(precision="i8", fractional_bits=3), 1), (dict(precision="i16", fractional_bits=8, window=3, commit=1), 2)))
@pytest.mark.parametrize("name", ("BpDecoder", "BpLsdDecoder", "Vibe"))
def test_the_explanation_gives_the_format_of_every_decoder_inside(name, options, inners):
    composed = name == "Vibe" or "window" in options
    decoder = getattr(ldpc, name)(format_circuit("surface_d5"), **options)
    count, precision = options["fractional_bits"], options["precision"]
    record = quantization.readback(decoder, precision=precision, requested=count)
    owners = quantization._owners(decoder)
    assert (record["requested"], record["counts"]) == (count, (count,))
    assert len(owners) == len(record["owners"]) >= inners
    for owner, entry in zip(owners, record["owners"]):
        assert (entry["source"], entry["fractional_bits"], entry["token"]) == ("explicit", count, f"{precision}f{count}")
        assert entry["record"] == owner.quantization and owner.quantization["fractional_bits"] == count
    if "window" in options:
        given = decoder.explain()
        assert {key: given["quantization"][key] for key in record} == record
        assert decoder.diagnostics["quantization"] == given["quantization"]
        line = next(line for line in given["description"].splitlines() if "quantisation:" in line)
        assert f"{precision} {entry['q_format']} (fractional_bits={count}, explicit)" in line
        assert f"on {len(owners)} owners" in line and "priors clipped" in line
        given["quantization"]["owners"][0]["record"]["token"] = "edited"
        assert decoder.explain()["quantization"]["owners"][0]["record"]["token"] == f"{precision}f{count}"
    elif composed:
        assert decoder.explain()["quantization"] == decoder.quantization and len(decoder.quantization["sectors"]) == 2


def test_a_float_decoder_has_no_format():
    window = ldpc.BpDecoder(format_circuit("surface_d3"), window=2)
    assert window.explain()["quantization"] is None and window.diagnostics["quantization"] is None
    assert "quantisation" not in window.explain()["description"]
    assert ldpc.Vibe(format_circuit("surface_d3"), precision="f32").quantization is None


@pytest.mark.parametrize("cls, count, options", (
    (ldpc.BpDecoder, 3, dict(precision="i8")), (ldpc.BpLsdDecoder, 8, dict(precision="i16", window=2, detector_rounds=[0, 1, 2])),
    (ldpc.Vibe, 5, dict(precision="i16", method="full"))))
@int16_store_or_skip()
def test_a_sinter_worker_runs_the_count_and_its_parent_refuses_what_is_none(cls, count, options):
    stim, sinter_decoder = pytest.importorskip("stim"), pytest.importorskip("ldpc.sinter_decoder")
    pytest.importorskip("sinter")
    dem = stim.DetectorErrorModel("error(0.08) D0 L0\nerror(0.1) D0 D1 L1\nerror(0.15) D1 D2\nerror(0.2) D2 L0")
    parent = sinter_decoder.SinterDecoder(cls, fractional_bits=count, **options)
    worker = pickle.loads(pickle.dumps(parent)).compile_decoder_for_dem(dem=dem)
    assert _counts(worker._decoder, options["precision"]) == (count,)
    for value in FORMS:
        with pytest.raises(ValueError) as error:
            sinter_decoder.SinterDecoder(cls, fractional_bits=value, **options)
        assert str(error.value).startswith(f"SinterDecoder({cls.__name__}): {NO_COUNT}")


# ---------------------------------------------------------------------------
# 'auto'
# ---------------------------------------------------------------------------
SMALL = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], dtype=np.uint8)


@pytest.mark.parametrize("cls, precision, schedule, surface, denser", (
    (ldpc.BpDecoder, "i8", "SerialHorizontalCheckwise", 3, 2), (ldpc.BpDecoder, "i8", "SerialVerticalBitwise", 3, 2),
    (ldpc.BpDecoder, "i8", "SingleScanFlooding", 3, 2), (ldpc.BpDecoder, "i16", "SerialHorizontalCheckwise", 8, 7),
    (ldpc.BpDecoder, "i16", "SingleScanFlooding", 11, 10), (ldpc.BpLsdDecoder, "i8", "SerialHorizontalCheckwise", 3, 2),
    (EnsembleBpDecoder, "i16", "SerialHorizontalCheckwise", 8, 7), (EnsembleBpDecoder, "i8", "SerialHorizontalCheckwise", 3, 2),
    (EnsembleBpDecoder, "i8", "SerialVerticalBitwise", 3, 2)))
@int16_store_or_skip()
def test_auto_on_a_whole_circuit(cls, precision, schedule, surface, denser):
    """Eight iterations: the first round's bound S1 is 29 to 33 LLR on the surface code, 52 to 63 on the other two."""
    for name, count in dict(surface_d5=surface, superdense_d5=denser, bb72=denser).items():
        matrix, probs, _ = format_parents(name)
        decoder = cls(matrix, channel_probs=probs, precision=precision, fractional_bits="auto", max_iterations=8,
                      schedule=schedule)
        assert decoder.quantization["fractional_bits"] == count, name


@pytest.mark.parametrize("cls", (ldpc.BpDecoder, EnsembleBpDecoder))
@int16_store_or_skip()
def test_auto_reads_the_number_of_iterations(cls):
    """The posteriors of an int16 decoder grow with every round. A NumPy integer says it as well."""
    matrix, probs, _ = format_parents("bb72")
    for rounds in (20, np.int64(20)):
        decoder = cls(matrix, channel_probs=probs, precision="i16", fractional_bits="auto", max_iterations=rounds)
        assert decoder.quantization["fractional_bits"] == 5


@pytest.mark.parametrize("name, count", (("surface_d5", 2), ("superdense_d5", 1), ("bb72", 0)))
@pytest.mark.parametrize("rule", ("exact", "minsum"))
def test_auto_of_sector_passing(name, count, rule):
    """X is Lmax and 30 LLR for each check of a bit inside a sector, of which these codes have 2, 4 and 6."""
    for precision, expected in (("i8", count), ("i16", 8)):
        with quantization_outcomes() as found:
            decoder = SectorDecoder(format_model(name), precision=precision, fractional_bits="auto", interface_rule=rule)
        (report,) = found
        assert decoder.fractional_bits == decoder.quantization["fractional_bits"] == expected
        assert (report["source"], report["auto"]["reasons"], report["level"]) == ("auto", (), "info")


def test_auto_reads_each_window_by_itself():
    """The largest priors that a probability gives, in the first round, need a coarser format than those of 4 LLR after it."""
    options = dict(precision="i8", fractional_bits="auto", max_iterations=4)
    probs = [1 / (1 + np.exp(llr)) for llr in (70.0, 4.0, 4.0, 4.0)]
    decoder = ldpc.BpDecoder(np.kron(np.eye(4, dtype=np.uint8), np.ones((1, 3), np.uint8)), channel_probs=np.repeat(probs, 3),
                             detector_rounds=[0, 1, 2, 3], window=1, commit=1, **options)
    alone = [ldpc.BpDecoder(np.ones((1, 3), np.uint8), channel_probs=[p] * 3, **options).fractional_bits for p in probs]
    assert [inner.fractional_bits for inner in decoder._decoder._inners] == alone and alone[0] < alone[1]


@pytest.mark.parametrize("llrs, options, count, transform", (
    ([70.0] * 4, {}, 0, 0),  # the default, whose largest message is 63.5 LLR, would clip them
    ([4.0, 4.5, 5.0, 5.5], dict(_min_sum_offset=0.2), 4, 3)))  # an offset below half a step of the default
def test_auto_avoids_a_default_that_cannot_hold_the_problem(llrs, options, count, transform):
    decoder = with_hooks(ldpc.BpDecoder)(SMALL, channel_llrs=llrs, precision="i8", max_iterations=4,
                                         fractional_bits="auto", **options)
    assert decoder.fractional_bits == count and decoder.quantization["priors"]["clipped"] == 0
    assert decoder.quantization["transform"]["offset"] == transform


@pytest.mark.parametrize("cls, options, count", (
    (ldpc.BpDecoder, dict(schedule="SerialHorizontalCheckwise"), 4), (ldpc.BpDecoder, dict(schedule="Flooding"), 4),
    (ldpc.BpDecoder, dict(schedule="SingleScanFlooding"), 4), (EnsembleBpDecoder, dict(_sticky_posterior=False), None)))
def test_auto_says_that_an_offset_reaches_the_smallest_prior(cls, options, count):
    """S1 is 9 LLR, which four fractional bits hold. A route without a measured scale (``None``) keeps its default."""
    options = dict(channel_llrs=[2.0, 2.5, 3.0, 3.5], precision="i8", max_iterations=4, min_sum_offset=2.0, **options)
    with quantization_outcomes() as found:
        decoder, default = with_hooks(cls)(SMALL, fractional_bits="auto", **options), with_hooks(cls)(SMALL, **options)
    assert decoder.fractional_bits == (default.fractional_bits if count is None else count)
    assert "resolution_unreachable" in found[0]["auto"]["reasons"] and "resolution_unreachable" in found[0]["reasons"]
    assert found[0]["level"] in ("elevated", "high")


def _priors(clipped=0):
    return {"priors": {"clipped": clipped, "sign_flipped": 0, "zeroed": 0, "zeroed_max_steps": 0.0}}


def _resolve(cell, report_at=lambda count: _priors(), **options):
    settings = dict(band=(0, 6), default=1, lmin=4.4, posterior_codes=127, offset=0.0, normalization=1.0)
    return headroom.resolve_auto(cell=cell, report_at=report_at, **{**settings, **options})


def _refuse(count):
    raise ValueError("more distinct priors in a group of identical columns than codes")


def test_the_rule_of_auto_in_a_measured_cell():
    lane = headroom.cell(headroom.BP_FROZEN, precision="i8", degree=4, lmax=9.6, iterations=8, first_iteration_bound=29.0)
    assert _resolve(lane).count == 3  # H = 13.1 LLR, and 127 codes of 1/8 LLR reach 15.9
    assert _resolve(lane, lambda count: _priors(count >= 3)).count == 2
    refused = _resolve(lane, _refuse)
    assert (refused.count, refused.reasons, refused.any_feasible) == (1, ("no_feasible_count",), False)
    sector = headroom.cell(headroom.SECTOR_LOCAL, precision="i8", degree=6, lmax=8.0, iterations=None, cap=30.0)
    coarse = _resolve(sector, default=2, lmin=3.0)  # H = 84.6 LLR, and a prior of 3 LLR would take one fractional bit
    assert (coarse.count, coarse.interval, coarse.reasons) == (0, None, ("resolution_sacrificed",))
    unheld = _resolve(sector, default=2, lmin=3.0, posterior_codes=63)
    assert (unheld.count, unheld.reasons) == (0, ("headroom", "resolution_sacrificed"))
    record = headroom.LaneProblem(np.ones((4, 5), np.uint8), ("channel_llrs", [0.0] * 5), precision="i16",
                                  kind=headroom.BP_IN_PLACE).report_at(6)
    levels = [headroom.classify(record, precision="i16", group="lane", iterations=8, auto=auto).level
              for auto in (None, unheld)]
    assert levels == ["info", "high"]


def test_the_rule_of_auto_in_a_cell_without_a_scale():
    """The default, or the nearest count that keeps the priors, the coarser of two."""
    cell = headroom.cell(headroom.BP_IN_PLACE, precision="i8", degree=6, lmax=8.0, iterations=8)
    kept = _resolve(cell, lmin=2.0, offset=2.0)
    assert cell.headroom is None and (kept.count, kept.interval) == (1, None)
    assert kept.reasons == ("resolution_unreachable", "unmodelled_kind", "resolution_sacrificed")
    for feasible, count in (((0, 2, 5), 0), ((3, 4, 5, 6), 3)):
        assert _resolve(cell, lambda f: _priors(f not in feasible), lmin=2.0, offset=2.0).count == count


def test_a_problem_whose_priors_are_all_zero_takes_the_finest_count():
    with quantization_outcomes() as found:
        decoder = ldpc.BpDecoder(SMALL, channel_llrs=[0.0] * 4, precision="i16", max_iterations=8, fractional_bits="auto")
    assert decoder.fractional_bits == 14 and found[0]["level"] == "info"


@pytest.mark.parametrize("clamp, count", ((0.0, 4), (1.0, 5)))
def test_auto_on_cuda_is_that_of_the_cpu(clamp, count):
    """A clamp caps the scale: H is 0.45 times 10 LLR without one, and 0.45 times 6 LLR with one of 1 LLR. A cohort of both
    axes has no decoder on the CPU, and keeps its default."""
    matrix, common = np.hstack([np.ones((4, 1), np.uint8), np.eye(4, dtype=np.uint8)]), dict(max_iterations=4, members=None)
    options = {"channel_llrs": [2.0] * 5, "min_sum_clamp": clamp}
    case, problem = _quantization_case(ldpc.BpDecoder._ldpc_spec, "i8", matrix, cuda=True, options=options,
                                       schedule=ldpc.BpSchedule.SerialHorizontalCheckwise, **common)
    assert headroom.resolve_count("auto", case, problem)[0] == count
    if not clamp:
        assert case == _quantization_case(ldpc.BpDecoder._ldpc_spec, "i8", matrix, options=options,
                                          schedule=ldpc.BpSchedule.SerialHorizontalCheckwise, **common)[0]
    both = [ensemble_native.SerialEnsembleAxis.HorizontalChecks, ensemble_native.SerialEnsembleAxis.VerticalBits]
    case, problem = _quantization_case(EnsembleBpDecoder._ldpc_spec, "i8", matrix, cuda=True, schedule=None,
                                       options={**options, "axes": both}, **common)
    assert case.forced == "cuda_mixed_axes" and headroom.auto_resolution(case, problem).count == case.default
    if "cuda" in ldpc._decoder_support_matrix()["BpDecoder"]:
        decoder = with_hooks(ldpc.BpDecoder)(matrix, channel_llrs=[2.0] * 5, precision="i8", backend="cuda", layered=False,
                                             max_iterations=4, _min_sum_clamp=clamp, fractional_bits="auto")
        assert decoder.fractional_bits == count
