"""What a decoder with integer messages says of its format: its record, and the one warning for each kind of risk.

The record (``quantization``) is held to a NumPy reference that reads the stored codes, and to the native functions that
give it without a decoder, by which ``'auto'`` compares counts. A float decoder has none and never warns.
"""

from __future__ import annotations

import contextlib
import gc
import multiprocessing
import pickle
import re
import warnings
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

import ldpc
from _circuits import coordinate_window_problem, format_circuit, format_model, format_parents, surface_circuit
from _helpers import (
    dense_pcm, EnsembleBpDecoder, EnsembleBpLsdDecoder, ensemble_native, int16_store_or_skip, quantization_outcomes,
    sector_cuda_owner, SectorDecoder)
from ldpc import _core
from ldpc._decoders import headroom, quantization
from ldpc._decoders.keywords import with_hooks
from ldpc._sector.model import original_parent_matrices
from ldpc.sector import SectorModel

pytestmark = pytest.mark.usefixtures("fresh_quantization_registry")

# ---------------------------------------------------------------------------
# the record
# ---------------------------------------------------------------------------
#: The checks of each bit: groups of equal columns (0 to 2, 3 and 4, 5 and 6) and columns of one to three checks.
COLUMNS = ((0, 1), (0, 1), (0, 1), (2, 3), (2, 3), (1, 4), (1, 4), (0,), (2,), (3, 5), (4, 5), (0, 3, 5), (1, 2), (5,), (2, 4),
           (0, 2, 4), (1, 3), (3, 4, 5))
#: Zeros inside and outside a group, priors below half a step and beyond the largest message, a tie of two codes and both
#: signs. Each is a float32 number, so that a float32 store reads the same.
LLRS = np.float32([0.3, 0.35, 0.4, 0.0, 0.2, 0.1, 0.1, 0.0, 0.05, 40.0, -50.0, 0.75, 0.25, -2.3, 1.7, 9.0, 3.0, 12.5]).astype(float)
MATRIX = np.array([[row in rows for rows in COLUMNS] for row in range(6)], dtype=np.uint8)
KINDS = {("i8", "SerialHorizontalCheckwise"): "BpFrozen", ("i8", "SerialVerticalBitwise"): "BpFrozen",
         ("i16", "SerialHorizontalCheckwise"): "BpInPlace", ("i16", "SerialVerticalBitwise"): "BpInPlace"}


def _prior_facts(llrs, codes, count, largest):
    llrs, codes = np.asarray(llrs, float), np.asarray(codes, np.int64)
    scaled, nonzero = np.ldexp(llrs, count), llrs != 0.0
    clipped = (np.abs(codes) == largest) & (np.abs(scaled) > largest)
    zeroed = nonzero & (codes == 0)
    shared = [values for code in np.unique(codes) if len(values := set(llrs[codes == code].tolist())) > 1]
    return {
        "count": llrs.size, "exact_zero": (~nonzero).sum(), "zeroed": zeroed.sum(),
        "zeroed_max_steps": np.abs(scaled[zeroed]).max(initial=0.0), "clipped": clipped.sum(),
        "sign_flipped": (nonzero & (codes != 0) & ((codes > 0) != (llrs > 0))).sum(),
        "distinct": np.unique(llrs).size, "distinct_codes": np.unique(codes).size, "merged": sum(map(len, shared)),
        "max_abs": np.abs(llrs).max(), "min_abs_nonzero": np.abs(llrs[nonzero]).min(),
        "max_abs_error": np.abs(np.ldexp(codes.astype(float), -count) - llrs)[~clipped].max()}


def _structure(matrix, llrs):
    magnitudes, degrees, groups = np.abs(np.asarray(llrs, float)), matrix.sum(axis=0), {}
    for bit, column in enumerate(matrix.T):
        groups.setdefault(column.tobytes(), []).append(bit)
    bound = magnitudes.copy()  # the largest posterior after one round: a prior and the least other prior of each check
    for row in matrix:
        for bit in np.flatnonzero(row):
            bound[bit] += min((magnitudes[other] for other in np.flatnonzero(row) if other != bit), default=0.0)
    return {
        "max_col_degree": degrees.max(), "max_row_degree": matrix.sum(axis=1).max(),
        "col_degree_histogram": np.bincount(degrees).tolist(), "first_iteration_bound": bound.max(),
        "max_group_distinct": max((len({float(llrs[bit]) for bit in bits}) for bits in groups.values()
                                   if len(bits) > 1 and degrees[bits[0]]), default=0)}


def _hold(record, matrix, llrs, codes):
    count, total = record["fractional_bits"], record["total_bits"]
    for key, value in _prior_facts(llrs, codes, count, record["magnitude_codes"]).items():
        assert record["priors"][key] == pytest.approx(value, abs=1e-12), key
    for key, value in _structure(matrix, llrs).items():
        assert record["structure"][key] == pytest.approx(value, abs=1e-12), key
    assert (record["step"], record["ceiling"]) == (2.0 ** -count, record["magnitude_codes"] * 2.0 ** -count)
    assert (record["q_format"], record["token"]) == (f"Q{total - 1 - count}.{count}", f"i{total}f{count}")


def _free(record, **options):
    return _core._quantization_report(MATRIX, channel_llrs=list(LLRS), precision=record["precision"],
                                      fractional_bits=record["fractional_bits"], route_kind=record["route_kind"], **options)


@pytest.mark.parametrize("precision", ("i8", "i16"))
@pytest.mark.parametrize("schedule", ("SerialHorizontalCheckwise", "SerialVerticalBitwise", "Flooding", "SingleScanFlooding"))
@int16_store_or_skip()
def test_the_record_states_the_codes_that_a_decoder_holds(precision, schedule):
    common = dict(channel_llrs=list(LLRS), max_iterations=3, precision=precision, schedule=schedule)
    classes = [ldpc.BpDecoder, ldpc.BpLsdDecoder, ldpc.BpOsdDecoder]
    if schedule.startswith("Serial"):
        classes.append(EnsembleBpDecoder)
    for cls in classes:
        for count in ({}, *(dict(fractional_bits=f) for f in ((0, 3, 6) if precision == "i8" else (5, 8)))):
            decoder = cls(MATRIX, **common, **count)
            record = decoder.quantization
            assert (record["precision"], record["fractional_bits"]) == (precision, decoder.fractional_bits)
            assert record["route_kind"] == KINDS.get((precision, schedule), "BpRecomputed")
            assert record == _free(record)
            codes = ldpc.BpDecoder(MATRIX, **common, fractional_bits=decoder.fractional_bits)._quantised_priors
            _hold(record, MATRIX, LLRS, codes)


def test_equal_columns_with_different_priors_keep_different_codes():
    """In a group, priors below half a step take the codes 1, 2 and 3 in their order, and only a zero is stored as zero. A
    group with more priors than there are codes is refused, by the record too."""
    decoder = ldpc.BpDecoder(MATRIX, channel_llrs=list(LLRS), max_iterations=3, precision="i8", fractional_bits=0)
    priors, rank = decoder.quantization["priors"], decoder.quantization["rank"]
    assert decoder._quantised_priors[:3] == [1, 2, 3] and rank["rank_preserving"]
    assert [priors[key] for key in ("zeroed", "exact_zero", "sign_flipped", "clipped")] == [0, 2, 0, 0]
    matrix, llrs = np.ones((2, 300), np.uint8), [0.001 * (bit + 1) for bit in range(300)]
    with pytest.raises((RuntimeError, ValueError)) as refused:
        ldpc.BpDecoder(matrix, channel_llrs=llrs, max_iterations=2, precision="i8", fractional_bits=2)
    with pytest.raises(ValueError) as unrecorded:
        _core._quantization_report(matrix, channel_llrs=llrs, precision="i8", fractional_bits=2, route_kind="BpFrozen")
    assert str(unrecorded.value) == str(refused.value)


@int16_store_or_skip()
def test_the_record_states_the_transform_of_the_messages():
    common = dict(channel_llrs=list(LLRS), max_iterations=3)
    record = EnsembleBpDecoder(MATRIX, precision="i16", min_sum_clamp=5.0, min_sum_offset=0.5, **common).quantization
    assert (record["transform"]["clamp"], record["transform"]["offset"]) == (160, 16)
    assert record == _free(record, min_sum_clamp=5.0, min_sum_offset=0.5)
    unfrozen = with_hooks(EnsembleBpDecoder)(MATRIX, precision="i8", _sticky_posterior=False, **common)
    assert unfrozen.quantization["route_kind"] == "BpInPlace"


@pytest.mark.parametrize("family", ("BpDecoder", "BpLsdDecoder", "EnsembleBpDecoder", "EnsembleBpLsdDecoder"))
@pytest.mark.parametrize("precision", ("i8", "i16"))
@int16_store_or_skip()
def test_auto_reads_the_record_of_the_decoder_it_builds(family, precision):
    """On a circuit's probabilities; an ensemble holds them as float32 numbers."""
    matrix, probs, _ = format_parents("bb72")
    with quantization.suppressed(), quantization.collecting() as items:
        cls = {**vars(ldpc), "EnsembleBpDecoder": EnsembleBpDecoder, "EnsembleBpLsdDecoder": EnsembleBpLsdDecoder}[family]
        record = cls(matrix, channel_probs=probs, max_iterations=8, precision=precision).quantization
    (item,) = items
    assert item._problem._report(record["fractional_bits"])["priors"] == record["priors"]


def test_a_float32_store_holds_probabilities_near_one_half_at_the_smallest_prior():
    """Those within 17 float32 steps of it. The logarithm of a platform can differ in its last place."""
    steps = [np.float32(0.5)]
    for _ in range(19):
        steps.append(np.nextafter(steps[-1], np.float32(0.0)))
    probs = np.asarray(steps, np.float64)
    read = headroom.float32_llrs("channel_probs", probs).astype(np.float32)
    held = np.asarray(ldpc.BpDecoder(np.ones((1, 20), np.uint8), channel_probs=probs, max_iterations=1).channel_llrs, np.float32)
    np.testing.assert_array_max_ulp(held, read, maxulp=1)
    for llrs in (read, held):
        assert len(set(llrs[:18].tolist())) == 1 and llrs[18] > llrs[17] > 16 * np.finfo(np.float32).eps


SECTORS = """
    error(1e-9) D0 D1 D3 L0
    error(.08) D1 D2 D4
    error(1e-12) D0 D3 D4 L0
    error(.05) D2 D4
    error(.23) D0 D2
    error(1e-7) D1 D3
    error(.19) D2 D3
    error(.3) D0
    error(1e-10) D4
"""


def _sector_model(text=SECTORS, partition=(0, 0, 0, 1, 1)):
    stim = pytest.importorskip("stim")
    return SectorModel._from_dem(stim.DetectorErrorModel(text), partition=list(partition), max_bicliques=4, max_row_xors=4)


@pytest.mark.parametrize("dtype", ("float32", "float64"))
@pytest.mark.parametrize("precision, count", (("i16", 6), ("i8", 1), ("i8", 3)))
def test_the_record_of_sector_passing(dtype, precision, count):
    """Each sector's columns are groups of errors: a group starts at the product rule's min-sum of its errors, cut at the cap."""
    native = _sector_model().native
    for rule in ("minsum", "exact"):
        for cap in (30.0, 80.0):
            options = dict(message_precision=precision, message_frac_bits=count, interface_rule=rule, llr_cap=cap)
            record = getattr(_core, f"_SectorDecoderF{dtype[-2:]}")(native, **options).quantization
            assert record == _core._sector_quantization_report(native, dtype=dtype, **options)
            assert (record["route_kind"], record["interface"]) == ("SectorLocal", rule)
            assert record["wide_route"] is (rule == "exact" and cap > 60)
            assert sum(sector["priors"]["count"] for sector in record["sectors"]) == record["priors"]["count"]
            for sector, part in enumerate(record["sectors"] if rule == "minsum" else ()):
                llr, (ptr, ind) = np.asarray(native.llr, dtype), native.group_parents(sector)
                values = [llr[ind[start:stop]] for start, stop in zip(ptr, ptr[1:])]
                starts = np.array([min(float(np.abs(v).min()), float(np.dtype(dtype).type(cap))) * (-1.0) ** np.sum(v <= 0)
                                   for v in values])
                rows, columns, ptr, ind = native.local_csr(sector)
                local = np.zeros((rows, columns), np.uint8)
                local[np.repeat(np.arange(rows), np.diff(ptr)), ind] = 1
                codes = np.clip(np.rint(np.ldexp(starts, count)), -part["magnitude_codes"], part["magnitude_codes"])
                _hold(part, local, starts, codes)


@pytest.mark.parametrize("precision, count", (("i8", 0), ("i8", 1), ("i16", 5)))
def test_a_sector_prior_below_half_a_step_keeps_its_sign(precision, count):
    model = _sector_model("error(.4999) D0 D1\nerror(.45) D1 D2\nerror(.4999) D2 L0\nerror(.45) D0", (0, 0, 1))
    priors = SectorDecoder(model, precision=precision, fractional_bits=count, interface_rule="minsum").quantization["priors"]
    assert (priors["zeroed"], priors["sign_flipped"]) == (0, 0) and priors["exact_zero"] < priors["count"]


def _cuda(**fields):
    """What a CUDA decoder says of its formats."""
    problem = headroom.LaneProblem(MATRIX, ("channel_llrs", list(LLRS)), precision="i8", kind=headroom.UNMODELLED)
    owner = SimpleNamespace(**{**dict(
        backend="cuda", precision="i8", fractional_bits=1, integer_bits=6, posterior_integer_bits=6, min_sum_offset=0.0,
        min_sum_normalization=1.0, min_sum_clamp=0.0, max_iterations=4,
        _quantization_warning=SimpleNamespace(problem_for=lambda _: problem)), **fields})
    return owner, quantization.readback(owner, precision=owner.precision)


def test_a_cuda_format_is_read_with_its_own_largest_message():
    """A CUDA decoder has no native record: its fields give the format, and the problem that it was built on the rest."""
    owner, report = _cuda(fractional_bits=3, integer_bits=3, posterior_integer_bits=4)
    (entry,) = report["owners"]
    assert (entry["source"], entry["token"], entry["q_format"]) == ("python_fallback", "i8f3", "Q4.3")
    record = entry["record"]
    assert (record["magnitude_codes"], record["posterior_codes"], record["priors"]["clipped"]) == (63, 127, 4)
    case = headroom.band_case("BpLsdDecoder", "direct_lane", "i8", kind=headroom.UNMODELLED, forced="cuda")
    problem = headroom.LaneProblem(MATRIX, ("channel_llrs", list(LLRS)), precision="i8", kind=headroom.BP_FROZEN)
    with quantization.collecting():
        item = quantization.emit_for_owner(owner, case, problem=problem, count=3)
    assert item.record == record and "clipped" in item.reasons and item.level == "high"
    _, mixed = _cuda(ensemble_size=4, member_fractional_bits=[1, 2, 2, 1], member_integer_bits=[6, 5, 5, 6])
    assert [(entry["token"], entry["members"]) for entry in mixed["owners"]] == [("i8f1", (0, 3)), ("i8f2", (1, 2))]
    assert _cuda(precision="f32", fractional_bits=0, integer_bits=0, posterior_integer_bits=0)[1] is None
    unread = quantization.readback(SimpleNamespace(fractional_bits=None), precision="i8")
    assert unread["counts"] == () and "unreadable" in quantization.describe_line(unread)


@pytest.mark.skipif("cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="CUDA build required")
def test_cuda_and_cpu_run_the_same_formats():
    rng = np.random.default_rng(1)
    matrix = np.zeros((30, 80), np.uint8)
    for column in range(80):
        matrix[rng.choice(30, 3, replace=False), column] = 1
    options = dict(channel_probs=rng.uniform(1e-4, 0.05, 80), max_iterations=5, ensemble_size=4)
    for named, q_format in (({}, "Q6.1"), (dict(fractional_bits=3), "Q4.3"), (dict(fractional_bits="auto"), "Q3.4")):
        with quantization_outcomes() as found:
            for backend in ("cuda", "cpu"):
                EnsembleBpLsdDecoder(matrix, backend=backend, precision="i8", **options, **named)
        card, twin = found
        assert card["record"]["q_format"] == twin["record"]["q_format"] == q_format
        for key in ("magnitude_codes", "posterior_codes", "priors", "transform"):
            assert card["record"][key] == twin["record"][key]
        assert all(card[key] == twin[key] for key in ("level", "reasons", "route", "auto"))
    # Two rounds in place admit 11 bits, and the CPU's int16 store takes 8 at most.
    sixteen = dict(options, precision="i16", max_iterations=2, fractional_bits="auto")
    assert [EnsembleBpLsdDecoder(matrix, backend=backend, **sixteen).fractional_bits for backend in ("cuda", "cpu")] == [8, 8]
    axes = [ensemble_native.SerialEnsembleAxis.HorizontalChecks, ensemble_native.SerialEnsembleAxis.VerticalBits] * 2
    with quantization_outcomes() as found:
        mixed = EnsembleBpLsdDecoder(matrix, backend="cuda", precision="i8", axes=axes, fractional_bits="auto", **options)
    assert [entry["q_format"] for entry in quantization.readback(mixed, precision="i8")["owners"]] == ["Q6.1", "Q5.2"]
    assert found and all("cuda_mixed_axes" in entry["reasons"] for entry in found)
    model = _sector_model(re.sub(r"error\([^)]*\)", "error(.03)", SECTORS))
    assert [cls(model, precision="i8", fractional_bits="auto").fractional_bits for cls in (sector_cuda_owner, SectorDecoder)] == [2, 2]


# ---------------------------------------------------------------------------
# the warning
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _recorded():
    """The ``QuantizationWarning`` that the block gives."""
    found = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield found
    found.extend(entry for entry in caught if issubclass(entry.category, ldpc.QuantizationWarning))


def _bp(name, precision, count=None, cls=ldpc.BpDecoder, **options):
    matrix, probs, _ = format_parents(name)
    return with_hooks(cls)(matrix, channel_probs=probs, precision=precision, fractional_bits=count,
                           **{"max_iterations": 8, **options})


def _sector(name, precision, count=None, **options):
    return SectorDecoder(format_model(name), precision=precision, fractional_bits=count, **options)


def _window(precision="i8", **options):
    model, rounds = coordinate_window_problem()
    return ldpc.Vibe(model, window=3, commit=1, detector_rounds=rounds, precision=precision, **options)


def test_a_warning_for_each_kind_of_outcome():
    builds = [lambda: _bp("surface_d5", "i8"), lambda: _bp("surface_d5", "i8", _min_sum_offset=0.5),
              lambda: _bp("surface_d5", "i8", 3), lambda: _bp("surface_d5", "i16"), _window]
    for build, given in ((build, given) for build in builds for given in (1, 0)):
        with _recorded() as found:
            build()
        assert len(found) == given


@pytest.mark.parametrize("build", (
    lambda: _bp("surface_d5", "f32"), lambda: _bp("surface_d5", "f64", cls=ldpc.BpLsdDecoder),
    lambda: _bp("surface_d5", "f32", cls=EnsembleBpDecoder), lambda: _sector("surface_d5", "f64"), lambda: _window("f32")))
def test_float_never_warns(build):
    with _recorded() as found:
        build()
    assert found == []


#: Each level with its reason. The evidence is a comparison of failures with float32 on the same shots: a count that fails
#: separably more often is no information alone, and one that does not is.
LEVELS = [
    ("high", "sector_i8_class_c", lambda: _sector("bb72", "i8", 2)),
    ("high", "sector_i8_class_c", lambda: _sector("bb72", "i8", 2, interface_rule="minsum")),
    ("high", "sector_i8_class_b", lambda: _sector("superdense_d5", "i8", 2)),
    ("high", "bp_serial_lane_degree_9", lambda: _bp("bb72", "i8")),
    ("high", "bp_serial_lane_degree_9", lambda: _bp("bb72", "i8", "auto", max_iterations=20)),
    ("high", "bp_serial_lane_degree_9", lambda: _bp("bb72", "i16")),
    ("high", "bp_serial_lane_degree_9", lambda: _bp("bb72", "i16", "auto", max_iterations=20)),
    ("high", "bp_int16_store_degree_9", lambda: _bp("bb72", "i16", 8, cls=EnsembleBpDecoder)),
    ("high", "bp_recomputed_clipped", lambda: _bp("bb72", "i16", 12, schedule="SingleScanFlooding")),
    ("high", "bp_recomputed_i8_coarse", lambda: _bp("surface_uniform_d5", "i8", max_iterations=20, schedule="SingleScanFlooding")),
    ("high", "clipped", lambda: ldpc.BpDecoder(np.ones((1, 4)), channel_llrs=[70.0] * 4, precision="i8", max_iterations=4)),
    ("elevated", "headroom", lambda: _sector("surface_d5", "i8", 3, llr_cap=40.0)),
    ("elevated", "resolution_floor", lambda: ldpc.BpDecoder(np.ones((1, 3)), channel_llrs=[1.0, 1.2, 1.4], precision="i8",
                                                            max_iterations=4, fractional_bits=1)),
    ("elevated", "unmodelled_kind", lambda: _bp("surface_d5", "i8", cls=EnsembleBpDecoder, _sticky_posterior=False)),
    ("info", "", lambda: _bp("bb72", "i8", cls=ldpc.BpLsdDecoder)), ("info", "", lambda: _bp("bb72", "i16", cls=ldpc.BpOsdDecoder)),
    ("info", "", lambda: _bp("bb72", "i16", schedule="SingleScanFlooding", max_iterations=20)),
    ("info", "", lambda: _bp("bb72", "i16", "auto", schedule="SingleScanFlooding", max_iterations=20)),
    ("info", "", lambda: _bp("bb72", "i8", cls=EnsembleBpDecoder, ensemble_size=16, max_iterations=10, layered=False,
                             schedule="SerialVerticalBitwise")),
    ("info", "", lambda: _bp("bb72", "i16", cls=EnsembleBpDecoder, ensemble_size=2, max_iterations=30, layered=True,
                             schedule="SerialVerticalBitwise")),
    ("info", "", lambda: _bp("superdense_d5", "i8", cls=EnsembleBpDecoder, ensemble_size=16)),
    ("info", "", lambda: _bp("surface_uniform_d5", "i8", max_iterations=20)),
    ("info", "", lambda: _bp("surface_uniform_d5", "i8", "auto", max_iterations=20, schedule="SingleScanFlooding")),
    ("info", "", lambda: _bp("surface_d5", "i16")), ("info", "", lambda: _sector("bb72", "i8")),
    ("info", "", lambda: _sector("superdense_d5", "i8")), ("info", "", lambda: _sector("superdense_d5", "i16")),
    ("info", "", lambda: _sector("surface_uniform_d5", "i8")), ("info", "", lambda: _sector("surface_uniform_d5", "i8", 3)),
    ("info", "", lambda: _sector("surface_uniform_d5", "i8", "auto", interface_rule="minsum")),
    ("info", "", lambda: _sector("surface_uniform_d5", "i16", ensemble_size=8, layered=True, passes=3, repair="lsd")),
]


@pytest.mark.parametrize("level, reason, build", LEVELS)
@int16_store_or_skip()
def test_the_level_of_a_format(level, reason, build):
    with quantization_outcomes() as found:
        build()
    (outcome,) = found
    assert outcome["level"] == level and (not reason or reason in (*outcome["reasons"], *outcome["evidence"]))


def test_the_text_names_the_risk_and_its_evidence():
    with _recorded() as found:
        _sector("bb72", "i8", 2)
        _sector("surface_d5", "i8")
        _bp("surface_d5", "i8", 1, cls=ldpc.BpLsdDecoder)
    risky, usual, named = (entry.message for entry in found)
    assert [message.severity for message in (risky, usual, named)] == ["high", "info", "info"]
    (row,) = risky.report["evidence"]
    assert str(risky).startswith("integer quantisation, high risk: ")
    assert f"known risky: {row['risk']} ({row['evidence']})" in str(risky) and "docs/quantization.md" in row["evidence"]
    assert str(usual).startswith("integer quantisation, for information") and usual.report["evidence"] == ()
    assert "fractional_bits=1 is not the qualified default 2" in str(named)


@pytest.mark.parametrize("keywords", ({}, dict(ensemble_size=4), dict(ensemble_size=1), dict(window=3)))
def test_a_default_format_is_silent_and_the_same_one_by_name_informs(keywords):
    circuit = surface_circuit(5, basis="x", p=2e-3)
    with _recorded() as found:
        decoder = ldpc.Vibe(circuit, **keywords)
    owners = quantization._owners(decoder)
    assert found == [] and owners and all(owner.quantization["token"].startswith("i16") for owner in owners)
    for named in (dict(precision="i16"), dict(fractional_bits=6), dict(fractional_bits="auto")):
        quantization._reset_registry()
        with _recorded() as found:
            ldpc.Vibe(circuit, **keywords, **named)
        assert [entry.message.severity for entry in found] == ["info"], named


def test_the_source_of_a_format():
    with quantization_outcomes() as found:
        for count in (None, 3, "auto"):
            _bp("surface_d5", "i8", count)
    assert [outcome["source"] for outcome in found] == ["default", "explicit", "auto"]


def test_a_repeated_construction_reads_nothing_for_a_warning(monkeypatch):
    """The report of a window that warned of nothing new is made when it is read, from the arrays as they were given."""
    calls = []
    for module, name in ((_core, "_quantization_report"), (_core, "_sector_quantization_report"), (headroom, "_digest")):
        monkeypatch.setattr(module, name, lambda *args, _call=getattr(module, name), **kwargs: (
            calls.append(_call), _call(*args, **kwargs))[1])
    matrix = np.kron(np.eye(4, dtype=np.uint8), np.ones((1, 3), np.uint8))
    probs = np.linspace(0.01, 0.12, 12)

    def window():
        return ldpc.BpDecoder(matrix, channel_probs=probs, precision="i8", max_iterations=4, window=2, commit=1,
                              detector_rounds=[0, 1, 2, 3])
    builds = (window, lambda: _bp("bb72", "i8"), lambda: _sector("bb72", "i8"), _window)
    with _recorded() as found:
        first, *_ = [build() for build in builds]
    assert len(found) == len(builds)
    calls.clear()
    with _recorded() as again:
        second, *_ = [build() for build in builds]
    assert again == [] and calls == []
    probs[:], matrix[:] = 0.4, 0
    report, late = (decoder.explain()["quantization"]["warning"] for decoder in (first, second))
    assert report == found[0].message.report and report["emitted"] and report["message"] == str(found[0].message)
    assert calls and not late["emitted"] and late["message"] == report["message"]
    assert [entry["fingerprint"] for entry in late["outcomes"]] == [entry["fingerprint"] for entry in report["outcomes"]]
    assert second.diagnostics["quantization"]["warning"] == late


def test_new_probabilities_leave_the_warning_to_the_next_construction():
    model, rounds = coordinate_window_problem()
    keywords = dict(window=3, commit=1, detector_rounds=rounds, precision="i8")
    counts = []
    decoder = ldpc.BpLsdDecoder(model, **keywords)
    quantization._reset_registry()
    for step in (lambda: decoder.update_channel_probs(0.05),
                 lambda: ldpc.BpLsdDecoder(model, **keywords).update_channel_probs(0.05)):
        with _recorded() as found:
            step()
        counts.append(len(found))
    assert counts == [0, 1] and not decoder.explain()["quantization"]["warning"]["emitted"]


def test_a_dropped_decoder_frees_its_problem():
    model = SectorModel.from_circuit(format_circuit("surface_d3"))
    parent, probs, _ = original_parent_matrices(model)
    matrix, probs = dense_pcm(parent), np.array(probs, np.float64)
    references = [weakref.ref(item) for item in (model, matrix, probs)]
    decoders = [SectorDecoder(model, precision="i8"), ldpc.BpDecoder(matrix, channel_probs=probs, precision="i8")]
    del decoders, model, parent, matrix, probs
    gc.collect()
    assert [reference() for reference in references] == [None] * 3


@pytest.mark.parametrize("prefixes", (True, False))
def test_the_warning_points_at_the_line_that_builds_the_decoder(prefixes, monkeypatch):
    """Python 3.10 and 3.11 have no ``skip_file_prefixes``: the frames of the package are counted there."""
    if not prefixes:
        warn = warnings.warn
        monkeypatch.setattr(quantization, "_HAS_SKIP_FILE_PREFIXES", False)
        monkeypatch.setattr(warnings, "warn", lambda message, category=None, stacklevel=1, source=None: warn(
            message, category, stacklevel + 1, source))
    with _recorded() as found:
        ldpc.BpDecoder(MATRIX, channel_probs=0.05, precision="i8")
        ldpc.Vibe(format_circuit("surface_d5"), precision="i8")
        ldpc.BpDecoder(format_circuit("surface_d5"), precision="i16", window=2)
    assert [entry.filename for entry in found] == [__file__] * 3


def test_a_filter_silences_the_warning_or_makes_it_an_error(capfd):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=ldpc.QuantizationWarning)
        _bp("bb72", "i8")
    assert caught == []
    with _recorded() as found:
        _bp("bb72", "i8")
    assert found == []  # it was given
    with warnings.catch_warnings():
        warnings.simplefilter("error", ldpc.QuantizationWarning)
        for _ in range(2):
            with pytest.raises(ldpc.QuantizationWarning):
                _bp("surface_d5", "i8")
    assert capfd.readouterr() == ("", "")  # the native code prints nothing


# ---------------------------------------------------------------------------
# Sinter: a parent sees no problem, a worker has no filters
# ---------------------------------------------------------------------------
def test_a_sinter_parent_gives_one_line_and_its_workers_the_risks():
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder
    circuit = format_circuit("bb72")
    dem = circuit.detector_error_model()
    with _recorded() as parent:
        usual, _, risky, auto, _ = [SinterDecoder(ldpc.Vibe, method="sector_passing", circuit=circuit, **options) for options in (
            dict(precision="i8"), dict(precision="i8"), dict(precision="i8", fractional_bits=2),
            dict(precision="i8", fractional_bits="auto"), dict(precision="f32"))]
    assert [entry.message.severity for entry in parent] == ["info"] * 3
    assert "fractional_bits=default" in str(parent[0].message) and "classified in its Sinter worker" in str(parent[0].message)
    with _recorded() as worker:
        for adapter in (usual, risky, risky):
            adapter.compile_decoder_for_dem(dem=dem)
    assert [entry.message.severity for entry in worker] == ["high"]
    with quantization_outcomes() as found:
        auto.compile_decoder_for_dem(dem=dem)
    assert (found[0]["fractional_bits"], found[0]["source"]) == (0, "auto")


def _sinter_worker(payload, dem, path):
    import stim
    with open(path, "w") as handle, contextlib.redirect_stderr(handle):
        for _ in range(2):
            pickle.loads(payload).compile_decoder_for_dem(dem=stim.DetectorErrorModel(dem))


@pytest.mark.slow  # starts a process that builds two decoders of BB72
def test_a_spawned_worker_prints_a_high_risk_once(tmp_path):
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder
    circuit, path = format_circuit("bb72"), tmp_path / "stderr.txt"
    adapter = SinterDecoder(ldpc.Vibe, method="sector_passing", precision="i8", fractional_bits=2, circuit=circuit)
    process = multiprocessing.get_context("spawn").Process(target=_sinter_worker, daemon=True, args=(
        pickle.dumps(adapter), str(circuit.detector_error_model()), str(path)))
    process.start()
    process.join(timeout=300)
    assert process.exitcode == 0 and path.read_text().count("high risk") == 1
