"""The five decoder classes and the three private ensemble classes behind ``Vibe`` take one set of options: one spelling,
one default and one refusal each. Every invalid combination is refused at construction, and the object that comes back is
the native class itself.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import replace

import numpy as np
import pytest

import ldpc
from ldpc._decoders import construct as _construct
from ldpc._decoders.keywords import with_hooks
from _helpers import (
    decoder_named, ensemble_native, EnsembleBpDecoder, hamming74_pcm, is_capability_refusal, native_class,
    ragged_matrix, skip_without_forced_simd)

PCM = hamming74_pcm()
PROBS = [0.05] * 7

BP = ("BpDecoder", "BpOsdDecoder", "BpLsdDecoder")
SOLVERS = ("OsdDecoder", "LsdDecoder")
ENSEMBLES = ("EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder")
REPAIRS = ("BpOsdDecoder", "BpLsdDecoder")
ALL = BP + SOLVERS + ENSEMBLES

Axis, Member = ensemble_native.SerialEnsembleAxis, ensemble_native.SerialEnsembleMember
Policy, Simd = ensemble_native.SerialEnsembleExecutionPolicy, ensemble_native.SerialEnsembleSimdMode
H, V = Axis.HorizontalChecks, Axis.VerticalBits
Schedule = ldpc.BpSchedule


def build(name: str, **keywords):
    """One class on the Hamming code, with four iterations and two members where it has them."""
    own = {} if name in SOLVERS else {"max_iterations": 4}
    if name in ENSEMBLES and not {"axes", "members"} & keywords.keys():
        own["ensemble_size"] = 2
    return with_hooks(decoder_named(name))(PCM, channel_probs=PROBS, **{**own, **keywords})


# ---------------------------------------------------------------------------
# The names and their signatures
# ---------------------------------------------------------------------------

_ROUTES = "method=None passes=None iterations_per_pass=None partition=None prior_policy=None hard_reweight_weight=None "
_PRIORS = "channel_probs=None channel_llrs=None "
_WINDOW = "detector_rounds=None window=None commit=None rounds=None "
#: The parameters of each class in their order, with their defaults.
SIGNATURES = {
    BP: f"problem {_ROUTES}{_PRIORS}precision=f32 schedule=None check_update=None layered=None layers=None backend=auto "
        f"max_iterations=None logical_observables=None fractional_bits=None {_WINDOW}options",
    SOLVERS: f"problem {_PRIORS}precision=f32 backend=auto logical_observables=None {_WINDOW}options",
    ENSEMBLES: f"problem {_PRIORS}precision=f32 schedule=None layered=None layers=None backend=auto "
               "max_iterations=None logical_observables=None fractional_bits=None members=None ensemble_size=None "
               "correction_limit=None axes=None seed=None options",
}


@pytest.mark.parametrize("name,expected", [(name, text) for names, text in SIGNATURES.items() for name in names])
def test_each_class_takes_these_parameters_with_these_defaults(name: str, expected: str) -> None:
    parameters = list(inspect.signature(decoder_named(name)).parameters.values())
    if name in REPAIRS:  # resolved to f32 on a matrix, to the route's own precision on a circuit
        expected = expected.replace("precision=f32", "precision=None")
    assert " ".join(p.name if p.default is p.empty else f"{p.name}={p.default}" for p in parameters) == expected
    assert (parameters[0].kind, parameters[-1].kind) == (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_KEYWORD)
    assert {p.kind for p in parameters[1:-1]} == {inspect.Parameter.KEYWORD_ONLY}


def test_the_public_decoders_are_the_five_classes_and_the_ensembles_have_private_names() -> None:
    assert {name for name in ldpc.__all__ if name.endswith(("Decoder", "Ensemble"))} == {*BP, *SOLVERS}
    for name in ENSEMBLES:
        assert decoder_named(name) is getattr(ldpc, f"_{name}")


@pytest.mark.parametrize("precision", ("f32", "f64"))
@pytest.mark.parametrize("name", ALL)
def test_a_call_returns_the_native_decoder_which_is_an_instance_of_its_class(name: str, precision: str) -> None:
    decoder, cls = build(name, precision=precision), decoder_named(name)
    assert isinstance(decoder, native_class(cls, precision)) and type(decoder).__module__ == "ldpc._core"
    assert cls.__module__ == "ldpc" and isinstance(decoder, cls) and type(decoder) is not cls
    assert decoder.precision == precision


# ---------------------------------------------------------------------------
# What is refused, and in which words
# ---------------------------------------------------------------------------

_COVER = [[0], [1], [2]]
_SECOND_SPELLINGS = [
    ("member_family", "layered", "layered="), ("message_precision", "i16", "precision="),
    ("message_frac_bits", 6, "fractional_bits="), ("frac_bits", 2, "fractional_bits="), ("quant_mag_bits", 8, "precision="),
    ("message_bits", 8, "precision=")]
#: Each control of a CUDA call. The list is written out: a control that leaves the library's list fails here.
_CUDA_CONTROLS = (
    "device_id", "chunk_shots", "cooperative_threads", "use_cuda_graph", "stream_chunks", "collect_posteriors",
    "repair_workspace_budget_bytes", "repair_device_headroom_bytes", "lsd_local_columns", "lsd_local_rows",
    "lsd_overflow_slots")
#: (classes, keywords, error, the words as a pattern in which NAME is the class).
REFUSED = [
    # keywords no class has
    (ALL, {"logical_only": False}, TypeError, "unexpected keyword 'logical_only'"),
    *((ALL, {key: 6}, TypeError, f"unexpected keyword '{key}'")
      for key in ("integer_bits", "posterior_integer_bits", "_posterior_integer_bits")),
    *((ALL, {key: value}, ValueError, f"^NAME: {key} is a second spelling.*{canonical}")
      for key, value, canonical in _SECOND_SPELLINGS),
    # words outside a vocabulary
    *((ALL, {"precision": word}, ValueError, "precision must be one of") for word in ("f16", "float32", "", 32)),
    (("BpDecoder", *SOLVERS, *ENSEMBLES), {"precision": None}, ValueError, "precision must be one of"),
    *((ALL, {"backend": word}, ValueError, "backend must be one of") for word in ("sve", "sse", "", "AVX2")),
    (BP + ENSEMBLES, {"schedule": "NotASchedule"}, ValueError, "schedule"),
    (("BpDecoder",), {"check_update": "Nope"}, ValueError, r"^NAME: check_update must name a BpCheckUpdate \['MinSum'"),
    # 0 and 1 are no booleans here
    *((BP + ENSEMBLES, {"layered": value}, ValueError, "layered must be True, False or None")
      for value in ("layered", "serial", 0, 1, "auto")),
    # an integer store where there is none, or a rule it cannot run
    (SOLVERS, {"precision": "i16"}, ValueError, "fixed-point message store"),
    (SOLVERS, {"precision": "i8"}, ValueError, r"^NAME: precision='i8' is not supported; supported precisions are \['f32', 'f64'\]$"),
    *((BP, {"precision": word, "check_update": "ProductSum"}, (TypeError, ValueError), "check_update|incompatible")
      for word in ("i8", "i16")),
    (SOLVERS, {"fractional_bits": 6}, ValueError,
     "^NAME: fractional_bits=6: a standalone solver has no fixed-point message store; omit it$"),
    *((BP + ENSEMBLES, {"fractional_bits": value}, ValueError,
       rf"^NAME: fractional_bits={value!r} needs an integer precision: pass precision='i16' or 'i8' \(precision='f32' is a "
       r"floating format\)$") for value in (6, "auto")),
    (ENSEMBLES, {"precision": "i16", "fractional_bits": 4}, ValueError,
     "^NAME: fractional_bits must be from 5 to 8 with precision='i16'; got 4$"),
    (BP + ENSEMBLES, {"fractional_bits": "six"}, ValueError, "^NAME: fractional_bits must be a whole number of at least 0, or 'auto'; got 'six'$"),
    *((SOLVERS, {key: value}, TypeError, f"^NAME: '{key}' selects nothing on a standalone solver$")
      for key, value in (("layered", True), ("layered", False))),
    # a number that is no integer
    *((names, {key: value}, ValueError, f"^NAME: {key} must be an integer; got {re.escape(repr(value))}$")
      for names, key in ((BP, "max_iterations"), (REPAIRS + SOLVERS, "refinement"), (("LsdDecoder", "BpLsdDecoder"), "bits_per_step"),
                         (BP + SOLVERS, "window")) for value in (True, np.False_, "4", 4.0)),
    # one order a decoder
    (ENSEMBLES, {"schedule": Schedule.Flooding}, ValueError, "ensemble member schedule"),
    (ENSEMBLES, {"schedule": Schedule.SerialHorizontalCheckwise, "axes": [H]}, ValueError, "same thing"),
    *((BP, {"layered": True, "schedule": schedule}, ValueError, "partitions a serial iteration")
      for schedule in (Schedule.Flooding, Schedule.SingleScanFlooding)),
    (BP + ENSEMBLES, {"layered": False, "layers": _COVER}, ValueError, "layered=False refuses it"),
    # layers: a solver has no order, whatever the layers; elsewhere the first violation is named
    *((SOLVERS, {"layers": layers}, ValueError, "no BP stage") for layers in (_COVER, [[0, 1, 2]], [[0, 1], []], [[0, 1, 2, 3]])),
    *((BP + ENSEMBLES, {"layers": layers}, (ValueError, RuntimeError), words) for layers, words in (
        ([[0, 1], [], [2]], "is empty"), ([[0, 1, 2, 3]], r"outside \[0, 3\)"), ([[0, 1, 2, -1]], r"outside \[0, 3\)"),
        ([[0, 1, 2], [0]], "repeats"), ([[0, 0, 1, 2]], "repeats"), ([[0, 1]], "do not cover the axis"),
        ([], "do not cover the axis"))),
    *((ALL, {"layers": layers}, ValueError, "layers") for layers in ("not a sequence", 3, [1, 2, 3], [["a"]])),
    *((BP + ENSEMBLES, {"layers": [[0, value], [1], [2]]}, ValueError,
       f"(?=.*must be an integer axis index).*{re.escape(repr(value))}")
      for value in (1.0, 1.7, "1", True, False, None, [1], 1 + 0j)),
    # a control of a CUDA call beside a CPU decoder
    *((("BpLsdDecoder",), {"backend": "scalar", key: 1}, ValueError, f"NAME: {key} is a CUDA execution control")
      for key in _CUDA_CONTROLS),
    (("BpOsdDecoder",), {"backend": "scalar", "chunk_shots": 64}, ValueError, "NAME: chunk_shots is a CUDA execution control"),
    (("EnsembleBpLsdDecoder",), {"backend": "scalar", "lsd_local_rows": 8}, ValueError,
     "NAME: lsd_local_rows is a CUDA execution control"),
    (("LsdDecoder",), {"backend": "scalar", "collect_statistics": True}, ValueError,
     "NAME: collect_statistics is a CUDA execution control"),
]


@pytest.mark.parametrize("name,keywords,error,words", [
    pytest.param(name, *row, id=f"{name}-{row[0]}") for names, *row in REFUSED for name in names])
def test_a_wrong_option_is_refused_in_the_same_words_on_every_class(name: str, keywords: dict, error, words: str) -> None:
    with pytest.raises(error, match=words.replace("NAME", name)):
        build(name, **keywords)


@pytest.mark.parametrize("name", ALL)
def test_a_backend_word_is_a_cap_and_avx512_is_refused_only_where_it_cannot_run(name: str) -> None:
    for word in ("auto", ldpc.simd_backend(), "scalar", "neon", "avx2"):
        build(name, backend=word)
    try:
        build(name, backend="avx512")
    except ValueError as refusal:  # the sentence says whether the CPU or the environment lacks it
        assert re.search(r"backend='avx512'.*(this CPU does not provide|LDPC_SIMD_BACKEND)", str(refusal), re.S)


# ---------------------------------------------------------------------------
# What a decoder reads back
# ---------------------------------------------------------------------------

#: (classes, keywords, the attributes afterwards). Members read as the axis of each.
READ_BACK = [
    (REPAIRS, {"precision": None}, {"precision": "f32", "layered": False}),
    (REPAIRS + SOLVERS, {"refinement": np.int64(4)}, {"refinement": 4}),
    *((("BpLsdDecoder",), {"precision": word, "bits_per_step": 2}, {"bits_per_step": 2}) for word in ("f32", "i16", "i8")),
    # the integer stores: their fraction, and the int8 posteriors that stay saturated on a serial order
    (("BpDecoder",), {"precision": "i8"}, {"precision": "i8", "_sticky_posterior": True}),
    (("BpDecoder",), {"precision": "i8", "schedule": Schedule.Flooding}, {"_sticky_posterior": False}),
    (REPAIRS, {"precision": "i8"}, {"precision": "i8"}),
    (BP, {"precision": "i16"}, {"precision": "i16"}),
    (ENSEMBLES, {"precision": "i8"}, {"precision": "i8", "fractional_bits": 1, "_sticky_posterior": True}),
    (ENSEMBLES, {"precision": "i16", "axes": [H]}, {"precision": "i16", "fractional_bits": 5, "_simd_mode": "Force"}),
    (ENSEMBLES, {"precision": "i16", "axes": [H], "fractional_bits": 7}, {"fractional_bits": 7}),
    # layers
    *((BP + ENSEMBLES, {"layered": value}, {"layered": value is True}) for value in (None, True, False)),
    *((BP, {"schedule": schedule}, {"layered": False}) for schedule in (Schedule.Flooding, Schedule.SingleScanFlooding)),
    (BP + ENSEMBLES, {"layers": [[np.int64(0)], [np.int32(1)], [np.intp(2)]]}, {"layered": True}),
    (ENSEMBLES, {"layered": True, "_layered_colouring": ensemble_native.SerialEnsembleColouring.Dsatur},
     {"layered": True, "_layered_colouring": "Dsatur"}),
    # the count of members chooses the executor, and a named one wins over it
    (ENSEMBLES, {}, {"layered": False, "_simd_mode": "Auto", "_execution_policy": "AsyncMemberCohort",
                     "_chunk_byte_budget": "Throughput", "fractional_bits": None, "member_cutoff": "complete_round"}),
    (ENSEMBLES, {"_simd_mode": Simd.Off, "_execution_policy": Policy.PathParallelLatency, "layered": True, "backend": "auto"},
     {"_simd_mode": "Off", "_execution_policy": "PathParallelLatency", "layered": True}),
    *((("EnsembleBpLsdDecoder",), {"member_cutoff": "arrival", **more}, {"member_cutoff": "arrival"})
      for more in ({}, {"_execution_policy": Policy.ShotParallel})),
    # one axis gives two members, a longer list a member an entry, and a named count wins
    (ENSEMBLES, {"axes": [V]}, {"members": [V, V], "ensemble_size": 2}),
    (ENSEMBLES, {"axes": [H, V]}, {"members": [H, V]}),
    (ENSEMBLES, {"axes": [H, V, H]}, {"members": [H, V, H]}),
    (ENSEMBLES, {"axes": [V], "ensemble_size": 1}, {"members": [V]}),
    (ENSEMBLES, {"schedule": Schedule.SerialHorizontalCheckwise}, {"members": [H, H]}),
    # a word stands for its enumeration, in any case
    (("BpDecoder",), {"schedule": "SerialVerticalBitwise"}, {"schedule": "SerialVerticalBitwise"}),
    (REPAIRS + ENSEMBLES, {"schedule": "SerialHorizontalCheckwise"}, {}),
    *((("BpDecoder",), {"check_update": word}, {"check_update": "ProductSum"}) for word in ("ProductSum", "productsum")),
]


@pytest.mark.parametrize("name,keywords,expected", [
    pytest.param(name, *row, id=f"{name}-{row[0]}") for names, *row in READ_BACK for name in names])
def test_a_decoder_reads_back_what_its_options_resolve_to(name: str, keywords: dict, expected: dict) -> None:
    try:
        decoder = build(name, **keywords)
    except RuntimeError as error:
        if is_capability_refusal(error):  # no object for the integer precision in this build
            pytest.skip(str(error))
        raise
    read = {key: getattr(decoder, key) for key in expected}
    if "members" in read:
        read["members"] = [member.axis for member in read["members"]]
    assert {key: value if key == "members" else getattr(value, "name", value) for key, value in read.items()} == expected


def test_the_chunk_budgets_of_an_ensemble() -> None:
    assert ldpc._core.SERIAL_ENSEMBLE_MAX_CHUNK_BYTES == 64 << 20
    assert ldpc._core.SERIAL_ENSEMBLE_THROUGHPUT_CHUNK_BYTES == 192 << 20
    assert ldpc._core.SERIAL_ENSEMBLE_THROUGHPUT_CHUNK_BYTES < ldpc._core.SERIAL_ENSEMBLE_FORCE_CHUNK_BYTE_CEILING
    bare = native_class(EnsembleBpDecoder, "f64")(pcm=PCM, channel_probs=PROBS, max_iterations=4, ensemble_size=2)
    assert (bare._simd_mode.name, bare._chunk_byte_budget.name) == ("Auto", "Throughput")  # the native class itself


@pytest.mark.parametrize("name", BP)
def test_layered_gives_one_decoder_the_layers_of_its_schedules_axis(name: str) -> None:
    plain, horizontal = build(name), build(name, layered=True)
    vertical = build(name, layered=True, schedule=Schedule.SerialVerticalBitwise)
    count = ensemble_native.layered_layer_count
    # A vertical decoder is one path, whose bits are coloured by ascending column weight.
    assert (plain.layer_count, horizontal.layer_count, vertical.layer_count) == (
        0, count(PCM), count(PCM, axis=V, colouring=ensemble_native.SerialEnsembleColouring.WeightAscending))
    assert (sorted(horizontal.serial_schedule_order), sorted(vertical.serial_schedule_order)) == (list(range(3)), list(range(7)))
    if hasattr(horizontal, "schedule"):  # the two pipelines publish none
        assert horizontal.schedule is Schedule.SerialHorizontalCheckwise


@pytest.mark.parametrize("name", ENSEMBLES[:2])
def test_layers_have_as_many_members_as_they_have_orders(name: str) -> None:
    """Two layers have two orders, so a third member is refused; without layers the orders are drawn at random."""
    matrix = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], np.uint8)
    assert ensemble_native.layered_layer_count(matrix, axis=H) == 2

    def cohort(size: int, **more):
        return decoder_named(name)(matrix, channel_probs=[0.1] * 4, max_iterations=3, ensemble_size=size, seed=5, **more)

    assert cohort(2, layered=True).layered is True and cohort(3).layered is False
    with pytest.raises(RuntimeError, match="distinct layer orders available from L = 2"):
        cohort(3, layered=True)


@pytest.mark.parametrize("name", BP + ENSEMBLES)
def test_an_integer_store_reads_back_the_bits_its_largest_message_fills(name: str) -> None:
    for precision in ("i8", "i16"):
        try:
            decoder = build(name, precision=precision)
        except RuntimeError as error:
            if is_capability_refusal(error):
                pytest.skip(str(error))
            raise
        assert decoder.fractional_bits == decoder.quantization["fractional_bits"]
        assert 2 ** (decoder.integer_bits + decoder.fractional_bits) - 1 == decoder.quantization["magnitude_codes"]
    for precision in ("f32", "f64"):
        decoder = build(name, precision=precision)
        assert decoder.fractional_bits is None and decoder.integer_bits is None


@pytest.mark.parametrize("name", BP)
@pytest.mark.parametrize("precision", ("i16", "i8"))
def test_an_integer_lane_reads_back_each_setting_as_the_float_lane_does(name: str, precision: str) -> None:
    options = dict(schedule="SerialVerticalBitwise", check_update="MinSum", min_sum_normalization=0.75, _min_sum_offset=1.0,
                   layered=False)
    decoder = build(name, precision=precision, _syndrome_check_interval=2, **options)
    reference = build(name, precision="f32", **options)
    for key in ("schedule", "check_update", "min_sum_normalization", "min_sum_offset", "layered", "min_sum_clamp", "max_iterations"):
        assert getattr(decoder, key) == getattr(reference, key), key
        with pytest.raises(AttributeError):  # an option is of the construction
            setattr(decoder, key, getattr(decoder, key))
        assert getattr(type(decoder), key).__doc__
        assert ("no keyword sets it" in getattr(type(decoder), key).__doc__) == (key in ("min_sum_offset", "min_sum_clamp"))
    assert decoder._syndrome_check_interval == 2


def test_a_one_member_ensemble_batches_on_vectors_with_the_scalar_rows() -> None:
    skip_without_forced_simd()
    rng = np.random.default_rng(3)
    matrix = ragged_matrix([6] * 30, 60, rng)
    syndromes = ((rng.random((64, 60)) < 0.04).astype(np.uint8) @ matrix.T % 2).astype(np.uint8)
    options = dict(channel_probs=[0.04] * 60, ensemble_size=1, max_iterations=8, layered=True)
    vector, scalar = EnsembleBpDecoder(matrix, **options), EnsembleBpDecoder(matrix, _simd_mode=Simd.Off, **options)
    (rows, details), (expected, loop) = (d.batch_decode(syndromes, num_threads=2, details=True) for d in (vector, scalar))
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(details.iterations, loop.iterations)
    assert vector.counters["selected_backend"] is not ensemble_native.SerialEnsembleBackend.Scalar
    assert vector.counters["selected_vector_width"] > 1 == scalar.counters["selected_vector_width"]


@pytest.mark.parametrize("name", ENSEMBLES)
@pytest.mark.parametrize("openmp", [True, False])
def test_the_executor_is_one_that_the_build_and_the_count_have(name: str, openmp: bool, monkeypatch) -> None:
    """Several members run as a cohort; one member, or no OpenMP, runs shots in parallel."""
    monkeypatch.setattr(ldpc._core, "_HAS_OPENMP", openmp)
    assert build(name)._execution_policy is (Policy.AsyncMemberCohort if openmp else Policy.ShotParallel)
    assert build(name, ensemble_size=1)._execution_policy is Policy.ShotParallel
    assert build(name, _execution_policy=Policy.PathParallelLatency)._execution_policy is Policy.PathParallelLatency


# ---------------------------------------------------------------------------
# CUDA: the options that reach the native constructor, seen without a device
# ---------------------------------------------------------------------------


@pytest.fixture
def cuda_options(monkeypatch):
    """``cuda_options(name, **keywords)``: the keywords the native CUDA class of ``name`` would be built with."""
    class Probe:
        def __init__(self, **keywords):
            self.options, self.fractional_bits = keywords, keywords.get("fractional_bits")

    monkeypatch.setattr(ldpc._native_core, "_CudaOptionProbe", Probe, raising=False)
    rows = [replace(row, cuda_bound_name="_CudaOptionProbe",
                    cuda_precisions=("f32", "i16", "i8") if row.dtype == "f32" else ("f64",),
                    cuda_precision_rules={"i8": {"fractional_bits": (0, 6)}, "i16": {"fractional_bits": (0, 14)}})
            for row in _construct.available_decoder_capabilities(ldpc._native_core)
            if row.central_name in BP + ENSEMBLES and row.dtype in ("f32", "f64")]
    monkeypatch.setattr(_construct, "available_decoder_capabilities", lambda core: rows)
    return lambda name, **keywords: build(name, backend="cuda", **keywords).options


_MEMBERS = [Member(H, [2, 1, 0])]
_I8 = {"precision": "i8", "layered": False}
#: (classes, keywords, the native options they give); ... stands for an option that is not passed on, which the native
#: class then resolves by its own rule.
CUDA_OPTIONS = [
    # an omitted order is serial and layered, which an ensemble leaves to the capacity rule of the native class
    *((BP, {"precision": precision}, {"layered": True, "schedule": ...}) for precision in ("f32", "f64", "i8", "i16")),
    *((ENSEMBLES, {"precision": precision}, {"layered": None, "schedule": ...}) for precision in ("f32", "f64", "i8", "i16")),
    *((names, {"schedule": word}, {"schedule": word, "layered": layered}) for names, layered in ((BP, True), (ENSEMBLES, None))
      for word in ("SerialHorizontalCheckwise", "SerialVerticalBitwise")),
    (BP + ENSEMBLES, {"layered": False}, {"layered": False}),
    (ENSEMBLES, {"seed": 0}, {"layered": None}),
    # a named flooding schedule, a rule without layers and explicit members keep their own order
    *((BP, {"schedule": word}, {"layered": False}) for word in ("Flooding", "SingleScanFlooding")),
    (BP, {"check_update": "ProductSumProbabilityRatios"}, {"layered": False, "schedule": ...}),
    (BP, {"check_update": "ProductSum"}, {"layered": True}),
    (ENSEMBLES, {"members": _MEMBERS}, {"layered": ..., "members": _MEMBERS}),
    (("BpDecoder",), {"layers": _COVER}, {"layered": True}),
    # a store is passed on by its width, its fraction only where it is named
    *((BP + ENSEMBLES, {**_I8, "schedule": word}, {"message_bits": 8, "fractional_bits": ...})
      for word in ("SerialHorizontalCheckwise", "SerialVerticalBitwise")),
    (BP + ENSEMBLES, {**_I8, "fractional_bits": 3}, {"message_bits": 8, "fractional_bits": 3}),
    *((ENSEMBLES, {"precision": "i8", **axes}, {"message_bits": 8, "fractional_bits": ...}) for axis, size in ((H, 3), (V, 7))
      for axes in ({"axes": [axis]}, {"axes": np.array([axis, axis], dtype=object)}, {"members": [Member(axis, list(range(size)))] * 2})),
    # the member count of an axes list, as on the CPU
    *((ENSEMBLES, {"axes": axes}, {"ensemble_size": count}) for axes, count in (([V], 2), ([H, V, H], 3), (None, 2))),
    (ENSEMBLES, {"axes": [V], "ensemble_size": 1}, {"ensemble_size": 1}),
]


@pytest.mark.parametrize("name,keywords,expected", [
    pytest.param(name, *row, id=f"{name}-" + re.sub(" object at 0x[0-9a-f]+", "", str(row[0]))) for names, *row in CUDA_OPTIONS
    for name in names])
def test_the_options_a_cuda_decoder_is_built_with(cuda_options, name: str, keywords: dict, expected: dict) -> None:
    given = cuda_options(name, **{key: value for key, value in keywords.items() if value is not None})
    read = {key: given.get(key, ...) for key in expected}
    assert {key: getattr(value, "name", value) for key, value in read.items()} == expected


def test_cuda_refusals_that_come_before_the_native_constructor(cuda_options) -> None:
    with pytest.raises(ValueError, match="layered=False"):
        cuda_options("BpDecoder", layers=_COVER, layered=False)
    for backend in ("auto", "cuda"):
        for value in (True, 6.0, "6", -1):
            with pytest.raises(ValueError, match="must be a whole number of at least 0"):
                build("EnsembleBpLsdDecoder", backend=backend, precision="i16", fractional_bits=value)
    for row in _construct.available_decoder_capabilities(ldpc._native_core):
        row.cuda_precision_rules["i8"]["fractional_bits"] = (1, 2)  # the band is the native table's
    with pytest.raises(ValueError, match="fractional_bits must be from 1 to 2 with"):
        cuda_options("EnsembleBpLsdDecoder", precision="i8", fractional_bits=3)
