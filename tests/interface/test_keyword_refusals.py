"""What the constructors of the decoder classes say to a keyword or a word they do not take, and which words they do.

A keyword that a class does not take is a ``TypeError`` by name and a wrong value a ``ValueError``, both before the native
constructor, so that no caller meets a native signature. ``REFUSED`` holds the sentences whole.
"""

from __future__ import annotations

from collections.abc import Mapping
import inspect
import re

import numpy as np
import pytest

import ldpc
from ldpc import schedules, utils
from ldpc._decoders import capabilities as _capabilities, construct as _construct, keywords as _keywords, resolve as _resolve
from ldpc._sector.keywords import _WORDS
from ldpc.dem import compile_dem
from _circuits import surface_circuit
from _helpers import all_syndromes, decoder_named, DecodingPlan, ensemble_native, ExecutionProfile, hamming74_pcm

PCM = hamming74_pcm()
BITS = PCM.shape[1]
SYNDROMES = all_syndromes(3)
BP, SOLVERS = ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder"), ("LsdDecoder", "OsdDecoder")
ENSEMBLES = ("EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder")
PUBLIC = (*BP, *SOLVERS, "Vibe")
ALL = (*BP, *SOLVERS, *ENSEMBLES, "Vibe")
Axis = ensemble_native.SerialEnsembleAxis


def build(name: str, **keywords):
    return decoder_named(name)(PCM, **{**({} if "channel_llrs" in keywords else {"channel_probs": 0.1}), **keywords})


# The refusals ----------------------------------------------------------------------------------------------------------


def _but(*names: str) -> tuple[str, ...]:
    return tuple(name for name in ALL if name not in names)


_ORDERS = ("ldpc.BpOsdDecoder takes osd_method= and osd_order=, ldpc.BpLsdDecoder lsd_method= and lsd_order=, "
           "and every other class runs order 0; omit it")
_ONE_BY_ONE = "pass schedule='SerialVerticalBitwise', layers=[[i] for i in order]"
_SEED = "for a matrix, pass layered=False and seed="
#: (classes, ldpc2's keyword, what to do in its place)
LDPC2 = [
    (ALL, "error_rate", "pass channel_probs="), (ALL, "error_channel", "pass channel_probs="),
    (ALL, "max_iter", "pass max_iterations="),
    (ALL, "bp_method", "pass check_update='MinSum' or 'ProductSum' to a single BP class"),
    (ALL, "ms_scaling_factor", "pass min_sum_normalization="),
    (_but("Vibe"), "serial_schedule_order", _ONE_BY_ONE),
    (_but("Vibe"), "random_serial_schedule", f"{_ONE_BY_ONE} for one permutation"),
    (_but("Vibe"), "random_schedule_seed", "seed the permutation you pass as singleton layers"),
    *((("Vibe",), key, _SEED) for key in ("serial_schedule_order", "random_serial_schedule", "random_schedule_seed")),
    (ALL, "omp_thread_count", "pass num_threads= to the batch call"),
    (ALL, "input_vector_type", "ldpc decodes syndromes only"),
    (_but("BpOsdDecoder"), "osd_method", _ORDERS), (_but("BpOsdDecoder"), "osd_order", _ORDERS),
    (_but("BpLsdDecoder"), "lsd_method", _ORDERS), (_but("BpLsdDecoder"), "lsd_order", _ORDERS),
    (ALL, "always_run_lsd", "decode with ldpc.LsdDecoder on the log_prob_ratios of a BpDecoder"),
]
_SCHEDULES = "schedule must name a BpSchedule ['Flooding', 'SingleScanFlooding', 'SerialVerticalBitwise', 'SerialHorizontalCheckwise']"
_ON_CUDA_ALONE = "is not an option of this decoder on either backend (backend='cuda' admits only"
_TWO_AXES = "logical_observables must be a 2D array-like or sparse matrix"
#: (classes, keywords, error, the whole sentence, in which NAME is the class).
REFUSED = [
    *((names, {key: 1}, TypeError, f"NAME: '{key}' is ldpc2's keyword; {instead}") for names, key, instead in LDPC2),
    (ALL, dict(error_rate=0.1, max_iter=7), TypeError,
     "NAME: these are ldpc2's keywords. 'error_rate': pass channel_probs=. 'max_iter': pass max_iterations="),
    (ALL, dict(num_threads=2), TypeError,
     "NAME() got an unexpected keyword 'num_threads': pass it to decode() or batch_decode()"),
    *((ALL, dict(no_such_option=value), TypeError, "NAME() got an unexpected keyword 'no_such_option'") for value in (1, [0])),
    ((*SOLVERS, "Vibe"), dict(schedule="Flooding"), TypeError, "NAME() got an unexpected keyword 'schedule'"),
    *(((*BP, *ENSEMBLES), dict(schedule=word), ValueError, f"NAME: {_SCHEDULES}; got '{word}'{now}") for word, now in (
        ("serial", ", which is 'SerialVerticalBitwise' now"), ("parallel", ", which is 'SingleScanFlooding' now"),
        ("SERIAL", ""), ("serial_relative", ""))),
    ((*ENSEMBLES, "Vibe"), dict(_simd_mode="fast"), ValueError,
     "NAME: simd_mode must name a SerialEnsembleSimdMode ['Off', 'Force', 'Auto']; got 'fast'"),
    ((*ENSEMBLES, "Vibe"), dict(axes=["diagonal", "vertical"]), ValueError,
     "NAME: axes must be 'horizontal' or 'vertical'; got 'diagonal'"),
    *(((*ENSEMBLES, "Vibe"), dict(axes=[word]), ValueError,
       f"NAME: axes: '{word}' is a SerialEnsembleAxis member name; the axis string is '{axis}'") for word, axis in (
        ("HorizontalChecks", "horizontal"), ("horizontal_checks", "horizontal"), ("VerticalBits", "vertical"),
        ("verticalbits", "vertical"))),
    (("BpDecoder",), dict(precision="i8", _check_syndrome=True), TypeError,
     "NAME(precision='i8'): 'check_syndrome' is an option of precision 'f32', 'f64'"),
    (_but("BpDecoder"), dict(_check_syndrome=True), TypeError, f"NAME: check_syndrome {_ON_CUDA_ALONE} True)"),
    (_but(*BP), dict(check_update="MinSum"), TypeError, f"NAME: check_update {_ON_CUDA_ALONE} MinSum)"),
    (SOLVERS, dict(layers=[list(range(BITS))]), ValueError,
     "NAME: layers= partitions a serial BP iteration's order and this class has no BP stage: leave it out"),
    (ALL, dict(logical_observables=np.ones(BITS, np.uint8)), ValueError, _TWO_AXES),
    *((ALL, dict(channel_probs=probs), ValueError, f"NAME: channel_probs must be probabilities from 0 to 1; got {got}. "
       "Pass log-likelihood ratios as channel_llrs") for probs, got in (
        (1.5, "1.5"), (-0.1, "-0.1"), (np.nan, "nan"), (np.inf, "inf"), (np.r_[np.full(BITS - 1, 0.1), 2.0], "2"))),
]


@pytest.mark.parametrize("name,keywords,error,sentence", [
    pytest.param(name, *row, id=f"{name}-{row[0]}") for names, *row in REFUSED for name in names])
def test_a_class_refuses_what_it_does_not_take_in_these_words(name: str, keywords: dict, error, sentence: str) -> None:
    with pytest.raises(error, match=f"^{re.escape(sentence.replace('NAME', name))}$"):
        build(name, **keywords)


@pytest.mark.parametrize("name", SOLVERS)
def test_the_signature_of_a_solver_names_no_keyword_that_it_always_refuses(name: str) -> None:
    assert not {"layers", "layered", "fractional_bits"} & inspect.signature(decoder_named(name)).parameters.keys()


@pytest.mark.skipif(not any(row.cuda_bound_name for row in _capabilities.available_decoder_capabilities(ldpc._core)),
                    reason="a CUDA build is required; no device is used")
@pytest.mark.parametrize("name", ENSEMBLES)
def test_a_cpu_option_beside_cuda_is_refused_as_one(name: str) -> None:
    with pytest.raises(TypeError, match=f"^{name}: simd_mode is a CPU option; backend='cuda' does not take it$"):
        build(name, backend="cuda", _simd_mode="Off")


@pytest.mark.parametrize("name", PUBLIC)
def test_a_file_name_a_compiled_model_and_one_row_of_a_sparse_array_are_no_matrix(name: str) -> None:
    for problem, hint in (("circuit.stim", "Read a file with stim.Circuit.from_file"),
                          (compile_dem(surface_circuit()), "Pass the circuit or error model it was compiled from")):
        for more in ({}, dict(window=2)):
            with pytest.raises(TypeError, match=f"^{name}: the problem must be a stim.Circuit, .* matrix; got \\w+. {hint}$"):
                decoder_named(name)(problem, **more)
    matrix = pytest.importorskip("scipy.sparse").csr_array(PCM)
    row = matrix[0]
    if len(row.shape) != 1:
        pytest.skip("this SciPy gives a row of a sparse array two dimensions")
    for problem, observed, sentence in ((matrix, dict(logical_observables=row), _TWO_AXES),
                                        (row, {}, "pcm must be a 2D array-like or sparse matrix")):
        with pytest.raises(ValueError, match=f"^{sentence}$"):
            decoder_named(name)(problem, channel_probs=0.1, **observed)


@pytest.mark.filterwarnings("ignore::ldpc.QuantizationWarning")
@pytest.mark.parametrize("route", [*ALL, "BpDecoder@i8", "sectors", "window", "window over the matrix", "plan"])
def test_every_entry_of_every_route_refuses_a_negative_count_of_threads(route: str) -> None:
    if route == "plan":
        decoder, checks = DecodingPlan("bp", options={"max_iterations": 4}).compile(PCM, channel_probs=0.1), len(PCM)
        with pytest.raises(ValueError, match="^num_threads must be non-negative$"):
            ExecutionProfile(num_threads=-1)
    elif route in ("sectors", "window", "window over the matrix"):
        circuit = surface_circuit(rounds=4)
        keywords = {"sectors": dict(proof="syndrome"), "window": dict(window=2, proof="syndrome"),
                    "window over the matrix": dict(window=2, method="full")}[route]
        decoder, checks = ldpc.Vibe(circuit, **keywords), circuit.num_detectors
    else:
        decoder, checks = build(route, logical_observables=np.eye(2, BITS, dtype=np.uint8)), len(PCM)
    rows = np.zeros((2, checks), np.uint8)
    entries = [(name, rows, {**more, "details": details}) for name, more in (
        ("batch_decode", {}), ("batch_decode_correction", {})) for details in (False, True)]
    if route != "plan":
        entries.append(("batch_decode", np.packbits(rows, axis=1, bitorder="little"), {"bit_packed": True}))
    if route not in ALL + ("BpDecoder@i8",):  # a decoder of one matrix runs one shot on the calling thread
        entries += [("decode", rows[0], {}), ("decode_correction", rows[0], {})]
    for entry, given, more in entries:
        with pytest.raises(ValueError, match="^num_threads must be non-negative$"):
            getattr(decoder, entry)(given, num_threads=-1, **more)
        getattr(decoder, entry)(given, num_threads=0, **more)


# The words and values that are taken -----------------------------------------------------------------------------------


def test_a_word_names_a_value_of_its_enumeration_in_any_case() -> None:
    named = build("EnsembleBpDecoder", _simd_mode="off", _node_lane_mode="OFF", axes=["Horizontal", Axis.VerticalBits])
    assert named._simd_mode is ensemble_native.SerialEnsembleSimdMode.Off
    assert named._node_lane_mode is ensemble_native.SerialEnsembleNodeLaneMode.Off
    assert [member.axis for member in named.members] == [Axis.HorizontalChecks, Axis.VerticalBits]
    assert build("BpDecoder", schedule="flooding", check_update="PRODUCTSUM").check_update is ldpc.BpCheckUpdate.ProductSum
    vertical = build("BpDecoder", schedule="serial_vertical_bitwise", check_update="min_sum")
    assert vertical.schedule is ldpc.BpSchedule.SerialVerticalBitwise


def test_no_two_values_of_one_enumeration_read_as_one_word() -> None:
    vocabularies = {name: list(enum.__members__) for name, enum in vars(ldpc._core).items()
                    if isinstance(getattr(enum, "__members__", None), Mapping)}
    vocabularies.update({f"sector {key}": list(words.__members__) for key, words in _WORDS.items()})
    vocabularies["axes"] = [*_resolve.AXIS_WORDS, *_resolve.AXIS_WORDS.values()]
    assert len(vocabularies) > 20
    for name, values in vocabularies.items():
        assert len({_resolve.lexical_key(value) for value in values}) == len(values), name


def test_every_axis_is_a_word_and_no_member_name() -> None:
    refused = "^axis: 'VerticalBits' is a SerialEnsembleAxis member name; the axis string is 'vertical'$"
    takes_an_axis = (lambda axis: schedules.AxisScheduleSpec(PCM, axis=axis, order=range(3 if axis == "horizontal" else BITS)).axis,
                     lambda axis: schedules.AxisScheduleSpec.generated(PCM, count=1, seed=0, axis=axis)[0].axis,
                     lambda axis: utils.colouring(PCM, axis=axis))
    for call in takes_an_axis:
        assert call("Vertical") == call("vertical") != call("horizontal")
        with pytest.raises(ValueError, match=refused):
            call("VerticalBits")
    circuit = surface_circuit()
    assert ldpc.Vibe(circuit, axes="Vertical", ensemble_size=1).explain()["options"]["axes"] == "vertical"
    with pytest.raises(ValueError, match="'VerticalBits' is a SerialEnsembleAxis member name; the axis string is 'vertical'$"):
        ldpc.Vibe(circuit, axes="VerticalBits", ensemble_size=1)


@pytest.mark.parametrize("name", (*BP, "EnsembleBpDecoder"))
def test_an_omitted_budget_is_thirty_iterations(name: str) -> None:
    assert build(name).max_iterations == _keywords.MAX_ITERATIONS == 30


@pytest.mark.parametrize("name", ALL)
def test_probabilities_are_one_a_bit_or_one_for_all_and_may_be_0_or_1(name: str) -> None:
    one, each = build(name, channel_probs=0.1), build(name, channel_probs=[0.1] * BITS)
    np.testing.assert_array_equal(one.batch_decode(SYNDROMES), each.batch_decode(SYNDROMES))
    assert list(getattr(one, "channel_llrs", [])) == list(getattr(each, "channel_llrs", []))
    for probs in (0.0, 0.5, 0.75, 1.0, np.full(BITS, 0.75)):
        build(name, channel_probs=probs)


@pytest.mark.parametrize("name,precision", [(name, precision) for name in PUBLIC for precision in ("f32", "f64", "i16", "i8")
                                            if name not in SOLVERS or precision[0] == "f"])
def test_a_construction_counts_its_ratios_and_wants_them_finite(name: str, precision: str) -> None:
    for llrs, words in (([3.0] * (BITS - 1), "size"), ([3.0] * (BITS + 1), "size"), ([np.nan] + [3.0] * (BITS - 1), "finite"),
                        (np.r_[np.full(BITS - 1, 3.0), np.inf], "finite")):
        with pytest.raises((ValueError, RuntimeError), match=words):
            build(name, channel_llrs=llrs, precision=precision)


@pytest.mark.parametrize("name", PUBLIC)
def test_an_update_takes_a_probability_for_each_bit_and_a_refused_one_changes_nothing(name: str) -> None:
    decoder = build(name)
    before = decoder.batch_decode(SYNDROMES)
    for wrong, sentence in (
            *(([value] + [0.1] * (BITS - 1), f"channel_probs must be probabilities from 0 to 1; got {value}. Pass "
               "log-likelihood ratios to update_llrs()") for value in (1.5, -0.1, np.nan)),
            *(([0.2] * count, f"channel_probs takes one probability for each of the {BITS} columns of the matrix; got {count}")
              for count in (BITS - 1, BITS + 1))):
        for form in (wrong, np.array(wrong)):
            with pytest.raises(ValueError, match=f"^{re.escape('update_channel_probs: ' + sentence)}$"):
                decoder.update_channel_probs(form)
    np.testing.assert_array_equal(decoder.batch_decode(SYNDROMES), before)
    decoder.update_channel_probs(np.full(BITS, 0.75))
    decoder.update_channel_probs([1.0] * BITS)


@pytest.mark.parametrize("schedule,native", [(None, "check_order"), ("SerialHorizontalCheckwise", "check_order"),
                                             ("SerialVerticalBitwise", "bit_order")])
@pytest.mark.parametrize("name", BP)
def test_layers_of_one_entry_are_an_order_of_the_schedules_axis(name: str, schedule, native: str) -> None:
    order = list(range(BITS if native == "bit_order" else len(PCM)))[::-1]
    central = build(name, layers=[[entry] for entry in order], schedule=schedule, max_iterations=4)
    # The native class, told the order itself, and for a repair the history that the public one resolves.
    history = {} if name == "BpDecoder" else {"llr_history": ldpc._core.LlrHistoryMode.RoundMinimum}
    told = _construct.resolved_native_class(decoder_named(name), "f32")(
        pcm=PCM, channel_probs=[0.1] * BITS, max_iterations=4, **{native: order}, **history,
        schedule=getattr(ldpc.BpSchedule, schedule or "SerialHorizontalCheckwise"))
    assert list(central.serial_schedule_order) == order == list(told.serial_schedule_order)
    np.testing.assert_array_equal(central.batch_decode(SYNDROMES), told.batch_decode(SYNDROMES))
