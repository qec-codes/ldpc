"""The precision fixes the integer width: a message has the bits that ``fractional_bits`` and the sign leave of its store. An
omitted ``fractional_bits`` follows the axis and the size of a cohort, the same on the CPU and on CUDA, and every decoder reads
the counts that it runs with."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import ldpc
from _helpers import DecodingPlan, EnsembleBpDecoder, ensemble_native, ExecutionProfile, RepairOptions

cuda_only = pytest.mark.skipif("cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="optional CUDA build is disabled")
BACKENDS = ["scalar", pytest.param("cuda", marks=cuda_only)]

MATRIX = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], np.uint8)
GIVEN = dict(channel_probs=[.001, .2, .05, .3, .002], max_iterations=4)
SYNDROMES = np.array([[number >> bit & 1 for bit in range(3)] for number in range(8)], np.uint8)
ORDERS = {"H": (ensemble_native.SerialEnsembleAxis.HorizontalChecks, [2, 0, 1]),
          "V": (ensemble_native.SerialEnsembleAxis.VerticalBits, [4, 3, 2, 1, 0])}


def cohort(axes: str, backend: str, **options):
    members = [ensemble_native.SerialEnsembleMember(*ORDERS[axis]) for axis in axes]
    return EnsembleBpDecoder(MATRIX, **GIVEN, backend=backend, members=members, precision="i8", **options)


def counts(decoder) -> tuple:
    return decoder.fractional_bits, decoder.integer_bits, decoder.posterior_integer_bits


@pytest.mark.filterwarnings("ignore:explicit serial ensemble contains")
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("axes, expected", [("H" * 15, (1, 6, 6)), ("H" * 16, (3, 4, 4)), ("V" * 16, (2, 5, 5))],
                         ids=["15 horizontal", "16 horizontal", "16 vertical"])
def test_an_omitted_fraction_follows_the_axis_and_the_size_of_the_cohort(backend, axes, expected) -> None:
    omitted, named = cohort(axes, backend), cohort(axes, backend, fractional_bits=expected[0])
    assert omitted.fractional_bits == expected[0] == named.fractional_bits
    if backend == "cuda":  # the CPU reads the fraction alone
        assert counts(omitted) == expected == counts(named)
    (rows, details), (want, wanted) = (decoder.batch_decode(SYNDROMES, details=True) for decoder in (omitted, named))
    np.testing.assert_array_equal(rows, want)
    np.testing.assert_array_equal(details.iterations, wanted.iterations)
    assert cohort(axes, backend, fractional_bits=1).fractional_bits == 1


def test_the_warning_of_a_named_fraction_names_the_default_of_its_cohort() -> None:
    for size, apart in ((16, True), (15, False)):
        ldpc._decoders.quantization._reset_registry()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            cohort("H" * size, "scalar", fractional_bits=1)
        assert caught and any("not the qualified default 3" in str(entry.message) for entry in caught) == apart


@cuda_only
def test_each_axis_and_precision_reads_its_own_counts_on_cuda() -> None:
    options = dict(GIVEN, backend="cuda", layered=False)
    for precision, expected in (("f32", (None, None)), ("i8", (6, 6)), ("i16", (10, 10))):
        decoder = ldpc.BpDecoder(MATRIX, **options, schedule="SerialHorizontalCheckwise", precision=precision)
        assert counts(decoder)[1:] == expected
        assert precision == "f32" or decoder.fractional_bits == {"i8": 1, "i16": 5}[precision]
    axes = [axis for axis, _ in ORDERS.values()]
    assert EnsembleBpDecoder(MATRIX, **options, ensemble_size=2, seed=69, precision="i8", axes=axes).member_integer_bits == [6, 5]
    mixed = cohort("HV" * 8, "cuda")
    assert (mixed.member_integer_bits, mixed.member_fractional_bits) == ([4, 5] * 8, [3, 2] * 8)


@pytest.mark.parametrize("backend", BACKENDS)
def test_no_keyword_narrows_the_integer_bits(backend) -> None:
    def compiled(**named):
        options = dict(max_iterations=4, schedule="SerialHorizontalCheckwise", layered=False, fractional_bits=6, **named)
        return DecodingPlan("bp", "i8", options, repair=RepairOptions("lsd")).compile(
            MATRIX, channel_probs=GIVEN["channel_probs"], execution=ExecutionProfile(backend, 1))
    compiled()
    with pytest.raises((TypeError, ValueError), match="integer_bits"):
        compiled(integer_bits=1)
