"""Belief propagation on codes small enough to solve by hand: the posteriors, decisions and iteration counts that a call leaves,
for every schedule and check update, and the log-likelihood ratio that each channel probability becomes."""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _helpers import at_precision, decode_info, decoder_named, EnsembleBpDecoder, hamming74_pcm, SUPPORTED_BP_PAIRS, syndrome_for

FLOODING = ("Flooding", "SingleScanFlooding")
PAIR = np.array([[1, 1]], np.uint8)  # one check on two bits: a bit's message is the other bit's prior
CHAIN = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)


@pytest.mark.parametrize("precision, schedule, check_update", [
    (precision, *pair) for precision in ("f32", "f64", "i16", "i8") for pair in SUPPORTED_BP_PAIRS
    if precision in ("f32", "f64") or pair[1] == ldpc.BpCheckUpdate.MinSum])
def test_no_iteration_leaves_the_priors_and_their_decision(precision, schedule, check_update) -> None:
    decoder = ldpc.BpDecoder(np.array([[1, 0, 0], [0, 1, 0]], np.uint8), channel_llrs=[2.0, -3.0, 4.0], max_iterations=0,
                             schedule=schedule, check_update=check_update, precision=precision)
    for priors, decision in (([2.0, -3.0, 4.0], [0, 1, 0]), ([5.0, 3.0, 7.0], [0, 0, 0])):
        decoder.update_llrs(priors)
        row, iterations, converged = decode_info(decoder, [1, 0])
        assert (row.tolist(), iterations, converged) == (decision, 0, False)
        np.testing.assert_allclose(decoder.log_prob_ratios, priors, rtol=2e-6)
        rows, details = decoder.batch_decode([[1, 0], [0, 0]], num_threads=2, details=True)  # a prior below 0: no zero shortcut
        assert rows.tolist() == [decision] * 2 and details.iterations.tolist() == [0, 0]


#: (matrix, priors, the error to find or None, keywords, posteriors after one iteration), min-sum unless named.
HAMMING, WRONG_BIT = hamming74_pcm(), [6.0, 6.0, 6.0, 6.0, -6.0, 6.0, 6.0]
ONE_ITERATION = {
    "clamp": (PAIR, [10.0, 10.0], None, dict(check_update="ProductSum", _product_sum_clamp=2.0), [8.0, 8.0]),
    "offset": (PAIR, [10.0, 10.0], None, dict(check_update="ProductSum", _product_sum_offset=4.0, _product_sum_normalization=0.5),
               [7.0, 7.0]),
    "a check of one bit": (np.array([[1], [1]], np.uint8), [2.0], [1], {}, [-198.0]),  # each sends 100
    "min-sum offset": (PAIR, [10.0, 10.0], None, dict(_min_sum_offset=4.0, min_sum_normalization=0.5), [7.0, 7.0]),
    "min-sum clamp": (PAIR, [10.0, 10.0], None, dict(_min_sum_clamp=2.0, schedule="SingleScanFlooding", backend="scalar"), [8.0, 8.0]),
}


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("case", ONE_ITERATION)
def test_one_iteration_gives_these_posteriors(case: str, precision: str) -> None:
    matrix, priors, error, keywords, posteriors = ONE_ITERATION[case]
    decoder = ldpc.BpDecoder(matrix, channel_llrs=priors, max_iterations=1, precision=precision, _check_syndrome=error is not None,
                             **{"check_update": "MinSum", **keywords})
    for key in keywords.keys() - {"schedule", "check_update", "backend"}:
        assert getattr(decoder, key.replace("_min_sum", "min_sum")) == keywords[key]
    row, iterations, converged = decode_info(decoder, syndrome_for(np.array(error), matrix) if error else [1])
    np.testing.assert_allclose(decoder.log_prob_ratios, posteriors, atol=2e-4)
    assert iterations == 1 and (error is None or (row.tolist() == error and converged))


#: Four checks on six bits, each bit in two or three of them.
SMALL = np.array([[1, 1, 1, 0, 0, 1], [0, 1, 1, 1, 0, 0], [1, 0, 1, 1, 1, 0], [0, 1, 0, 1, 1, 1]], np.uint8)


@pytest.mark.parametrize("schedule, check_update", SUPPORTED_BP_PAIRS)
@pytest.mark.parametrize("precision, atol", [("f32", 1e-5), ("f64", 1e-12)])
def test_the_iterations_are_those_of_the_definition(precision, atol, schedule, check_update) -> None:
    """A flooding schedule replaces all messages at once, a serial one those of one check or of one bit."""
    priors = np.array([1.5, -0.7, 2.2, 0.4, 1.1, 0.9])
    decoder = ldpc.BpDecoder(SMALL, channel_llrs=priors, max_iterations=3, schedule=schedule, check_update=check_update,
                             precision=precision)
    edges, axis = np.argwhere(SMALL), {"SerialHorizontalCheckwise": 0, "SerialVerticalBitwise": 1}.get(schedule.name)
    blocks = [edges] if axis is None else [edges[edges[:, axis] == unit] for unit in range(SMALL.shape[axis])]
    for syndrome, iterations in (([1, 0, 1, 1], 3), ([1, 0, 1, 0], 1)):  # one that stays unsolved, then one solved at once
        sent = np.zeros(SMALL.shape)
        for block in blocks * iterations:
            told, new = priors + sent.sum(axis=0) - sent, sent.copy()  # what each bit tells each check
            for check, bit in block:
                values = np.array([told[check, other] for other in np.flatnonzero(SMALL[check]) if other != bit])
                size = abs(values).min() if check_update.name == "MinSum" else 2 * np.arctanh(np.tanh(abs(values) / 2).prod())
                new[check, bit] = size * (-1) ** (np.count_nonzero(values <= 0) + syndrome[check])
            sent = new
        assert decode_info(decoder, syndrome)[1:] == (iterations, iterations == 1)
        np.testing.assert_allclose(decoder.log_prob_ratios, priors + sent.sum(axis=0), rtol=0, atol=atol)


def test_an_exact_zero_posterior_decides_one_as_version_2_does() -> None:
    options = dict(max_iterations=1, schedule="SingleScanFlooding", precision="f64")
    decoder = ldpc.BpDecoder(HAMMING, channel_probs=[0.05] * 7, **options)
    row, iterations, converged = decode_info(decoder, syndrome_for(np.array([1, 0, 0, 0, 0, 0, 0]), HAMMING))
    assert (row.tolist(), iterations, converged) == ([1, 0, 0, 0, 0, 0, 0], 1, True) and decoder.log_prob_ratios[0] == 0.0
    for check_update in ("ProductSum", "ProductSumProbabilityRatios"):
        decoder = ldpc.BpDecoder([[1, 1], [1, 1]], channel_llrs=[0.0, 0.0], check_update=check_update, **options)
        assert decoder.decode([0, 1]).tolist() == [1, 1] and decoder.iter == 1


def test_near_zero_a_flooding_decision_has_a_band_and_a_serial_one_the_sign_alone() -> None:
    near = np.finfo(np.float64).eps * 8
    for schedule, band in (("Flooding", True), ("SingleScanFlooding", True), ("SerialHorizontalCheckwise", False)):
        options = dict(channel_llrs=[near, 2.0], schedule=schedule, precision="f64", _check_syndrome=False)
        assert ldpc.BpDecoder(PAIR, max_iterations=0, **options).decode([1]).tolist() == [band, 0]
        for check_update in ("MinSum", "ProductSum"):  # the same rule for the sign of a message, which a second round keeps
            decoder = ldpc.BpDecoder(PAIR, max_iterations=2, check_update=check_update, backend="scalar", **options)
            decoder.decode([1])
            assert decoder.log_prob_ratios[1] == (2.0 + near if band else 2.0 - near)


@pytest.mark.parametrize("schedule", FLOODING)
def test_product_sum_keeps_large_values_in_f64_and_float_intermediates_in_f32(schedule: str) -> None:
    options = dict(max_iterations=1, _check_syndrome=False, check_update="ProductSum", schedule=schedule)
    for more, want in (({}, 40.0), (dict(_product_sum_clamp=2.0), 22.0)):
        decoder = ldpc.BpDecoder(PAIR, channel_llrs=[20.0, -20.0], precision="f64", **options, **more)
        decoder.decode([1])
        np.testing.assert_allclose(decoder.log_prob_ratios, [want, -want], atol=1e-6)
    single, double = (ldpc.BpDecoder(PAIR, channel_probs=[1e-6, 1e-6], precision=precision, **options) for precision in ("f32", "f64"))
    assert single.decode([1]).tolist() == [0, 0] and min(single.log_prob_ratios) > 1e-3
    assert double.decode([1]).tolist() == [1, 1] and np.abs(double.log_prob_ratios).max() < 1e-4


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("keywords", [dict(_product_sum_clamp=2.0), dict(_product_sum_offset=4.0, _product_sum_normalization=0.5)], ids=str)
def test_probability_ratios_take_the_transforms_of_product_sum(precision: str, keywords: dict) -> None:
    for check_update in ("ProductSum", "ProductSumProbabilityRatios"):
        decoder = ldpc.BpDecoder(PAIR, channel_llrs=[10.0, 10.0], max_iterations=1, _check_syndrome=False, precision=precision,
                                 schedule="SingleScanFlooding", check_update=check_update, **keywords)
        assert decoder.decode([1]).tolist() == [0, 0] and decoder.iter == 1
        for key in ("_product_sum_clamp", "_product_sum_offset", "_product_sum_normalization"):
            assert getattr(decoder, key) == keywords.get(key, 1.0 if key.endswith("normalization") else 0.0)


def test_a_syndrome_check_after_each_iteration_stops_after_the_first() -> None:
    decoder = ldpc.BpDecoder(HAMMING, channel_llrs=WRONG_BIT, max_iterations=5, _syndrome_check_interval=1)
    row, iterations, converged = decode_info(decoder, syndrome_for(np.array([0, 0, 0, 0, 1, 0, 0]), HAMMING))
    assert decoder.schedule == ldpc.BpSchedule.SerialHorizontalCheckwise
    assert (row.tolist(), iterations, converged) == ([0, 0, 0, 0, 1, 0, 0], 1, True)


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("schedule", FLOODING)
@pytest.mark.parametrize("check_update", ["MinSum", "ProductSum"])
@pytest.mark.parametrize("pacing", [{"_check_syndrome": False}, {"_syndrome_check_interval": 3}], ids=str)
def test_a_shot_that_never_converges_ends_as_if_every_round_were_checked(precision, schedule, check_update, pacing) -> None:
    rng = np.random.default_rng(20261029)
    matrix = (rng.random((24, 48)) < 0.12).astype(np.uint8)
    options = dict(channel_probs=[0.08] * 48, max_iterations=7, schedule=schedule, check_update=check_update, precision=precision)
    checked, paced = ldpc.BpDecoder(matrix, **options), ldpc.BpDecoder(matrix, **options, **pacing)
    compared = 0
    for syndrome in (rng.random((40, 24)) < 0.5).astype(np.uint8):
        want, _, converged = decode_info(checked, syndrome)
        if not converged:
            row, iterations, _ = decode_info(paced, syndrome)
            assert iterations == 7
            np.testing.assert_array_equal(row, want)
            np.testing.assert_array_equal(paced.log_prob_ratios, checked.log_prob_ratios)
            compared += 1
    assert compared >= 10


@pytest.mark.parametrize("schedule", FLOODING)
@pytest.mark.parametrize("check_update", ["MinSum", "ProductSum"])
def test_a_zero_syndrome_leaves_the_priors_and_not_the_shot_before(schedule: str, check_update: str) -> None:
    decoder = ldpc.BpDecoder(CHAIN, channel_llrs=[6.0] * 3, max_iterations=3, schedule=schedule, check_update=check_update)
    decoder.decode([1, 0])
    row, iterations, converged = decode_info(decoder, [0, 0])
    assert (row.tolist(), iterations, converged) == ([0, 0, 0], 0, True)
    np.testing.assert_allclose(decoder.log_prob_ratios, [6.0] * 3)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_a_refused_change_of_the_priors_leaves_the_old_ones_to_one_shot_and_to_the_team(precision: str) -> None:
    decoder = ldpc.BpDecoder(CHAIN, channel_probs=[0.1, 0.2, 0.3], max_iterations=3, precision=precision)
    priors, rows = decoder.channel_llrs.copy(), decoder.batch_decode([[0, 0], [1, 1]], num_threads=2)
    with pytest.raises(ValueError, match="from 0 to 1; got nan"):
        decoder.update_channel_probs([0.15, np.nan, 0.25])
    np.testing.assert_array_equal(decoder.channel_llrs, priors)
    np.testing.assert_array_equal(decoder.batch_decode([[0, 0], [1, 1]], num_threads=2), rows)


def test_a_constructor_that_refuses_leaves_the_class_usable() -> None:
    """The observables are read after the decoder is placed: many refusals, then one construction that works."""
    for _ in range(32):
        with pytest.raises(RuntimeError, match="bit_count"):
            ldpc.BpDecoder(PAIR, channel_probs=[0.1] * 2, max_iterations=1, logical_observables=np.array([[1, 0, 1]], np.uint8))
    decoder = ldpc.BpDecoder(PAIR, channel_llrs=[1.0, 9.0], max_iterations=1, logical_observables=np.array([[1, 0]], np.uint8))
    assert decoder.decode([1]).tolist() == [1]
    with pytest.raises(RuntimeError, match="max_iterations"):
        ldpc.BpDecoder(PAIR, channel_llrs=[1.0, 1.0], max_iterations=-1)


# The channel probability as a log-likelihood ratio --------------------------------------------------------------------

LOWEST, LARGEST_LLR = 1e-12, 27.63102111592755  # the ratio of 1e-12


def prior(probability: float, name: str = "BpDecoder@f32") -> float:
    return float(decoder_named(name)(CHAIN, channel_probs=[probability] * 3, max_iterations=0).channel_llrs[0])


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_a_probability_of_one_half_or_more_is_a_positive_ratio_below_every_other(precision: str) -> None:
    """``0.5 - 1e-12`` rounds to one half in float32; a ratio of 0 would be read as a flip, the opposite of float64."""
    name = f"BpDecoder@{precision}"
    below = [prior(p, name) for p in (0.001, 0.1, 0.49, 0.499999)]
    assert below == sorted(set(below), reverse=True)
    np.testing.assert_allclose(below[:3], [np.log((1 - p) / p) for p in (0.001, 0.1, 0.49)], rtol=1e-5)
    for probability in (0.5, 0.6, 0.9, 0.999999, 1.0):
        assert 0.0 < prior(probability, name) < below[-1]


@pytest.mark.parametrize("probability", [0.001, 0.1, 0.49, 0.499999, 0.5, 0.6, 0.9, 0.999999, 1.0])
def test_every_class_takes_the_same_ratio_and_no_prior_votes_for_a_flip(probability: float) -> None:
    ensemble = EnsembleBpDecoder(CHAIN, channel_probs=[probability] * 3, ensemble_size=1, max_iterations=1, correction_limit=1)
    assert ensemble.decode([0, 0]).tolist() == [0, 0, 0]
    assert ensemble.last_posterior_llrs[0] == prior(probability)
    for name, more in (("BpDecoder@f32", dict(max_iterations=0)), ("BpDecoder@f64", dict(max_iterations=0)), ("OsdDecoder@f32", {}),
                       ("LsdDecoder@f32", {}), ("BpOsdDecoder@f32", dict(max_iterations=1)), ("BpLsdDecoder@f32", dict(max_iterations=1))):
        assert decoder_named(name)(CHAIN, channel_probs=[probability] * 3, **more).decode([0, 0]).tolist() == [0, 0, 0], name


def test_an_integer_lane_takes_the_ratio_to_one_step_and_the_same_lower_bound() -> None:
    step = 1.0 / 32.0  # five fractional bits
    for probability in (1e-3, 1e-6, 1e-9, LOWEST, 1e-13, 1e-30, 1e-300, 0.0):
        lane = at_precision(ldpc.BpDecoder, "i16")(CHAIN, channel_probs=[probability] * 3, max_iterations=1)
        ratio = prior(probability, "BpDecoder@f64")
        assert abs(ratio - lane._quantised_priors[0] * step) <= step
        assert probability > LOWEST or (ratio, lane._quantised_priors[0]) == (LARGEST_LLR, round(LARGEST_LLR / step))
