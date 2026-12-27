"""The serial schedules of BP and the check updates that every schedule takes.

The vertical iteration is held to a reference that folds the whole row for every message, and the order of the visits to the
one that ``layers=`` names. ``test_integer_rule.py`` is the reference of the integer formats, and
``test_small_batch_routes.py`` holds batches, transforms and repeated calls of every schedule to the scalar kernel.
"""
from __future__ import annotations

import numpy as np
import pytest

from _circuits import surface_sample
from _helpers import (
    all_syndromes, BP_CLASSES, BP_OSD_CLASSES, decode_info, hamming74_pcm, SERIAL_SCHEDULES, single_error_syndromes, syndrome_for)

import ldpc


def _vertical_min_sum(matrix, llrs, syndrome, rounds, offset, factor, clamp, order):
    """One shot in float32: the flips, the posteriors, the rounds and the proof. A message is the least magnitude of the other
    bits of its check, each as the last visit left it, so no running value can go stale."""
    f32, rows = np.float32, [np.flatnonzero(row).tolist() for row in matrix]
    checks = [np.flatnonzero(column).tolist() for column in matrix.T]
    sent = {(row, bit): f32(llrs[bit]) for row, bits in enumerate(rows) for bit in bits}
    posteriors = np.zeros(len(checks), f32)
    for done in range(1, rounds + 1):
        for bit in order:
            posterior, messages = f32(llrs[bit]), []
            for row in checks[bit]:
                others = [sent[row, other] for other in rows[row] if other != bit]
                size = min(map(abs, others), default=f32(100.0))  # a check of one bit sends 100
                size = f32(min(max(size - f32(offset), f32(0.0)) * f32(factor), clamp or np.inf))
                messages.append(-size if (syndrome[row] + sum(value <= 0 for value in others)) % 2 else size)
                sent[row, bit] = posterior
                posterior += messages[-1]
            posteriors[bit], later = posterior, f32(0.0)
            for row, message in zip(reversed(checks[bit]), reversed(messages)):
                sent[row, bit] += later
                later += message
        flips = (posteriors <= 0).astype(np.uint8)
        if np.array_equal(matrix @ flips % 2, syndrome):
            return flips, posteriors, done, True
    return flips, posteriors, rounds, False


def test_the_vertical_schedule_follows_its_rule_among_ties_and_zeros():
    """Small random graphs and orders of the bits. Priors tie and are zeros of both signs, some for a whole column. A zero is
    compared as a number: its sign reaches no decision."""
    rng, compared = np.random.default_rng(0x7A1E0), 0
    for case in range(120):
        checks, bits = int(rng.integers(2, 9)), int(rng.integers(3, 13))
        matrix = np.zeros((checks, bits), dtype=np.uint8)
        for row in matrix:
            row[rng.choice(bits, size=int(rng.integers(1, min(bits, 6) + 1)), replace=False)] = 1
        llrs = np.where(rng.random(bits) < 0.35, rng.choice([0.0, -0.0], bits),
                        rng.choice([0.5, -0.5, 1.0, -1.0, 1.25, -1.25, 3.0, -3.0, 2.5, -0.75], bits))
        offset, factor, clamp = ((0.0, 1.0, 0.0), (0.0, 1.0, 30.0), (0.5, 0.75, 2.5))[case % 3]
        rounds, order = int(rng.integers(1, 7)), (rng.permutation(bits) if case % 2 else np.arange(bits)).tolist()
        decoder = ldpc.BpDecoder(matrix, channel_llrs=llrs, max_iterations=rounds, schedule="SerialVerticalBitwise",
                                 check_update="MinSum", _min_sum_offset=offset, min_sum_normalization=factor,
                                 _min_sum_clamp=clamp, layers=[[bit] for bit in order] if case % 2 else None)
        for syndrome in rng.integers(0, 2, size=(4, checks)).astype(np.uint8):
            if syndrome.any():
                flips, posteriors, done, proved = _vertical_min_sum(matrix, llrs, syndrome, rounds, offset, factor, clamp, order)
                np.testing.assert_array_equal(decoder.decode(syndrome), flips, err_msg=str(case))
                np.testing.assert_array_equal(decoder.log_prob_ratios, posteriors, err_msg=str(case))
                assert (decoder.iter, decoder.converged) == (done, proved)
                compared += 1
    assert compared >= 300


@pytest.mark.parametrize("schedule", sorted(ldpc.BpSchedule.__members__))
def test_product_sum_reads_both_zeros_alike(schedule):
    """A channel of +0.0 and one of -0.0 say the same, so every row and posterior is equal as a number."""
    seen = 0
    for seed in range(6):
        results = []
        for zero in (0.0, -0.0):
            llrs = np.random.default_rng(seed).choice([zero, 1.5, -0.7, 3.0], size=7)
            decoder = ldpc.BpDecoder(hamming74_pcm(), channel_llrs=llrs.tolist(), max_iterations=8, precision="f64",
                                     schedule=ldpc.BpSchedule[schedule], check_update=ldpc.BpCheckUpdate.ProductSum)
            results.append([(*decode_info(decoder, shot.tolist()), np.asarray(decoder.log_prob_ratios))
                            for shot in all_syndromes(3)])
        seen += int(np.count_nonzero(llrs == 0))
        for (row, iterations, converged, posterior), other in zip(*results, strict=True):
            np.testing.assert_array_equal(row, other[0])
            assert (iterations, converged) == other[1:3]
            np.testing.assert_array_equal(posterior, other[3])
    assert seen > 5


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("check_update", ["MinSum", "ProductSum", "ProductSumProbabilityRatios"])
@pytest.mark.parametrize("schedule", ["Flooding", "SingleScanFlooding", "SerialVerticalBitwise", "SerialHorizontalCheckwise"])
def test_every_schedule_corrects_a_single_error_with_every_check_update_it_takes(
        precision, check_update, schedule
):
    def build(llrs):
        return ldpc.BpDecoder(hamming74_pcm(), channel_llrs=llrs, max_iterations=20, precision=precision,
                              schedule=getattr(ldpc.BpSchedule, schedule),
                              check_update=getattr(ldpc.BpCheckUpdate, check_update))

    if schedule.startswith("Serial") and check_update == "ProductSumProbabilityRatios":
        with pytest.raises(RuntimeError, match="ProbabilityRatios"):
            build([6.0] * 7)
        return
    for error in np.eye(7, dtype=np.uint8):
        # The flipped bit's prior points at the error, so the iteration settles on that one correction.
        decoding, iterations, converged = decode_info(build((6.0 - 12.0 * error).tolist()),
                                                      syndrome_for(error, hamming74_pcm()).tolist())
        assert converged and iterations >= 1 and list(decoding) == error.tolist()


# ----------------------------------------------------------------------------
# Every serial BP schedule, check update and visiting order, on a surface-code detector error model
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("check_update", ["MinSum", "ProductSum"])
@pytest.mark.parametrize("schedule", ["SerialVerticalBitwise", "SerialHorizontalCheckwise"])
@pytest.mark.parametrize("order", ["default", "permuted"])
def test_serial_bp_batches_threads_and_repair(precision, check_update, schedule, order):
    model, syndromes, _ = surface_sample(p=0.01, seed=23)
    pcm = model.check_matrix
    walked = pcm.shape[1 if schedule == "SerialVerticalBitwise" else 0]
    visits = np.arange(walked) if order == "default" else np.random.default_rng(23).permutation(walked)
    options = dict(channel_probs=model.channel_probs, max_iterations=30, precision=precision,
                   schedule=getattr(ldpc.BpSchedule, schedule), check_update=getattr(ldpc.BpCheckUpdate, check_update),
                   layers=None if order == "default" else [[int(visit)] for visit in visits])
    single = ldpc.BpDecoder(pcm, **options)
    assert list(single.serial_schedule_order) == visits.tolist()
    shots = [decode_info(single, syndrome.tolist()) for syndrome in syndromes]
    decodings = np.asarray([shot[0] for shot in shots], dtype=np.uint8)
    converged = np.array([shot[2] for shot in shots])
    satisfied = (decodings @ pcm.T % 2 == syndromes).all(axis=1)
    assert converged.mean() > 0.5 and np.array_equal(satisfied, converged)

    for counts in ((1, 4), (4, 1)):
        decoder = ldpc.BpDecoder(pcm, **options)
        for threads in counts:
            batch, details = decoder.batch_decode(syndromes, num_threads=threads, details=True)
            np.testing.assert_array_equal(batch, decodings)
            np.testing.assert_array_equal(np.abs(details.iterations), [abs(shot[1]) for shot in shots])
            np.testing.assert_array_equal(details.converged, converged)

    if order == "permuted":  # the order is walked
        plain = ldpc.BpDecoder(pcm, **dict(options, layers=None))
        assert not np.array_equal(plain.batch_decode(syndromes, details=True)[1].iterations, details.iterations)

    pipeline = ldpc.BpOsdDecoder(pcm, **options)
    assert list(pipeline.serial_schedule_order) == visits.tolist()
    repaired = np.asarray(pipeline.batch_decode(syndromes), dtype=np.uint8)
    np.testing.assert_array_equal([pipeline.decode(syndrome) for syndrome in syndromes], repaired)
    np.testing.assert_array_equal(repaired[converged], decodings[converged])
    np.testing.assert_array_equal(repaired @ pcm.T % 2, syndromes)


# ----------------------------------------------------------------------------
# The visiting order of the serial BP schedules, given as singleton ``layers=``
# ----------------------------------------------------------------------------


def _units(pcm, schedule):
    """The serial schedule's own units: columns bitwise, rows checkwise."""
    return pcm.shape[1] if schedule == ldpc.BpSchedule.SerialVerticalBitwise else pcm.shape[0]


@pytest.mark.parametrize("decoder_cls", BP_CLASSES)
@pytest.mark.parametrize("schedule", SERIAL_SCHEDULES)
def test_the_default_order_is_the_identity(decoder_cls, schedule):
    pcm = hamming74_pcm()
    identity = list(range(_units(pcm, schedule)))
    options = dict(problem=pcm, channel_llrs=[3.5, -2.0, 4.0, 1.5, -3.0, 2.5, 0.5], max_iterations=20,
                   schedule=schedule, check_update=ldpc.BpCheckUpdate.MinSum)
    default, explicit = decoder_cls(**options), decoder_cls(**options, layers=[[i] for i in identity])
    assert list(default.serial_schedule_order) == list(explicit.serial_schedule_order) == identity
    for syndrome in single_error_syndromes(pcm):
        assert list(default.decode(syndrome)) == list(explicit.decode(syndrome))
        np.testing.assert_array_equal(default.log_prob_ratios, explicit.log_prob_ratios)


@pytest.mark.parametrize("decoder_cls", BP_CLASSES + BP_OSD_CLASSES)
@pytest.mark.parametrize("schedule", SERIAL_SCHEDULES)
@pytest.mark.parametrize("fault", ["short", "duplicate", "out of range"])
def test_an_order_that_is_no_permutation_is_refused(decoder_cls, schedule, fault):
    pcm = hamming74_pcm()
    units = _units(pcm, schedule)
    order = list(range(units - 1)) + {"short": [], "duplicate": [0], "out of range": [units]}[fault]
    with pytest.raises(RuntimeError, match="layers"):
        decoder_cls(problem=pcm, channel_probs=[0.05] * 7, max_iterations=10, schedule=schedule,
                    check_update=ldpc.BpCheckUpdate.MinSum, layers=[[i] for i in order])


@pytest.mark.parametrize("decoder_cls", BP_CLASSES + BP_OSD_CLASSES)
@pytest.mark.parametrize("schedule", [ldpc.BpSchedule.Flooding, ldpc.BpSchedule.SingleScanFlooding])
def test_a_parallel_schedule_has_no_order(decoder_cls, schedule):
    options = dict(problem=hamming74_pcm(), channel_probs=[0.05] * 7, max_iterations=20, schedule=schedule,
                   check_update=ldpc.BpCheckUpdate.MinSum)
    assert decoder_cls(**options).serial_schedule_order is None
    with pytest.raises(ValueError, match=f"schedule={schedule.name} has none"):
        decoder_cls(**options, layers=[[i] for i in [2, 0, 1]])
