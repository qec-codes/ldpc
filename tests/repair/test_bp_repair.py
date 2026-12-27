"""BP followed by OSD-0 or LSD-0 answers as the BP decoder alone where BP succeeds, and elsewhere as the solver on the
reliabilities that ``llr_history`` names. A shot without a solution comes back with ``converged`` False. New priors on a
built decoder give what a decoder built on them gives.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

import ldpc
from _circuits import surface_sample
from _helpers import decoder_named, mixed_syndromes, ragged_matrix, SUPPORTED_BP_PAIRS, tied_priors

SOLVERS = {ldpc.BpOsdDecoder: (ldpc.OsdDecoder, "osd_invocations"), ldpc.BpLsdDecoder: (ldpc.LsdDecoder, "lsd_invocations")}
FLOATS, INTEGERS = ("f32", "f64"), ("i16", "i8")
_PIPELINES = pytest.mark.parametrize("pipeline_class", SOLVERS)

#: Rows of up to twelve bits, one of them empty, two equal columns, a bit that no check sees, and priors with ties, zeros
#: and negative ones.
PCM = ragged_matrix([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 5, 6, 7, 4], 48, 32)
PCM[:, 32], PCM[:, 47] = PCM[:, 8], 0
PRIORS = tied_priors(48, 32) + np.linspace(0.0, 0.07, 48) * (np.arange(48) % 3 == 0)
LOGICALS = (np.random.default_rng(3).random((3, 48)) < 0.4).astype(np.uint8)
SYNDROMES = mixed_syndromes(PCM, 96, seed=32)
TRANSFORMS = (dict(_min_sum_offset=0.25), dict(min_sum_normalization=0.7), dict(_min_sum_clamp=2.0),
              dict(_min_sum_offset=0.125, min_sum_normalization=0.8, _min_sum_clamp=3.0))

#: The widest vectors of this machine, none, and AVX2 on a machine with AVX-512, as each has kernels of its own; built on
#: these priors or given them later; and with memory for one worker's solver alone, an option of the floating formats.
ROUTES = [dict(backend="auto"), dict(backend="auto", updated=True), dict(backend="scalar", updated=True),
          dict(backend="auto", updated=True, repair_memory=1)]
ROUTES += [dict(backend="avx2")] * (ldpc.simd_backend() == "avx512")


@_PIPELINES
@pytest.mark.parametrize("precision, schedule, check_update", [
    (precision, *pair) for precision in FLOATS + INTEGERS for pair in SUPPORTED_BP_PAIRS
    if precision in FLOATS or pair[1] == ldpc.BpCheckUpdate.MinSum])
def test_a_pipeline_is_bp_and_then_its_solver(pipeline_class, precision, schedule, check_update):
    """BP stopped after each round gives the reference: the last posterior, and each bit's lowest of all rounds. Without a
    round the solver reads the priors. The integer formats give back what rounding took from the priors."""
    integer, min_sum = precision in INTEGERS, check_update == ldpc.BpCheckUpdate.MinSum
    solver_class, solves = SOLVERS[pipeline_class]
    solver = solver_class(PCM, precision="f64" if integer else precision)
    transforms = [options for options in TRANSFORMS if min_sum and not (integer and "_min_sum_clamp" in options)]
    histories = ("final",) if check_update == ldpc.BpCheckUpdate.ProductSumProbabilityRatios else ("final", "round_minimum")
    seen = set()
    for rounds, transform in ((0, {}), (3, {}), *((3, options) for options in transforms)):
        options = dict(precision=precision, schedule=schedule, check_update=check_update, **transform)
        if integer:
            options.update(fractional_bits={"i16": 5, "i8": 2}[precision])
        stopped = [ldpc.BpDecoder(PCM, channel_llrs=PRIORS, backend="scalar", max_iterations=count, **options)
                   for count in range(min(rounds, 1), rounds + 1)]
        lost = PRIORS - np.asarray(stopped[0]._quantised_priors) / 2.0 ** stopped[0].fractional_bits if integer else 0.0
        for history in histories:
            expected, last, shots = [], [], []
            for syndrome in SYNDROMES:
                rows = [bp.decode(syndrome) for bp in stopped]
                posteriors, solved = [bp.log_prob_ratios for bp in stopped], stopped[-1].converged
                llrs = lost + (posteriors[-1] if history == "final" else np.min(posteriors, axis=0))
                if not rounds:
                    np.testing.assert_allclose(llrs, PRIORS, rtol=5e-6)
                row = rows[-1] if solved else solver.decode(syndrome, llrs=llrs)
                shots.append((solved, not solved, stopped[-1].iter, np.array_equal(row @ PCM.T % 2, syndrome)))
                expected.append(row)
                last.append(posteriors[-1])
            expected, (solved, repaired, iterations, satisfied) = np.array(expected), np.array(shots).T
            failed = np.count_nonzero(repaired)
            assert np.count_nonzero(satisfied) < len(SYNDROMES) and (0 < failed < len(SYNDROMES) or not rounds)
            seen.add((rounds, expected.tobytes()))
            for route in ROUTES:
                if integer and "repair_memory" in route:
                    continue
                build = dict(route, max_iterations=rounds, llr_history=history, logical_observables=LOGICALS, **options)
                updated = build.pop("updated", False)
                pipeline = pipeline_class(PCM, channel_llrs=PRIORS[::-1] if updated else PRIORS, **build)
                if updated:  # after calls that leave the first priors with every worker
                    pipeline.batch_decode(SYNDROMES, num_threads=2)
                    pipeline.decode(SYNDROMES[0])
                    pipeline.update_llrs(PRIORS)
                assert pipeline.log_prob_ratios.size == 0
                singles = [(pipeline.decode_correction(syndrome), pipeline.log_prob_ratios, pipeline.bp_converged,
                            getattr(pipeline, solves), pipeline.iter, pipeline.converged) for syndrome in SYNDROMES]
                for got, want in zip(zip(*singles), (expected, last, solved, repaired, iterations, satisfied), strict=True):
                    np.testing.assert_array_equal(got, want)
                for threads in (1, 2):
                    rows, details = pipeline.batch_decode_correction(SYNDROMES, num_threads=threads, details=True)
                    np.testing.assert_array_equal(rows, expected)
                    np.testing.assert_array_equal(details.converged, satisfied)
                    np.testing.assert_array_equal(details.iterations, iterations)
                    assert pipeline.last_batch_bp_failed_shots == getattr(pipeline, solves) == failed
                    assert pipeline.log_prob_ratios.size == 0  # which are those of the last single shot
                    np.testing.assert_array_equal(pipeline.batch_decode(SYNDROMES, num_threads=threads),
                                                  expected @ LOGICALS.T % 2)
                    assert len(pipeline.batch_decode(SYNDROMES[:0], num_threads=threads)) == 0
                    assert pipeline.last_batch_bp_failed_shots == getattr(pipeline, solves) == 0
                assert "repair_memory" not in route or pipeline._batch_worker_pool_size == 0
    assert len(seen) == 1 + (1 + len(transforms)) * len(histories), "an option decides no shot of this problem"


@_PIPELINES
def test_a_repair_fails_less_often_than_bp(pipeline_class):
    matrices, syndromes, observed = surface_sample(distance=3, shots=2048, seed=5, p=0.03)
    failures = [np.count_nonzero((decoder_class(
        matrices.check_matrix, channel_probs=matrices.channel_probs, max_iterations=4,
        logical_observables=matrices.logical_observables).batch_decode(syndromes) != observed).any(axis=1))
        for decoder_class in (ldpc.BpDecoder, pipeline_class)]
    assert failures[1] < failures[0]


@pytest.mark.parametrize("name", ["BpDecoder", "BpOsdDecoder", "BpLsdDecoder"])
@pytest.mark.parametrize("option, sentence, precisions, refused, accepted", [
    ("_min_sum_offset", "min_sum_offset must be finite and non-negative", FLOATS + INTEGERS, (-1.0, np.nan, np.inf), 0.5),
    ("min_sum_normalization", "min_sum_normalization must be finite and positive", FLOATS, (0.0, -0.5, np.nan, np.inf), 0.8),
    ("min_sum_normalization", "min_sum_normalization must be in (0, 1]", INTEGERS, (0.0, -0.5, np.nan, np.inf), 0.8),
    ("_min_sum_clamp", "min_sum_clamp must be finite and non-negative", FLOATS, (-0.25, np.nan), 8.0),
    ("_syndrome_check_interval", "syndrome_check_interval must be at least 1", INTEGERS, (0,), 2),
    ("max_iterations", "max_iterations must be non-negative", FLOATS + INTEGERS, (-1,), 0)])
def test_a_number_outside_its_range_is_refused_in_one_sentence(name, option, sentence, precisions, refused, accepted):
    for precision in precisions:
        for value in refused:
            with pytest.raises(RuntimeError) as error:
                decoder_named(name)(PCM, channel_probs=0.05, precision=precision, **{option: value})
            assert str(error.value) == sentence
        decoder_named(name)(PCM, channel_probs=0.05, precision=precision, **{option: accepted})


@_PIPELINES
@pytest.mark.parametrize("precision", FLOATS + INTEGERS)
def test_a_refused_call_changes_no_answer(pipeline_class, precision):
    decoder = pipeline_class(PCM, precision=precision, channel_llrs=PRIORS)
    rows = decoder.batch_decode(SYNDROMES)
    decoder.decode(SYNDROMES[5])
    posterior = decoder.log_prob_ratios
    for refused in (np.full(47, 0.1), np.r_[np.full(47, 0.1), np.nan]):
        with pytest.raises(ValueError):
            decoder.update_channel_probs(refused)
        np.testing.assert_array_equal(decoder.log_prob_ratios, posterior)
    with pytest.raises(ValueError, match="syndrome entries must be binary"):
        decoder.decode([2] * len(PCM))
    assert decoder.log_prob_ratios.size == getattr(decoder, SOLVERS[pipeline_class][1]) == 0
    np.testing.assert_array_equal(decoder.batch_decode(SYNDROMES), rows)


@_PIPELINES
@pytest.mark.parametrize("precision", ("f32", "i16"))
def test_a_call_beside_an_update_reads_the_priors_of_one_update(pipeline_class, precision):
    decoder, syndrome = pipeline_class(PCM, precision=precision, channel_llrs=PRIORS), SYNDROMES[5]
    before, after = (tuple(pipeline_class(PCM, precision=precision, channel_llrs=priors).decode(syndrome))
                     for priors in (PRIORS, PRIORS[::-1]))
    assert before != after
    seen, started, updated = [], threading.Event(), threading.Event()

    def decode():
        while not updated.is_set():
            seen.append(tuple(decoder.decode(syndrome)))
            started.set()
        seen.append(tuple(decoder.decode(syndrome)))

    worker = threading.Thread(target=decode, daemon=True)
    worker.start()
    assert started.wait(60)
    for turn in range(100):
        decoder.update_llrs(PRIORS if turn % 2 else PRIORS[::-1])
    decoder.update_llrs(PRIORS[::-1])
    updated.set()
    worker.join(60)
    assert not worker.is_alive() and set(seen) <= {before, after} and (seen[0], seen[-1]) == (before, after)
