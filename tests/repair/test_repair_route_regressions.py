"""OSD-0 and LSD-0, and the pipelines and ensembles that repair through them, keep no state between shots.

A solver reuses its working rows, clusters and lists from one shot to the next, and a threaded batch runs on worker
clones. Every test here decodes the same inputs twice, or through two routes, and requires the same bytes, so a shot
that inherits something from the one before it shows as a disagreement.

The matrices leave each solver real choices: rows of high degree for LSD, where the degree of a row sets the first
boundary of its cluster, and for OSD rows of weight zero (an unreachable defect) and columns no row touches (never a
pivot).
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _circuits import surface_sample
from _helpers import EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, uniform_llrs, weighted_syndromes

SEED = 20260817
SOLVERS = {"lsd": ldpc.LsdDecoder, "osd": ldpc.OsdDecoder}
_PRECISIONS = pytest.mark.parametrize("precision", ["f32", "f64"])
_SOLVERS = pytest.mark.parametrize("solver", list(SOLVERS))


def _pcm(solver: str, checks: int, bits: int, weight: int, seed: int) -> np.ndarray:
    """A random matrix of the solver's kind (the module's docstring)."""
    rng = np.random.default_rng(seed)
    pcm = np.zeros((checks, bits), dtype=np.uint8)
    for check in range(checks):
        if solver == "osd" and check % 11 == 10:
            continue
        pcm[check, rng.choice(bits - 2 if solver == "osd" else bits, size=weight, replace=False)] = 1
    return pcm


@_PRECISIONS
@pytest.mark.parametrize("solver, options", [("osd", {})] + [
    ("lsd", dict(bits_per_step=step, _candidate_tie_shift=shift)) for step in (1, 2, 5) for shift in (0, 3, -1)])
def test_a_solver_answers_a_shot_whatever_came_before(precision, solver, options):
    """The second and third pass follow other shots, and in the third a zero syndrome, which eliminates nothing and
    seeds no cluster, stands before every shot."""
    pcm = _pcm("osd", 48, 90, 6, SEED) if solver == "osd" else _pcm("lsd", 24, 40, 9, SEED)
    syndromes, _ = weighted_syndromes(pcm, shots=16, weight=3, seed=SEED + 1)
    llrs = uniform_llrs(pcm.shape[1], 16, np.float32 if precision == "f32" else np.float64, SEED + 2)
    decoder = SOLVERS[solver](pcm, precision=precision, **options)

    def solve(shot):
        correction = np.asarray(decoder.decode(syndromes[shot], llrs=llrs[shot]), dtype=np.uint8)
        return correction.tolist(), decoder.converged

    first = [solve(shot) for shot in range(16)]
    for (correction, converged), syndrome in zip(first, syndromes):
        assert converged and np.array_equal(pcm @ np.array(correction, dtype=np.uint8) & 1, syndrome)
    assert [solve(shot) for shot in reversed(range(16))] == first[::-1]
    for shot in range(16):
        assert not np.any(decoder.decode(np.zeros(len(pcm), dtype=np.uint8), llrs=llrs[shot])) and decoder.converged
        assert solve(shot) == first[shot]


@_PRECISIONS
@pytest.mark.parametrize("solver, options", [("osd", {}), ("lsd", dict(bits_per_step=1)), ("lsd", dict(bits_per_step=3))])
def test_batches_and_thread_counts_do_not_change_the_correction(precision, solver, options):
    """One shot at a time, batches on one, two and four workers, and a batch after an empty one agree."""
    pcm = _pcm("osd", 44, 84, 6, SEED + 6) if solver == "osd" else _pcm("lsd", 20, 36, 8, SEED + 3)
    syndromes, _ = weighted_syndromes(pcm, shots=32, weight=3, seed=SEED + 7)
    decoder = SOLVERS[solver](pcm, precision=precision, channel_probs=np.full(pcm.shape[1], 0.05), **options)
    single = np.asarray([decoder.decode(syndrome) for syndrome in syndromes], dtype=np.uint8)
    assert np.array_equal(single @ pcm.T & 1, syndromes)
    for threads in (1, 4, 2):
        assert np.array_equal(decoder.batch_decode(syndromes, num_threads=threads), single)
        assert len(decoder.batch_decode(np.zeros((0, len(pcm)), dtype=np.uint8), num_threads=threads)) == 0
    assert np.array_equal(decoder.batch_decode(syndromes, num_threads=2), single)


@_PRECISIONS
@pytest.mark.parametrize("decoder_class", [ldpc.BpDecoder, ldpc.BpLsdDecoder, ldpc.BpOsdDecoder])
@pytest.mark.parametrize("options", [{}, dict(max_iterations=0)] + [
    dict(schedule="SingleScanFlooding", check_update=rule) for rule in ("MinSum", "ProductSum", "ProductSumProbabilityRatios")],
    ids=["default", "no-iterations", "min-sum", "product-sum", "ratios"])
@pytest.mark.parametrize("odd_prior", [2.0, 0.0, -2.0], ids=["positive", "zero", "negative"])
def test_a_shot_without_detections_answers_the_same_among_others(precision, decoder_class, options, odd_prior):
    """Its observables are those of its correction, also where a negative prior flips a bit that no check sees, and a
    decoder that has just worked on other shots publishes what a new one does."""
    pcm = np.hstack([_pcm("lsd", 20, 36, 8, SEED + 30), np.zeros((20, 1), np.uint8)])
    logicals = np.zeros((2, 37), np.uint8)
    logicals[0, ::3] = logicals[1, 36] = 1
    syndromes, _ = weighted_syndromes(pcm[:, :36], shots=6, weight=2, seed=SEED + 31)
    syndromes[1::2] = 0
    build = lambda: decoder_class(pcm, channel_llrs=[2.5] * 36 + [odd_prior], precision=precision,  # noqa: E731
                                  logical_observables=logicals, **options)
    used = build()
    rows = used.batch_decode(syndromes, num_threads=1)
    corrections = used.batch_decode_correction(syndromes, num_threads=1)
    np.testing.assert_array_equal(rows, corrections @ logicals.T % 2)
    for shot, syndrome in enumerate(syndromes):
        new = build()
        for decoder in (used, new):
            np.testing.assert_array_equal(decoder.decode(syndrome), rows[shot])
        assert used.converged is new.converged
        np.testing.assert_array_equal(used.log_prob_ratios, new.log_prob_ratios)
        np.testing.assert_array_equal(used.decode_correction(syndrome), corrections[shot])
    if odd_prior < 0 and (options != dict(max_iterations=0) or decoder_class is ldpc.BpDecoder):
        assert rows[1::2, 1].all()  # the zero shots flip an observable, unless a repair answers them


@_PRECISIONS
@_SOLVERS
def test_a_batch_reads_each_shots_llrs_in_every_form(precision, solver):
    """LLRs of either width, integers, lists and objects, by rows, by columns or with a stride, each give the shot's own
    solve, for bit-packed shots too, on workers that stay with the decoder. A value that is not finite refuses the call
    wherever it stands."""
    pcm = _pcm(solver, 30, 64, 5 if solver == "osd" else 9, SEED + 20)
    syndromes, _ = weighted_syndromes(pcm, shots=12, weight=3, seed=SEED + 21)
    llrs = np.random.default_rng(SEED + 22).integers(-3, 9, (12, 64)).astype(np.float32 if precision == "f32" else np.float64)
    build = dict(precision=precision, logical_observables=np.eye(3, 64, dtype=np.uint8))
    decoder, plain = SOLVERS[solver](pcm, **build), SOLVERS[solver](pcm, channel_probs=0.1, **build)
    expected = np.array([decoder.decode_correction(syndrome, llrs=row) for syndrome, row in zip(syndromes, llrs)])
    assert not np.array_equal(expected, plain.batch_decode_correction(syndromes, num_threads=2))
    wide = np.full((24, 128), np.nan)
    wide[::2, ::2] = llrs
    shifted = np.frombuffer(b"\0" + llrs.tobytes(), np.uint8)[1:].view(llrs.dtype).reshape(llrs.shape)  # not aligned
    forms = [llrs, llrs.astype(np.float32), llrs.astype(np.float64), np.asfortranarray(llrs), wide[::2, ::2], shifted,
             llrs.astype(np.int64), llrs.astype(np.float16), llrs.astype(object), llrs.tolist(), llrs.astype(llrs.dtype.newbyteorder())]
    for form in forms:
        for threads in (1, 2):
            rows, details = decoder.batch_decode_correction(syndromes, llrs=form, num_threads=threads, details=True)
            np.testing.assert_array_equal(rows, expected)
            np.testing.assert_array_equal(details.converged, np.all(expected @ pcm.T % 2 == syndromes, axis=1))
        np.testing.assert_array_equal(decoder.batch_decode(syndromes, llrs=form, num_threads=2), expected[:, :3])
    assert decoder._batch_worker_pool_size == plain._batch_worker_pool_size
    packed = decoder.batch_decode(np.packbits(syndromes, axis=1, bitorder="little"), llrs=llrs, bit_packed=True)
    np.testing.assert_array_equal(packed, np.packbits(expected[:, :3], axis=1, bitorder="little"))
    for shot, bit, value in ((0, 0, np.nan), (5, 31, np.inf), (11, 63, -np.inf)):
        bad = llrs.copy()
        bad[shot, bit] = value
        with pytest.raises(RuntimeError, match="finite"):
            decoder.batch_decode(syndromes, llrs=bad)
        with pytest.raises(RuntimeError, match="finite"):
            decoder.decode(syndromes[shot], llrs=bad[shot])
    with pytest.raises(RuntimeError, match="^llrs must be "):
        decoder.batch_decode(syndromes, llrs=llrs.astype(str))


@_PRECISIONS
@_SOLVERS
def test_interleaving_logical_and_physical_solves_is_stable(precision, solver):
    """The correction is expanded to bytes for the physical output only, and both outputs clear what the last shot
    left, so alternating them on one decoder changes neither."""
    pcm = _pcm(solver, 30, 64, 5 if solver == "osd" else 9, SEED + 12)
    logicals = np.zeros((2, 64), dtype=np.uint8)
    logicals[0, ::4] = logicals[1, 1::3] = 1
    syndromes, _ = weighted_syndromes(pcm, shots=10, weight=3, seed=SEED + 13)
    llrs = uniform_llrs(64, 10, np.float32 if precision == "f32" else np.float64, SEED + 14)
    decoder = SOLVERS[solver](pcm, precision=precision, logical_observables=logicals)
    physical = [np.asarray(decoder.decode_correction(s, llrs=l), dtype=np.uint8) for s, l in zip(syndromes, llrs)]
    logical = [np.asarray(decoder.decode(s, llrs=l), dtype=np.uint8) for s, l in zip(syndromes, llrs)]
    for syndrome, soft, correction, row in zip(syndromes, llrs, physical, logical):
        assert np.array_equal(decoder.decode(syndrome, llrs=soft), row)
        assert np.array_equal(decoder.decode_correction(syndrome, llrs=soft), correction)
        assert np.array_equal(correction @ logicals.T & 1, row)


@pytest.mark.parametrize("decoder_class, options, threads", [
    (ldpc.BpLsdDecoder, {}, 2), (ldpc.BpOsdDecoder, {}, 2),
    (EnsembleBpLsdDecoder, dict(bits_per_step=1), 4), (EnsembleBpLsdDecoder, dict(bits_per_step=4), 4),
    (EnsembleBpOsdDecoder, {}, 4)], ids=["bp-lsd", "bp-osd", "ensemble-lsd-1", "ensemble-lsd-4", "ensemble-osd"])
def test_a_repair_stage_is_stable_across_repeats(decoder_class, options, threads):
    """A reused decoder repairs the same failed shots the same way at another thread count. One iteration leaves
    nearly every shot of the ensembles to the repair stage."""
    ensemble = threads == 4
    matrices, detectors, _ = surface_sample(distance=5, shots=64, seed=13 if ensemble else 11)
    if ensemble:
        options = dict(options, ensemble_size=2, correction_limit=1, max_iterations=1, collect_statistics=True)
    else:
        options = dict(options, max_iterations=3)
    decoder = decoder_class(matrices.check_matrix, channel_probs=matrices.channel_probs, **options)
    first, first_details = decoder.batch_decode(detectors, num_threads=1, details=True)
    if ensemble:
        assert (decoder.osd_invocations if decoder_class is EnsembleBpOsdDecoder else decoder.lsd_invocations) > 0
    else:
        assert decoder.last_batch_bp_failed_shots > 0
    second, second_details = decoder.batch_decode(detectors, num_threads=threads, details=True)
    assert np.array_equal(first, second)
    assert np.array_equal(first_details.iterations, second_details.iterations)
    assert np.array_equal(first @ matrices.check_matrix.T & 1, detectors)


@_SOLVERS
def test_a_defect_on_an_empty_row_stays_unsatisfiable(solver):
    """No bit reaches the check, so the solve ends with the syndrome unmet and says so, each time; a syndrome the
    matrix reaches is satisfied by the same decoder right after."""
    pcm = np.asarray([[1, 1, 0, 0], [0, 0, 0, 0], [0, 1, 1, 1]], dtype=np.uint8)
    decoder = SOLVERS[solver](pcm, precision="f64")
    llrs = [0.5, -0.25, 1.5, 0.75]
    for _repeat in range(3):
        assert np.shape(decoder.decode([0, 1, 0], llrs=llrs)) == (4,) and not decoder.converged
        good = np.asarray(decoder.decode([1, 0, 1], llrs=llrs), dtype=np.uint8)
        assert decoder.converged and (pcm @ good & 1).tolist() == [1, 0, 1]
