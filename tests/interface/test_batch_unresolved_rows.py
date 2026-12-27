"""A batch returns the row of every shot and says which rows are proved; no Python batch raises for a shot without a solution.

``details.converged`` is 1 exactly where the returned correction satisfies the syndrome, whether BP, a member or the repair
found it. The C++ batches raise, and their programs in ``tests/cpp`` hold that.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _circuits import circuit, sample_detectors
from _helpers import decoder_named, dense_pcm

#: Row 2 is row 0 plus row 1 and row 3 has no column, so a syndrome with a solution has s2 = s0 + s1 and s3 = 0.
H = np.array([[1, 1, 0, 0, 1], [0, 1, 1, 1, 0], [1, 0, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=np.uint8)
PRIORS = [0.1, 0.05, 0.08, 0.2, 0.12]
OBSERVABLES = np.array([[1, 0, 1, 0, 0], [0, 0, 0, 1, 1]], dtype=np.uint8)
SYNDROMES = np.random.default_rng(7).permutation(np.repeat(np.unpackbits(
    np.arange(16, dtype=np.uint8)[:, None], axis=1, count=4, bitorder="little"), 3, axis=0))
SOLVABLE = (SYNDROMES[:, 2] == SYNDROMES[:, 0] ^ SYNDROMES[:, 1]) & (SYNDROMES[:, 3] == 0)
PACKED = np.packbits(SYNDROMES, axis=1, bitorder="little")

_BP = dict(max_iterations=3)
#: The routes with a repair, by name: the class and its keywords.
REPAIRS = {
    **{f"{name} {precision}": (name, dict(_BP, precision=precision))
       for name in ("BpOsdDecoder", "BpLsdDecoder") for precision in ("f32", "f64", "i16", "i8")},
    **{f"{name} {precision}": (name, dict(precision=precision))
       for name in ("OsdDecoder", "LsdDecoder") for precision in ("f32", "f64")},
    **{f"Vibe {repair}, {size}": ("Vibe", dict(_BP, repair=repair, ensemble_size=size)) for repair in ("lsd", "osd") for size in (1, 2)}}


def _proved(rows, syndromes=SYNDROMES, matrix=H) -> np.ndarray:
    return (np.asarray(rows, np.int64) @ matrix.T % 2 == syndromes).all(axis=1)


@pytest.mark.parametrize("route", REPAIRS)
def test_a_repair_proves_every_shot_that_has_a_solution_and_returns_the_others_unproved(route: str) -> None:
    name, keywords = REPAIRS[route]
    plain, observed = (decoder_named(name)(H, channel_probs=PRIORS, **keywords, **given)
                       for given in ({}, {"logical_observables": OBSERVABLES}))
    singles, flags = zip(*((plain.decode(row), plain.converged) for row in SYNDROMES))
    np.testing.assert_array_equal(flags, SOLVABLE)
    np.testing.assert_array_equal(_proved(singles), SOLVABLE)
    predictions = np.array(singles) @ OBSERVABLES.T % 2
    for threads in (1, 3):
        for decoder, entry, want in ((plain, "batch_decode", singles), (plain, "batch_decode_correction", singles),
                                     (observed, "batch_decode_correction", singles), (observed, "batch_decode", predictions)):
            np.testing.assert_array_equal(getattr(decoder, entry)(SYNDROMES, num_threads=threads), want)
            rows, details = getattr(decoder, entry)(SYNDROMES, num_threads=threads, details=True)
            np.testing.assert_array_equal(rows, want)
            np.testing.assert_array_equal(details.converged, SOLVABLE)
            if entry == "batch_decode":
                rows, details = decoder.batch_decode(PACKED, num_threads=threads, details=True, bit_packed=True)
                np.testing.assert_array_equal(rows, np.packbits(want, axis=1, bitorder="little"))
                np.testing.assert_array_equal(details.converged, SOLVABLE)


@pytest.mark.parametrize("precision", ["f32", "f64", "i16", "i8"])
def test_without_a_repair_the_flag_is_the_verdict_of_bp(precision: str) -> None:
    """Also with no iteration, where only an empty syndrome is proved."""
    dem = circuit("superdense_uniform_d3_p3e-3").detector_error_model()
    matrices, shots = ldpc.dem.compile_dem(dem), sample_detectors(dem, 200, seed=3)
    for budget in (3, 0):
        decoder = ldpc.BpDecoder(matrices.check_matrix, channel_probs=matrices.channel_probs, max_iterations=budget,
                                 precision=precision)
        rows, details = decoder.batch_decode(shots, num_threads=2, details=True)
        proved = _proved(rows, shots, dense_pcm(matrices.check_matrix)) if budget else ~shots.any(axis=1)
        np.testing.assert_array_equal(details.converged, proved)
        assert proved.any() and not proved.all() and (budget or not details.iterations.any())


_CUDA = "cuda" in ldpc._decoder_support_matrix()["BpDecoder"]


@pytest.mark.skipif(not _CUDA, reason="optional CUDA build is disabled")
@pytest.mark.parametrize("cls", ["BpOsdDecoder", "BpLsdDecoder", "Vibe"])
def test_a_cuda_repair_batch_returns_unsatisfied_rows_with_their_flag(cls):
    """The CUDA lanes keep the contract: every row returned, ``details.converged`` each row's proof, 0 exactly where
    nothing satisfies, on the physical, logical and packed calls."""
    keywords = dict(channel_probs=PRIORS, max_iterations=3, backend="cuda")
    if cls == "Vibe":
        keywords.update(ensemble_size=2)
    make = lambda **extra: getattr(ldpc, cls)(H, **keywords, **extra)
    rows, details = make().batch_decode_correction(SYNDROMES, details=True)
    np.testing.assert_array_equal(_proved(rows), SOLVABLE)
    np.testing.assert_array_equal(details.converged, SOLVABLE)
    logical = make(logical_observables=OBSERVABLES)
    observed, details = logical.batch_decode(SYNDROMES, details=True)
    np.testing.assert_array_equal(details.converged, SOLVABLE)
    packed, flags = logical.batch_decode(PACKED, details=True, bit_packed=True)
    np.testing.assert_array_equal(packed, np.packbits(observed, axis=1, bitorder="little"))
    np.testing.assert_array_equal(flags.converged, SOLVABLE)


@pytest.mark.skipif(not _CUDA, reason="optional CUDA build is disabled")
def test_a_cuda_ensemble_that_stops_at_the_first_arrival_proves_each_row_it_returns():
    """A repeated call may return another member's correction, so each call is held to itself. With the first two checks as
    observables every proved correction predicts the first two syndrome bits, whichever it is."""
    keywords = dict(channel_probs=PRIORS, max_iterations=3, backend="cuda", ensemble_size=2, member_cutoff="arrival")
    decoders = [ldpc.Vibe(H, **keywords), ldpc.Vibe(H, **keywords, logical_observables=OBSERVABLES)]
    checks = ldpc.Vibe(H, **keywords, logical_observables=H[:2])
    for _ in range(3):
        for decoder in decoders:
            rows, details = decoder.batch_decode_correction(SYNDROMES, details=True)
            assert rows.shape == (len(SYNDROMES), H.shape[1])
            np.testing.assert_array_equal(_proved(rows), SOLVABLE)
            np.testing.assert_array_equal(details.converged, SOLVABLE)
        observed, details = checks.batch_decode(SYNDROMES, details=True)
        np.testing.assert_array_equal(observed[SOLVABLE], SYNDROMES[SOLVABLE, :2])
        np.testing.assert_array_equal(details.converged, SOLVABLE)
        output = checks.batch_decode(PACKED, bit_packed=True)
        np.testing.assert_array_equal(np.unpackbits(output, axis=1, count=2, bitorder="little")[SOLVABLE], SYNDROMES[SOLVABLE, :2])
        assert not (output & 0xFC).any()  # the unused bits of the last byte
