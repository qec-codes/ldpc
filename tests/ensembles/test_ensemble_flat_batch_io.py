"""What a caller of ``batch_decode`` passes and gets: the forms of the syndromes, bit-packed rows, the arrays that come back,
the refusals and the counters of the last call.

``test_ensemble_routes.py`` holds the rows of every route, bit-packed ones too, and ``tests/cpp/ensemble_flat_batch_io.cpp``
counts the allocations.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _helpers import (
    ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, fixed_degree_matrix,
    force_or_skip,
    packed_logical, random_bit_rows, random_case, sampled_syndromes, simd_backend_at_width)

FORCE = native.SerialEnsembleSimdMode.Force
SHIPPED_CHUNKS = native.SerialEnsembleChunkByteBudget.Default
every_class = pytest.mark.parametrize("cls", (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder),
                                      ids=("bare", "lsd", "osd"))
every_size = pytest.mark.parametrize("members", (1, 3))


def _problem(checks=12):
    matrix, priors = random_case(20260818, checks, 2 * checks + 4)
    return matrix, dict(channel_probs=priors, seed=4, max_iterations=3), sampled_syndromes(matrix, 24, rate=0.2, seed=5)


@every_class
@every_size
@pytest.mark.parametrize("precision", ("f32", "f64"))
def test_every_form_of_the_syndromes_decodes_as_the_shots_one_by_one(cls, members, precision):
    matrix, options, syndromes = _problem()
    decoder = cls(matrix, **options, precision=precision, ensemble_size=members, logical_observables=random_bit_rows(matrix))
    flips, corrections, rounds, proved = [], [], [], []
    for row in syndromes:
        flips.append(np.array(decoder.decode(row)))
        corrections.append(np.array(decoder.decode_correction(row)))
        rounds.append(decoder.iter)
        proved.append(decoder.converged)
    assert len(set(map(bytes, corrections))) > 5 and 0 < max(rounds)
    for form in (syndromes, syndromes.astype(bool), syndromes.astype(np.int64), np.asfortranarray(syndromes),
                 np.repeat(syndromes, 2, axis=1)[:, ::2], syndromes.tolist()):
        for entry, expected in ((decoder.batch_decode, flips), (decoder.batch_decode_correction, corrections)):
            rows, details = entry(form, num_threads=1, details=True)
            np.testing.assert_array_equal(rows, expected)
            np.testing.assert_array_equal(entry(form, num_threads=1), expected)
            assert rows.dtype == np.uint8 and rows.flags.c_contiguous
            np.testing.assert_array_equal(abs(details.iterations), rounds)
            np.testing.assert_array_equal(details.converged, proved)


@every_class
@every_size
@pytest.mark.parametrize("checks", (7, 12, 37, 64, 129))
def test_bit_packed_rows_decode_as_plain_ones(cls, members, checks):
    """What stands above the last check in a byte is not read, nor what stands between two rows of a wider array."""
    matrix, options, syndromes = _problem(checks)
    decoder = cls(matrix, **options, ensemble_size=members, logical_observables=random_bit_rows(matrix, rows=9))
    expected = np.packbits(decoder.batch_decode(syndromes, num_threads=1), axis=1, bitorder="little")
    wide = np.full((len(syndromes), (checks + 7) // 8 + 3), 0xA5, dtype=np.uint8)
    packed = wide[:, :-3]
    packed[:] = np.packbits(syndromes, axis=1, bitorder="little")
    if checks % 8:
        packed[:, -1] |= 0xFF << checks % 8 & 0xFF
    before = wide.copy()
    for block in (packed, np.ascontiguousarray(packed)):
        rows = packed_logical(decoder, block, num_threads=2)
        assert rows.dtype == np.uint8
        np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(wide, before)
    assert packed_logical(decoder, packed[:0], num_threads=1).shape == (0, 2)
    for refused, words in ((np.zeros((4, packed.shape[1] + 1), dtype=np.uint8), "bytes? a shot, not"),
                           (packed.astype(np.int16), "two-dimensional uint8 array")):
        with pytest.raises(ValueError, match=words):
            packed_logical(decoder, refused, num_threads=1)


def test_tiles_read_the_bits_where_they_lie():
    """The counter is the only sign of it, over several chunks."""
    matrix, options, syndromes = _problem()
    decoder = force_or_skip(EnsembleBpDecoder, problem=matrix, **options, ensemble_size=4, collect_statistics=True,
                            logical_observables=random_bit_rows(matrix), _chunk_byte_budget=SHIPPED_CHUNKS)
    many = np.tile(syndromes, (100, 1))
    expected = np.packbits(decoder.batch_decode(many, num_threads=2), axis=1, bitorder="little")
    plain = decoder.counters
    np.testing.assert_array_equal(packed_logical(decoder, np.packbits(many, axis=1, bitorder="little"), num_threads=2),
                                  expected)
    packed = decoder.counters
    assert packed["packed_syndrome_chunks"] == packed["executed_chunks"] == plain["executed_chunks"] > 1
    assert plain["packed_syndrome_chunks"] == 0


@every_class
@every_size
def test_each_call_returns_arrays_of_its_own(cls, members):
    """Also a call without a shot, whose arrays keep the width, and the input stays as it is."""
    matrix, options, syndromes = _problem()
    decoder, given = cls(matrix, **options, ensemble_size=members), syndromes.copy()
    first, details = decoder.batch_decode(syndromes, num_threads=1, details=True)
    kept = first.copy(), details.iterations.copy()
    empty, none = decoder.batch_decode(syndromes[:0], num_threads=1, details=True)
    assert (empty.shape, empty.dtype, none.iterations.shape) == ((0, matrix.shape[1]), np.uint8, (0,))
    second = decoder.batch_decode(syndromes[::-1].copy(), num_threads=1)
    assert not np.shares_memory(first, second) and not np.shares_memory(first, syndromes)
    np.testing.assert_array_equal(second, kept[0][::-1])
    second[:] = 7
    np.testing.assert_array_equal(first, kept[0])
    np.testing.assert_array_equal(details.iterations, kept[1])
    np.testing.assert_array_equal(syndromes, given)


@every_class
@every_size
def test_a_refused_batch_leaves_the_decoder_as_it_was(cls, members):
    matrix, options, syndromes = _problem()
    decoder = cls(matrix, **options, ensemble_size=members)
    expected = decoder.batch_decode(syndromes, num_threads=1)
    ragged = syndromes[:4].tolist()
    ragged[0] = ragged[0][:-1]
    later = syndromes[:4].astype(np.int64)
    later[3, 1] = 256  # zero as a byte
    for refused, words in ((np.zeros((4, 13), np.uint8), "width does not match check_count"),
                           (np.zeros((0, 13), np.uint8), "width does not match check_count"),
                           (np.zeros(12, np.uint8), "two-dimensional"), (np.zeros((4, 12)), "integer or boolean dtype"),
                           (later, "must be binary"), (np.full((4, 12), 3, np.uint8), "must be binary"),
                           (ragged, "two-dimensional")):
        with pytest.raises(ValueError, match=words):
            decoder.batch_decode(refused, num_threads=1)
        np.testing.assert_array_equal(decoder.batch_decode(syndromes, num_threads=1), expected)
    with pytest.raises(ValueError, match="must be binary"):
        decoder.decode([2] + [0] * 11)


def test_the_counters_are_those_of_the_last_call():
    """One member runs no ensemble and has none."""
    names = ("zero_syndrome_fastpath_shots", "scalar_fallback_shots", "bp_success_shots", "all_members_failed_shots")
    axes = [native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits]
    for members, expected in ((1, (0, 0, 0, 0)), (2, (1, 1, 2, 0))):
        decoder = EnsembleBpDecoder(np.array([[1]], dtype=np.uint8), channel_probs=[0.1], axes=axes[:members],
                                    max_iterations=1,
                                    ensemble_size=members, collect_statistics=True)
        for shots, counted in ((2, expected), (2, expected), (0, (0, 0, 0, 0))):
            decoder.batch_decode(np.array([[0], [1]], dtype=np.uint8)[:shots], num_threads=1)
            assert tuple(decoder.counters[name] for name in names) == counted


@pytest.mark.parametrize("axis", native.SerialEnsembleAxis.__members__.values(), ids=lambda axis: axis.name)
@pytest.mark.parametrize("precision, chunks", (("i16", [512, 512, 76]), ("f32", [256, 256, 256, 256, 76])))
def test_the_shots_of_a_chunk_under_the_budget_of_64_mib(axis, precision, chunks):
    """One worker's chunk is thirty-two tiles, and an int16 tile holds twice the shots of a float32 one."""
    matrix = fixed_degree_matrix(24, 48, 5, 72)
    decoder = force_or_skip(EnsembleBpDecoder, problem=matrix, channel_llrs=[1.1] * 48, ensemble_size=2, axes=[axis],
                            seed=17,
                            max_iterations=5, collect_statistics=True, precision=precision,
                            _chunk_byte_budget=SHIPPED_CHUNKS)
    decoder.batch_decode(matrix.T[np.arange(1100) % 48], num_threads=1)
    if decoder.counters["selected_backend"] is native.SerialEnsembleBackend.Scalar:
        pytest.skip("a scalar cap runs the int16 store without tiles")
    assert list(decoder.counters["executed_chunk_shots"]) == chunks


def test_the_levers_name_the_width_that_a_call_may_widen():
    levers = ldpc._core.serial_ensemble_resolved_levers()
    assert set(levers) == {"selected_backend", "selected_vector_width", "avx2_compiled", "avx2_runtime", "avx512_compiled",
                           "avx512_runtime"}
    matrix, options, syndromes = _problem()
    decoder = force_or_skip(EnsembleBpDecoder, problem=matrix, **options, ensemble_size=4, collect_statistics=True)
    widths = []
    for shots in (8, 240):
        decoder.batch_decode(np.tile(syndromes, (10, 1))[:shots], num_threads=2)
        widths.append(decoder.counters["selected_vector_width"])
        assert decoder.counters["selected_backend"] == simd_backend_at_width(widths[-1])
    assert widths[0] == levers["selected_vector_width"] <= widths[1] and set(widths) <= {4, 8, 16}
    assert simd_backend_at_width(widths[0]) == levers["selected_backend"]
