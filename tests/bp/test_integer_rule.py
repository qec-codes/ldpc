"""``BpDecoder`` with integer messages against its rule, written here from the specification.

Messages and posteriors count steps of ``2 ** -fractional_bits``, at most 127 at ``'i8'`` and 32,767 at ``'i16'``. A check
sends each of its bits the least magnitude of the others, less the offset and times the factor, and a check of one bit sends
100. The new message replaces the last one in a single sum, which is cut to the format; an int8 posterior at an end stays.

``test_small_batch_routes.py`` holds the other schedules, sizes and thread counts to the scalar kernel, and
``tests/repair/test_bp_repair.py`` the pipelines with a repair.
"""
from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _circuits import surface_d5_sample
from _helpers import assert_int8_follows_float32, ragged_matrix

TOP = {"i8": 127, "i16": 32767}
#: What this process can be asked for.
BACKENDS = {"scalar": ("auto",), "avx512": ("scalar", "avx2", "avx512", "auto")}.get(
    ldpc.simd_backend(), ("scalar", ldpc.simd_backend(), "auto"))


def _steps(llrs, fraction, top):
    return np.clip(np.rint(np.ldexp(np.asarray(llrs, dtype=float), fraction)), -top, top).astype(int).tolist()


def _rule(rows, priors, syndrome, top, fraction, offset=0.0, factor=1.0, held=()):
    """The decisions of a shot, its rounds, at most twelve, and its proof. ``held`` are the ends at which a posterior stays."""
    (one, less), scale = _steps([100.0, offset], fraction, top), round(factor * 2**15)
    posterior, messages = list(priors), [[0] * len(columns) for columns in rows]
    for done in range(1, 13):
        for row, columns in enumerate(rows):
            incoming = [max(-top, min(top, posterior[bit] - old)) for bit, old in zip(columns, messages[row])]
            sizes = sorted(map(abs, incoming)) if len(columns) > 1 else [0, one]
            odd = (syndrome[row] + sum(value <= 0 for value in incoming)) % 2
            for edge, (bit, value) in enumerate(zip(columns, incoming)):
                size = sizes[1] if abs(value) == sizes[0] or len(columns) == 1 else sizes[0]
                message = (max(size - less, 0) * scale + 2**14) >> 15
                message = -message if odd != (value <= 0) else message
                if posterior[bit] not in held:
                    posterior[bit] = max(-top, min(top, posterior[bit] + message - messages[row][edge]))
                messages[row][edge] = message
        flips = [int(value <= 0) for value in posterior]
        if all(sum(flips[bit] for bit in columns) % 2 == seen for columns, seen in zip(rows, syndrome)):
            return flips, done, True
    return flips, done, False


def _problem(name):
    """The matrix, the channel LLRs and nonzero syndromes. ``ragged`` has rows of 0 to 280 bits, on both sides of each
    kernel's register; ``ends`` has priors past the ends of both formats, where a sum cut twice would go another way."""
    if name == "ends":
        columns = [[0, 6, 10, 12], [3, 8, 9], [2, 4, 7, 8, 10, 11, 12], [2, 6, 12], [7, 9, 11], [8, 11]]
        matrix = np.array([[bit in row for bit in range(13)] for row in columns], dtype=np.uint8)
        llrs = [100.0, 20000.0, 0.0, 100.0, 1e9, 1.0, 100.0, 1.0, 1e9, 1e9, 100.0, 1e9, -1.0]
        return matrix, llrs, np.array([[1, 0, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0], [0, 1, 1, 0, 1, 0]], np.uint8)
    rng = np.random.default_rng(29)
    matrix = ragged_matrix([0, 1, 2, 3, 5, 5, 7, 8, 9, 15, 16, 17, 24, 31, 33, 64, 65, 280] + [6] * 90, 320, rng)
    rows = ((rng.random((24, 320)) < 0.02) @ matrix.T % 2).astype(np.uint8)
    return matrix, rng.uniform(1.0, 4.0, 320), rows[rows.any(axis=1)]


CELLS = [("i8", 0, {}), ("i8", 1, {}), ("i8", 4, {}), ("i8", 1, dict(min_sum_normalization=0.875)),
         ("i8", 2, dict(_min_sum_offset=0.5)), ("i8", 2, dict(_min_sum_offset=0.25, min_sum_normalization=0.75)),
         ("i16", 0, {}), ("i16", 5, {}), ("i16", 12, {}), ("i16", 5, dict(min_sum_normalization=0.875)),
         ("i16", 5, dict(_min_sum_offset=0.5)), ("i16", 6, dict(_min_sum_offset=0.25, min_sum_normalization=0.75))]


@pytest.mark.parametrize("name", ("ragged", "ends"))
@pytest.mark.parametrize("precision, fraction, options", CELLS)
def test_every_kernel_follows_the_rule(precision, fraction, options, name):
    """One shot fills registers with the bits of a check, a batch with shots."""
    matrix, llrs, syndromes = _problem(name)
    top, rows = TOP[precision], [np.flatnonzero(row).tolist() for row in matrix]
    decoders = {backend: ldpc.BpDecoder(matrix, channel_llrs=llrs, max_iterations=12, precision=precision, backend=backend,
                                        fractional_bits=fraction, **options) for backend in BACKENDS}
    rule = dict(offset=options.get("_min_sum_offset", 0.0), factor=options.get("min_sum_normalization", 1.0),
                held=(-top, top) * (precision == "i8"))
    expected = [_rule(rows, decoders["auto"]._quantised_priors, row, top, fraction, **rule) for row in syndromes.tolist()]
    flips, rounds, proofs = zip(*expected)
    assert name == "ends" or 0 < sum(proofs) < len(proofs) and len(set(rounds)) > 2
    for backend, decoder in decoders.items():
        vector = backend != "scalar" and ldpc.simd_backend() != "scalar"
        assert (decoder._single_shot_backend != "scalar") == vector
        assert [(decoder.decode(row).tolist(), decoder.iter, decoder.converged) for row in syndromes] == expected, backend
        answers, details = decoder.batch_decode(np.tile(syndromes, (200 // len(syndromes), 1)), details=True)
        assert (decoder._last_batch_native_backend != "scalar") == vector
        for got, right in ((answers, flips), (details.iterations, rounds), (details.converged, proofs)):
            np.testing.assert_array_equal(got, np.concatenate([right] * (200 // len(syndromes))), err_msg=backend)


def test_an_int8_posterior_stays_at_both_ends_of_the_format():
    """The shots above show it: a rule without the one end, or the other, answers some of them otherwise."""
    matrix, llrs, syndromes = _problem("ragged")
    rows, priors = [np.flatnonzero(row).tolist() for row in matrix], _steps(llrs, 4, 127)
    held, up, down = ([_rule(rows, priors, row, 127, 4, held=ends) for row in syndromes.tolist()]
                      for ends in ((-127, 127), (127,), (-127,)))
    assert held != up and held != down


@pytest.mark.parametrize("precision, fraction", (("i8", 3), ("i16", 6)))
def test_a_prior_is_rounded_and_equal_columns_keep_the_order_of_theirs(precision, fraction):
    """Rounding alone would give equal columns one code, and no schedule could tell them apart."""
    def codes(matrix, llrs):
        return list(ldpc.BpDecoder(np.asarray(matrix, np.uint8), channel_llrs=llrs, precision=precision,
                                   fractional_bits=fraction)._quantised_priors)

    llrs = [3.45, 0.0, -1.0, 1e9, -1e9]
    assert codes(np.eye(5), llrs) == _steps(llrs, fraction, TOP[precision])
    a, b, c, d, e = codes(np.ones((3, 5)), [2.0 + quarter / 2 ** (fraction + 2) for quarter in (0, 1, 2, 3, 3)])
    assert a < b < c < d == e


@pytest.mark.parametrize("precision, fraction", (("i8", 2), ("i16", 6)))
def test_what_the_format_cannot_hold_is_refused(precision, fraction):
    def build(decoder_class=ldpc.BpDecoder, **options):
        return decoder_class(np.eye(4, dtype=np.uint8), channel_probs=0.05, precision=precision, fractional_bits=fraction,
                             **options)

    for options, said in ((dict(_min_sum_offset=2.0 ** -fraction / 4), "min_sum_offset quantises to zero"),
                          (dict(min_sum_normalization=1e-6), "min_sum_normalization quantises to zero"),
                          (dict(min_sum_normalization=1.25), "min_sum_normalization must be in"),
                          (dict(layered=True), "installs no layer partition"),
                          (dict(layers=[[0], [1, 2, 3]]), "installs no layer partition")):
        for decoder_class in (ldpc.BpDecoder, ldpc.BpOsdDecoder, ldpc.BpLsdDecoder):
            with pytest.raises((RuntimeError, ValueError), match=said):
                build(decoder_class, **options)
    for options in (dict(_min_sum_offset=2.0 ** -fraction), dict(_min_sum_offset=0.0), dict(layered=False)):
        assert build(**options).fractional_bits == fraction


def test_int8_makes_few_more_logical_errors_than_float32():
    """As built by default on a surface code."""
    matrix, probabilities, *sample = surface_d5_sample()
    for schedule in (ldpc.BpSchedule.SerialHorizontalCheckwise, ldpc.BpSchedule.SerialVerticalBitwise):
        floating, integer = (ldpc.BpDecoder(matrix, channel_probs=probabilities, max_iterations=12, schedule=schedule,
                                            precision=precision) for precision in ("f32", "i8"))
        assert_int8_follows_float32(floating, integer, *sample)
