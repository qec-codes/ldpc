"""``update_llrs`` of an ensemble writes the ratios where its paths read them.

Each path, each thread's copy and each kernel keeps a form of its own of them. After an update every one of these must
be that of a decoder built on the new ratios."""
from __future__ import annotations

import numpy as np
import pytest
from _helpers import wide_wave_pcm

import ldpc

#: The integer formats with a fraction that holds quarters.
INTEGERS = {"i16": 5, "i8": 2}
REPAIRS = {"none": dict(repair=None)} | {name: dict(repair=name, refinement=16) for name in ("lsd", "osd")}
#: Paths with integer messages all run on one axis.
RUNS = [(precision, axes) for precision in ("f32", "f64", *INTEGERS) for axes in ("horizontal", "vertical")]
MIXED = [("f32", "both"), ("f64", "both")]


def _problem():
    """A matrix on which the vertical kernels run, two sets of ratios of quarters, and shots. The second set holds five
    ratios above every integer format's largest, which an ensemble with a repair lowers to that of the least error
    probability."""
    matrix, draw = wide_wave_pcm(checks=96, bits=1536), np.random.default_rng(5)
    old, new = (draw.integers(low, high, 1536) / 4 for low, high in ((12, 14), (4, 24)))
    new[::300][:5] = 1e4
    shots = ((draw.random((40, 1536)) < 0.004) @ matrix.T.astype(np.int64) % 2).astype(np.uint8)
    shots[7] = 0
    return matrix, old, new, shots


def _vibe(matrix, ratios, precision, axes, size, **keywords):
    axes, layered = (["horizontal", "vertical"] * (size // 2), False) if axes == "both" else (axes, True)
    if precision in INTEGERS:
        keywords["fractional_bits"] = INTEGERS[precision]
    return ldpc.Vibe(matrix, channel_llrs=ratios, precision=precision, ensemble_size=size, axes=axes, layered=layered,
                     max_iterations=6, collect_statistics=True, **keywords)


@pytest.mark.parametrize("backend", ("auto", "scalar"))
@pytest.mark.parametrize("repair", REPAIRS)
@pytest.mark.parametrize("precision, axes", RUNS + MIXED)
def test_every_entry_follows_new_ratios(precision, axes, repair, backend):
    """Single shots on one thread and on one for each path, and batches that one, two or four copies decode. The first
    batch after an update leaves copies out, which must follow it when a later batch takes them."""
    matrix, old, new, shots = _problem()

    def answers(decoder):
        """The rows, and what the decoder says about its ratios: in a batch's counters and in the rounding's report."""
        rows = [decoder.batch_decode_correction(shots[:count], num_threads=threads).tobytes()
                for count, threads in ((3, 2), (3, 4), (40, 1), (40, 4))]
        said = {name: value for name, value in decoder.counters.items() if "prior" in name}
        rows += [decoder.decode_correction(shot, num_threads=threads).tobytes()
                 for shot in shots[:8] for threads in (1, 4)]
        return rows, said, decoder.quantization if precision in INTEGERS else None

    decoder, built = (_vibe(matrix, ratios, precision, axes, 4, backend=backend, **REPAIRS[repair])
                      for ratios in (old, new))
    first, expected = answers(decoder), answers(built)
    if axes == "vertical" and backend == "auto":  # the kernel that keeps the most is the one under test
        decoder.decode_correction(shots[0], num_threads=1)
        ran = decoder.counters
        assert int(ran["vertical_wave_lanes_issued"]) or str(ran["selected_backend"]).endswith("Scalar")
    if precision in INTEGERS:
        assert [answer[2]["priors"]["clipped"] for answer in (first, expected)] == [0, 5 * (repair == "none")]
    assert all(first[0][part] != expected[0][part] for part in (slice(4), slice(4, None)))
    for updates, wanted in (((new,), expected), ((old,), first), ((old, new, old), first), ((new, old, new), expected)):
        for ratios in updates:
            decoder.update_llrs(ratios)
        assert answers(decoder) == wanted


@pytest.mark.parametrize("repair", REPAIRS)
@pytest.mark.parametrize("precision, axes", RUNS)
def test_a_batch_of_one_shot_follows_new_ratios(precision, axes, repair):
    """A copy of a decoder with one path takes it, with a kernel for single shots."""
    matrix, old, new, shots = _problem()
    decoder, built = (_vibe(matrix, ratios, precision, axes, 1, **REPAIRS[repair]) for ratios in (old, new))
    first, expected = ([one.batch_decode_correction(shot[None], num_threads=1).tobytes() for shot in shots]
                       for one in (decoder, built))
    assert first != expected
    for ratios, wanted in ((new, expected), (old, first)):
        decoder.update_llrs(ratios)
        assert [decoder.batch_decode_correction(shot[None], num_threads=1).tobytes() for shot in shots] == wanted


@pytest.mark.parametrize("repair", REPAIRS)
@pytest.mark.parametrize("size", (1, 4, 8))
@pytest.mark.parametrize("precision, axes", RUNS)
def test_a_shot_without_detections_follows_new_ratios(precision, axes, size, repair):
    """Every fault of a ring flips two neighbouring detectors, so all faults together flip none. With negative ratios
    they are the likely answer to the zero syndrome, which needs no BP with positive ones. Each update decides anew.
    An ensemble with a repair reads a negative ratio as that of an error probability of 1/2."""
    ring = (np.eye(12, dtype=np.uint8) + np.roll(np.eye(12, dtype=np.uint8), 1, axis=1)) % 2
    decoder = ldpc.Vibe(ring, channel_probs=0.1, max_iterations=5, precision=precision, ensemble_size=size, axes=axes,
                        **REPAIRS[repair])
    negative = int(repair == "none" or size == 1 and precision not in INTEGERS)
    for ratio, bit in ((-2.0, negative), (2.0, 0), (-2.0, negative)):
        decoder.update_llrs(np.full(12, ratio))
        for shots, threads in ((3, 2), (40, 1), (40, 4), (3, 4)):
            assert (decoder.batch_decode_correction(np.zeros((shots, 12), np.uint8), num_threads=threads) == bit).all()
        for threads in (1, size):
            assert (decoder.decode_correction(np.zeros(12, np.uint8), num_threads=threads) == bit).all()
