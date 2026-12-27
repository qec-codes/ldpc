"""New priors on a built decoder: ``update_channel_probs`` and ``update_llrs`` give it the rows, the flags and the read-back of
a new construction on those priors, on a matrix, a model and in windows, and ``llrs=`` replaces a solver's priors for one call.
A refused update changes nothing, a copy and its original take their priors apart, and an update that can write into the
compiled decoder does not build one. ``tests/cuda/test_cuda_channel_updates.py`` holds the solvers on CUDA."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import sys
import threading
import weakref

import numpy as np
import pytest

import ldpc
from _circuits import both_sides_dem, circuit
from _helpers import NO_CORRECTION, dense_pcm, skip_without_cuda, syndrome_for

PCM = np.array([[1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]], dtype=np.uint8)
LOGICALS = np.array([[1, 0, 0, 0, 0]], dtype=np.uint8)
SYNDROMES = np.array([[1, 0, 0, 1], [0, 1, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.uint8)
LLRS = np.array([1.0, -2.0, 3.0, 1.5, -0.5])


@pytest.mark.parametrize("cls", [ldpc.OsdDecoder, ldpc.LsdDecoder])
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_a_solver_decodes_caller_llrs_as_a_solver_built_on_them(cls, precision):
    """``llrs=`` replaces the stored channel for one call; omitted, the channel decodes."""
    stored = cls(PCM, channel_probs=0.1, precision=precision, logical_observables=LOGICALS)
    built = cls(PCM, channel_llrs=LLRS, precision=precision, logical_observables=LOGICALS)
    own = cls(PCM, channel_probs=0.1, precision=precision)
    for syndrome in SYNDROMES:
        np.testing.assert_array_equal(stored.decode_correction(syndrome, llrs=LLRS), built.decode_correction(syndrome))
        np.testing.assert_array_equal(stored.decode(syndrome, llrs=LLRS), built.decode(syndrome))
        for more in ({}, dict(llrs=None)):
            np.testing.assert_array_equal(stored.decode_correction(syndrome, **more), own.decode(syndrome))


@pytest.mark.parametrize("precision", ["f32", "f64", "i16", "i8"])
@pytest.mark.parametrize("cls", [ldpc.BpDecoder, ldpc.BpOsdDecoder, ldpc.BpLsdDecoder])
@pytest.mark.parametrize("word", ["probs", "llrs"])
def test_the_likelier_of_two_bits_answers_after_an_update(cls, precision, word):
    """Both are on the first check alone, so the answer is known; the messages are those of a new decoder."""
    matrix, channels = [[1, 1, 0], [0, 0, 1]], [[0.01, 0.1, 0.01], [0.1, 0.01, 0.01], 0.2]
    if word == "llrs":
        channels = [np.log(1 / np.array(channel) - 1) for channel in channels]
    decoder = cls(matrix, max_iterations=5, precision=precision, **{f"channel_{word}": channels[0]})
    assert decoder.decode([1, 0]).tolist() == [0, 1, 0]
    for channel, expected in ((channels[1], [1, 0, 0]), (channels[2], None)):
        getattr(decoder, "update_channel_probs" if word == "probs" else "update_llrs")(channel)
        fresh = cls(matrix, max_iterations=5, precision=precision, **{f"channel_{word}": np.broadcast_to(channel, 3)})
        for syndrome in ([1, 0], [0, 1]):
            np.testing.assert_array_equal(decoder.decode(syndrome), fresh.decode(syndrome))
            np.testing.assert_array_equal(decoder.log_prob_ratios, fresh.log_prob_ratios)
        assert expected is None or decoder.decode([1, 0]).tolist() == expected
        if hasattr(decoder, "channel_llrs"):
            np.testing.assert_array_equal(decoder.channel_llrs, fresh.channel_llrs)


def _with(dem, probabilities):
    """The model with other probabilities, one for each of its errors or one for all."""
    stim = pytest.importorskip("stim")
    model, values = stim.DetectorErrorModel(), iter(np.broadcast_to(probabilities, dem.num_errors).tolist())
    for item in dem.flattened():
        model.append(stim.DemInstruction("error", [next(values)], item.targets_copy()) if item.type == "error" else item)
    return model


def _model(basis: str, seed: int | None = None):
    """A noisy detector error model by name; a ``seed`` draws another probability for each of its errors."""
    dem = (circuit("superdense_uniform_d3_p1e-3", p="0.01").detector_error_model() if basis == "superdense" else
           circuit("surface_uniform_d3_x_p1e-3", 12, "0.01").detector_error_model(flatten_loops=True)
           if basis == "long" else both_sides_dem(0.01, joined=basis == "joined"))
    if seed is None:
        return dem
    return _with(dem, _probabilities(dem) * 8 ** np.random.default_rng(seed).uniform(-1, 1, dem.num_errors))


def _probabilities(dem):
    return ldpc.dem.compile_dem(dem).channel_probs


def _on_matrix(dem, **options):
    problem = ldpc.dem.compile_dem(dem)
    rounds = ldpc.window.detector_rounds_from_coordinates(dem, time_coordinate=2)
    return (problem.check_matrix, dict(options, channel_probs=problem.channel_probs, detector_rounds=rounds, window=4,
                                       logical_observables=problem.logical_observables))


def _on_inner(dem, **options):
    matrix, window = _on_matrix(dem)
    return ldpc.window.SlidingWindowDecoder(
        matrix, lambda pcm, p: ldpc.BpLsdDecoder(pcm, channel_probs=p, max_iterations=6, **options), **window)


def _vibe(**named):
    return lambda dem, **options: ldpc.Vibe(dem, **named, **options)


#: Constructions on a detector error model, one or more of each kind of decoder that Python composes.
COMPOSED = {
    "vibe": _vibe(),
    "vibe f64 osd": _vibe(precision="f64", repair="osd"),
    "vibe auto fraction": _vibe(precision="i16", fractional_bits="auto", prior_policy="feedback"),
    "vibe vertical, both sectors": _vibe(axes="vertical", proof="syndrome"),
    "vibe window": _vibe(window=4),
    "vibe window, four paths": _vibe(window=4, ensemble_size=4),
    "vibe window whole matrix": _vibe(window=4, method="full"),
    "vibe window matrix": lambda dem, **options: (lambda h, more: ldpc.Vibe(h, **more))(*_on_matrix(dem, **options)),
    "one path": lambda dem, **options: ldpc.BpOsdDecoder(dem, method="sector_passing", **options),
    "one path window": lambda dem, **options: ldpc.BpLsdDecoder(dem, method="sector_passing", window=4, **options),
    "bp window": lambda dem, **options: ldpc.BpDecoder(dem, window=4, **options),
    "bp lsd window": lambda dem, **options: ldpc.BpLsdDecoder(dem, window=4, precision="i16", fractional_bits="auto",
                                                              **options),
    "sliding window": _on_inner,
}
#: Those whose windows run decoders of a matrix, and the format in which these compute a ratio from a probability.
ON_MATRICES = {"vibe window whole matrix": "f32", "vibe window matrix": "f32", "bp window": "f32", "bp lsd window": "f64",
               "sliding window": "f32"}


def _ratios(name, probabilities):
    """The ratio, or the ratios, that the construction ``name`` computes from ``probabilities``."""
    if name not in ON_MATRICES:
        return np.log1p(-probabilities) - np.log(probabilities)
    each = np.ravel(probabilities)
    decoder = ldpc.BpDecoder(np.ones((1, each.size), np.uint8), channel_probs=each, precision=ON_MATRICES[name])
    return decoder.channel_llrs.reshape(np.shape(probabilities))


def _compiled(decoder):
    """The compiled decoder, which a write in place keeps."""
    return getattr(decoder, "_decoder", decoder)._native


def _plain(value):
    if isinstance(value, dict):  # which of two equal decoders has warned first is no property of either
        return {key: _plain(item) for key, item in value.items() if key != "warning"}
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if isinstance(value, float):  # CUDA builds again from probabilities, which can move a ratio's last digit
        return float(f"{value:.12g}")
    return [_plain(item) for item in value] if isinstance(value, (list, tuple)) else value


def _streamed(decoder, shots, between=lambda: None):
    """What a stream of these shots gives, with a call ``between`` its pushes."""
    with decoder.start_stream(len(shots)) as opened:
        commits = []
        while opened.next_round is not None:
            commits += opened.push(shots[:, opened.next_rows])
            between()
        return _plain([commits, opened.finish()])


def _readings(decoder, shots):
    """All that a decoder says of itself and of these shots, in the order of the calls."""

    def batch(call):
        rows, details = call(shots, details=True)
        return [rows, *(getattr(details, name) for name in ("converged", "route", "iterations", "cost")
                        if hasattr(details, name))]

    explained = _plain(decoder.explain(len(shots)))
    explained.pop("description", None)  # the same as text, with the warning
    for used in ("counters", "workspace_bytes"):  # of the calls so far
        explained.get("native", {}).pop(used, None)
    yield type(decoder).__name__, decoder.configuration(), explained
    yield _plain(batch(decoder.batch_decode))
    if getattr(decoder, "_logical_calls_only", False):
        with pytest.raises(ValueError, match=NO_CORRECTION):
            decoder.batch_decode_correction(shots)
    else:
        yield _plain(batch(decoder.batch_decode_correction))
    for shot in shots[:8]:
        yield _plain(decoder.decode(shot, num_threads=1)), decoder.converged
    if hasattr(decoder, "start_stream"):
        yield _streamed(decoder, shots)
    yield _plain(decoder.counters)


@pytest.mark.parametrize("backend", ["auto", "cuda"])
@pytest.mark.parametrize("word, basis, name", [
    (word, basis, name) for word, basis in (("probs", "superdense"), ("llrs", "superdense"), ("probs", "both"), ("probs", "joined"))
    for name in COMPOSED if basis == "superdense" or name not in ON_MATRICES])  # a matrix has no sectors
def test_new_probabilities_give_the_decoder_of_a_new_construction(word, basis, name, backend):
    """Every row, flag and read-back and the last call's counters, after each update: of all faults, and then of one."""
    skip_without_cuda(backend)
    dem, new = _model(basis), _model(basis, 5)
    drawn = _probabilities(new)
    faults = np.random.default_rng(4).random((256, drawn.size)) < drawn  # the same shots on every system
    shots = syndrome_for(faults, dense_pcm(ldpc.dem.compile_dem(new).check_matrix))
    decoder, previous = COMPOSED[name](dem, backend=backend), None
    one = np.r_[drawn[:15], 0.4, drawn[16:]]  # this fault alone changes a prediction in every case
    for given in (0.02, one, drawn):
        if word == "probs":
            decoder.update_channel_probs(given)
        else:
            ratios = _ratios(name, given)
            decoder.update_llrs(ratios)
            if backend == "cuda":  # which takes a ratio as this probability
                given = 1 / (1 + np.exp(np.asarray(ratios, np.float64)))
        fresh = COMPOSED[name](_with(dem, given), backend=backend)
        for updated, expected in zip(_readings(decoder, shots), _readings(fresh, shots), strict=True):
            assert updated == expected
        rows = decoder.batch_decode(shots)
        assert previous is None or np.any(rows != previous)
        previous = rows


def _forms(values):
    """A list, every second number of an array, and an array at an odd address."""
    odd = np.ndarray(values.shape, values.dtype, bytearray(values.nbytes + 1), offset=1)
    odd[:] = values
    return values.tolist(), np.repeat(values, 2)[::2], odd


@pytest.mark.parametrize("basis", ["superdense", "both"])
def test_ratios_keep_every_digit_in_any_form(basis):
    """Also where the messages are single precision, and in a copy, which builds its decoder again: the compiled model
    holds the doubles given."""
    decoder, ratios = COMPOSED["vibe"](_model(basis)), _ratios("vibe", _probabilities(_model(basis, 5)))
    for given in _forms(ratios):
        decoder.update_llrs(3.0)
        decoder.update_llrs(given)
        twin = copy.copy(decoder)
        twin.update_llrs(given)
        for owner in (decoder, twin):
            model = owner._compiled_model()
            np.testing.assert_array_equal(model.llr, ratios[model.original_index])
            np.testing.assert_array_equal([parent.probability for parent in owner.model.parents], 1 / (1 + np.exp(ratios)))


@pytest.mark.parametrize("written", [False, True])
@pytest.mark.parametrize("name,basis", [("vibe", "superdense"), ("vibe", "both"), ("vibe window", "long"),
                                        ("bp window", "long")])
def test_a_copy_and_its_original_take_ratios_apart(name, basis, written):
    """Whichever is updated first, before a first write and after it, the other keeps its rows. Then each writes into a
    decoder of its own, once the windows that shared one differ."""
    dem, new = _model(basis), _model(basis, 5)
    shots = np.asarray(new.compile_sampler(seed=4).sample(256)[0], np.uint8)
    drawn = _probabilities(new)
    for first in (0, 1):
        decoder = COMPOSED[name](dem)
        if written:
            decoder.update_llrs(_ratios(name, 0.01))
        pair = decoder, copy.copy(decoder)
        held = [each.batch_decode(shots) for each in pair]
        for turn in (first, 1 - first):
            compiled = []
            for given in (0.02, drawn, np.r_[drawn[:15], 0.4, drawn[16:]]):
                pair[turn].update_llrs(_ratios(name, given))
                rows = pair[turn].batch_decode(shots)
                np.testing.assert_array_equal(rows, COMPOSED[name](_with(dem, given)).batch_decode(shots))
                np.testing.assert_array_equal(pair[1 - turn].batch_decode(shots), held[1 - turn])
                compiled.append(_compiled(pair[turn]))
            assert np.any(rows != held[turn]) and compiled[1] is compiled[2]
            held[turn] = rows


def test_a_copy_of_a_window_built_directly_takes_ratios_beside_a_later_stream():
    """The stream of the original goes on as it began."""
    dem = _model("both")
    shots = np.asarray(dem.compile_sampler(seed=4).sample(64)[0], np.uint8)
    decoder = COMPOSED["sliding window"](dem)
    expected, twin = _streamed(decoder, shots), copy.copy(decoder)
    assert _streamed(decoder, shots, lambda: twin.update_llrs(2.0)) == expected != _streamed(twin, shots)


def test_copies_of_a_class_window_share_its_stream_until_one_is_updated():
    dem = _model("both")
    shots = np.asarray(dem.compile_sampler(seed=4).sample(64)[0], np.uint8)
    decoder = COMPOSED["bp window"](dem)
    expected, twin = _streamed(decoder, shots), copy.copy(decoder)
    with decoder.start_stream(1), pytest.raises(RuntimeError, match="^update_llrs: close the open stream"):
        twin.update_llrs(2.0)
    twin.update_llrs(2.0)
    assert _streamed(decoder, shots, lambda: twin.update_llrs(2.5)) == expected != _streamed(twin, shots)


@pytest.mark.parametrize("halves", [False, True])
def test_a_model_read_beside_an_update_is_whole(halves):
    """On the CPU a call from a second thread waits: every fault of the compiled model has the ratio of one update."""
    decoder = ldpc.Vibe(both_sides_dem(distance=9) if halves else circuit("bb72_uniform_d6_p1e-3_xz"))
    assert hasattr(decoder, "_halves") == halves
    seen, both = set(), threading.Event()

    def write():
        for turn in range(200_000):  # until both have been read
            decoder.update_llrs(2.0 + turn % 2)
            if turn >= 200 and both.is_set():
                return

    decoder.update_llrs(2.0)
    with ThreadPoolExecutor(1) as pool:
        updates = pool.submit(write)
        while not updates.done():
            seen.add(tuple(np.unique(decoder._compiled_model().llr)))
            if len(seen) > 1:
                both.set()
        updates.result()
    assert seen == {(2.0,), (3.0,)}


@pytest.mark.parametrize("name", COMPOSED)
def test_a_decoder_that_took_ratios_is_freed_with_its_last_name(name):
    decoder = COMPOSED[name](_model("both"))
    decoder.update_llrs(3.0)
    left = weakref.ref(decoder)
    gc.disable()
    try:
        del decoder
        assert left() is None
    finally:
        gc.enable()


def test_an_automatic_step_stays_with_a_write_and_is_chosen_again_with_a_new_decoder():
    """Two equal windows share a decoder: equal ratios are written into it, different ones build one for each."""
    decoder = ldpc.BpDecoder(np.kron(np.eye(2, dtype=np.uint8), [[1, 1, 0], [1, 0, 1]]), channel_probs=0.1, precision="i8",
                             fractional_bits="auto", detector_rounds=[0, 0, 1, 1], window=1)
    seen = []
    for ratios in (3.0, 14.0, [14.0] * 3 + [2.0] * 3):
        decoder.update_llrs(ratios)
        owners = decoder.explain()["quantization"]["owners"]
        seen.append([(owner["fractional_bits"], owner["record"]["priors"]["max_abs"]) for owner in owners])
    assert seen == [[(5, 3), (5, 3)], [(5, 14), (5, 14)], [(2, 14), (5, 2)]]


#: Decoders of a check matrix: the solvers, and ``Vibe`` in each number format, with each repair, order and executor.
ON_MATRIX = {
    "osd": (ldpc.OsdDecoder, {}),
    "osd f64 refined": (ldpc.OsdDecoder, dict(precision="f64", refinement=16)),
    "lsd": (ldpc.LsdDecoder, {}),
    "lsd f64 refined": (ldpc.LsdDecoder, dict(precision="f64", refinement=16)),
    "vibe": (ldpc.Vibe, {}),
    "vibe f64 osd": (ldpc.Vibe, dict(precision="f64", repair="osd")),
    "vibe vertical refined": (ldpc.Vibe, dict(axes="vertical", refinement=16)),
    "vibe without repair": (ldpc.Vibe, dict(repair=None)),
    "vibe i16 osd refined": (ldpc.Vibe, dict(precision="i16", repair="osd", refinement=16)),
    "vibe i16 vertical": (ldpc.Vibe, dict(precision="i16", axes="vertical", repair=None)),
    "vibe i16 scalar": (ldpc.Vibe, dict(precision="i16", backend="scalar")),
    "vibe i8": (ldpc.Vibe, dict(precision="i8")),
    "vibe i8 vertical": (ldpc.Vibe, dict(precision="i8", axes="vertical", repair=None)),
    "vibe one path": (ldpc.Vibe, dict(ensemble_size=1)),
    "vibe one path i8": (ldpc.Vibe, dict(ensemble_size=1, precision="i8", repair=None)),
    "vibe refined": (ldpc.Vibe, dict(max_iterations=5, refinement=32)),
    "vibe repairs each path": (ldpc.Vibe, dict(repair_each_member=True, max_iterations=5, refinement=32)),
}


@pytest.mark.parametrize("name", ON_MATRIX)
def test_new_probabilities_on_a_matrix_give_the_decoder_of_a_new_construction(name):
    """With one thread and with four, after calls on the old probabilities, and back to the first ones."""
    cls, options = ON_MATRIX[name]
    problem, new = ldpc.dem.compile_dem(_model("superdense")), _model("superdense", 5)
    shots = np.asarray(new.compile_sampler(seed=4).sample(64)[0], np.uint8)

    def build(probabilities):
        return cls(problem.check_matrix, channel_probs=probabilities, logical_observables=problem.logical_observables,
                   **options)

    def corrections(owner):
        return [owner.batch_decode_correction(shots, num_threads=threads) for threads in (1, 4)]

    def shared(value):
        """Without the copies that a solver's threads decode on, which it keeps, and their number."""
        if isinstance(value, dict):
            return {key: item for key, item in value.items()
                    if key not in ("pool_size", "active_workers", "pool_growth_count")}
        return tuple(map(shared, value)) if isinstance(value, tuple) else value

    def readings(owner):
        return [shared(part) for part in _readings(owner, shots)]

    decoder = build(problem.channel_probs)
    first = previous = corrections(decoder)
    for probabilities in (_probabilities(new), 0.02, problem.channel_probs):
        decoder.update_channel_probs(probabilities)
        fresh = build(probabilities)
        assert readings(decoder) == readings(fresh)
        rows = corrections(decoder)
        np.testing.assert_array_equal(rows, corrections(fresh))
        assert np.any(rows[0] != previous[0])  # the priors matter to these shots
        previous = rows
    np.testing.assert_array_equal(rows, first)


#: The BP classes too, each number format and the check update that works on ratios.
WITH_RATIOS = ON_MATRIX | {
    "bp": (ldpc.BpDecoder, {}),
    "bp f64 ratios": (ldpc.BpDecoder, dict(precision="f64", schedule="Flooding",
                                          check_update=ldpc.BpCheckUpdate.ProductSumProbabilityRatios)),
    "bp i16 vertical": (ldpc.BpDecoder, dict(precision="i16", schedule="SerialVerticalBitwise")),
    "bp lsd f64 vertical": (ldpc.BpLsdDecoder, dict(precision="f64", schedule="SerialVerticalBitwise")),
    "bp lsd refined": (ldpc.BpLsdDecoder, dict(refinement=16)),
    "bp lsd i8": (ldpc.BpLsdDecoder, dict(precision="i8")),
    "bp osd": (ldpc.BpOsdDecoder, {}),
    "bp osd i16 refined": (ldpc.BpOsdDecoder, dict(precision="i16", refinement=16)),
}


@pytest.mark.parametrize("name", WITH_RATIOS)
def test_new_ratios_on_a_matrix_give_the_rows_of_a_new_construction(name):
    """Read from the memory of an array or value by value. No value and no length is checked: the decoder takes what
    fits, and decodes."""
    cls, options = WITH_RATIOS[name]
    problem, new = ldpc.dem.compile_dem(_model("superdense")), _model("superdense", 5)
    shots = np.asarray(new.compile_sampler(seed=4).sample(64)[0], np.uint8)
    old, ratios = (np.round(64 * np.log((1 - p) / p)) / 64 for p in (problem.channel_probs, _probabilities(new)))

    def build(values):
        return cls(problem.check_matrix, channel_llrs=values, **options)

    def rows(owner):
        return np.array([owner.batch_decode_correction(shots, num_threads=threads) for threads in (1, 4)]
                        + [np.resize([owner.decode_correction(shot) for shot in shots[:16]], (len(shots), len(old)))])

    decoder, expected = build(old), rows(build(ratios))
    first = rows(decoder)
    assert np.any(first != expected)
    for given in (ratios, ratios.astype(np.float32), ratios.astype(">f8"), *_forms(ratios)):
        decoder.update_llrs(old)
        decoder.update_llrs(given)
        np.testing.assert_array_equal(rows(decoder), expected)
    decoder.update_llrs(np.full(len(old), 3.0))
    alike = rows(decoder)
    assert np.any(alike != expected)
    for one in (3.0, 3, np.float32(3.0), np.array(3.0)):
        decoder.update_llrs(ratios)
        decoder.update_llrs(one)
        np.testing.assert_array_equal(rows(decoder), alike)
    for wrong in (None, "3.0", [[3.0]], object()):
        with pytest.raises(TypeError):
            decoder.update_llrs(wrong)
    np.testing.assert_array_equal(rows(decoder), alike)
    decoder.update_llrs(ratios)
    half = old.size // 2
    decoder.update_llrs(old[:half])
    if cls is not ldpc.Vibe or options.get("repair", "lsd") is None:
        # With a repair the ratios not named go through a probability and back, which can move their last place.
        np.testing.assert_array_equal(rows(decoder), rows(build(np.r_[old[:half], ratios[half:]])))
    for given in (np.full(old.size, np.nan), np.full(old.size, -np.inf, np.float32), np.full(old.size, 1e300), []):
        decoder.update_llrs(given)
        assert rows(decoder).max() <= 1
    decoder.update_llrs(np.r_[old, ratios])
    np.testing.assert_array_equal(rows(decoder), first)


@pytest.mark.parametrize("name", ["vibe", "vibe window", "bp window", "sliding window"])
def test_an_update_replaces_the_whole_decoder_or_nothing(name):
    """A refused call changes nothing, a copy keeps the old probabilities, and the replaced decoder is freed."""
    dem = _model("superdense")
    decoder, probabilities = COMPOSED[name](dem), _probabilities(dem)
    native, shots = _compiled(decoder), np.asarray(dem.compile_sampler(seed=4).sample(64)[0], np.uint8)

    def answer():
        rows, details = decoder.batch_decode(shots, details=True)
        return rows.tolist(), details.converged.tolist()

    before = answer()
    for refused in (1.5, probabilities[1:], -probabilities, np.where(np.arange(probabilities.size) == 3, np.nan,
                                                                     probabilities)):
        with pytest.raises(ValueError, match="^update_channel_probs: channel_probs "):
            decoder.update_channel_probs(refused)
        assert answer() == before
    if hasattr(decoder, "start_stream"):
        for update in (decoder.update_channel_probs, decoder.update_llrs):
            with decoder.start_stream(2), pytest.raises(RuntimeError, match=f"^{update.__name__}: close the open stream"):
                update(0.1)
            assert answer() == before
    assert _compiled(decoder) is native
    copy.copy(decoder).update_channel_probs(_probabilities(_model("superdense", 5)))
    assert answer() == before
    decoder.update_channel_probs(probabilities)
    alone = object()
    assert sys.getrefcount(native) == sys.getrefcount(alone)  # each has one name


def test_single_shots_on_full_tiles_of_checks_read_the_new_priors():
    """On a surface code of distance 7, whose layers fill the tiles of sixteen checks that one shot runs on."""
    dem = circuit("surface_uniform_d7_x_p1e-3", p="0.005").detector_error_model(flatten_loops=True)
    first, shots = _probabilities(dem), np.asarray(dem.compile_sampler(seed=3).sample(24)[0], np.uint8)
    new = first * 8 ** np.random.default_rng(5).uniform(-1, 1, first.size)
    decoder = ldpc.Vibe(dem, proof="syndrome")

    def corrections(owner):
        return np.array([owner.decode_correction(shot, num_threads=1) for shot in shots])

    before, expected = corrections(decoder), corrections(ldpc.Vibe(_with(dem, new), proof="syndrome"))
    assert np.any(before != expected)  # the priors matter to these shots
    decoder.update_llrs(np.log((1 - new) / new))
    np.testing.assert_array_equal(corrections(decoder), expected)
    decoder.update_channel_probs(first)
    np.testing.assert_array_equal(corrections(decoder), before)


@pytest.mark.parametrize("backend", ["auto", "cuda"])
@pytest.mark.parametrize("precision", ["f32", "i8"])
def test_an_empty_syndrome_follows_the_new_probabilities(precision, backend):
    """Faults more likely than not occur without a detection event, so the answer to zeros changes, and back again."""
    skip_without_cuda(backend)
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel("""
        error(0.01) D0 L0\n error(0.02) D0\n error(0.01) D1\n error(0.02) D0 D1""")
    decoder = ldpc.Vibe(dem, partition=[0, 1], precision=precision, backend=backend, prior_policy="feedback")
    likely = [0.9, 0.9, 0.01, 0.02]
    assert decoder.decode([0, 0]).tolist() == [0]
    for probabilities, expected in ((likely, [1]), (0.01, [0]), (likely, [1])):
        decoder.update_channel_probs(probabilities)
        assert decoder.decode([0, 0]).tolist() == expected
        assert decoder.batch_decode([[0, 0]] * 3).tolist() == [expected] * 3


@pytest.mark.parametrize("options", [{}, dict(window=4), dict(ensemble_size=4)], ids=str)
def test_a_fault_that_crosses_one_half_gives_the_paths_of_a_new_decoder(options):
    """The default paths differ beside a fault more likely than not: its probability goes to 0.8 and back."""
    dem = _model("superdense", 5)
    targets, shots = dem[0].targets_copy(), np.random.default_rng(2).integers(0, 2, (64, dem.num_detectors), np.uint8)
    likely = type(dem)()
    likely.append("error", 0.8, targets)
    likely += dem[1:]
    decoder, probabilities = ldpc.Vibe(dem, **options), _probabilities(dem)
    for model, first in ((likely, 0.8), (dem, probabilities[0])):
        decoder.update_channel_probs(np.r_[first, probabilities[1:]])
        fresh = ldpc.Vibe(model, **options)
        for updated, expected in zip(_readings(decoder, shots), _readings(fresh, shots), strict=True):
            assert updated == expected


@pytest.mark.parametrize("held", [0.0, 1.0, 0.8])
@pytest.mark.parametrize("windowed", [False, True])
@pytest.mark.parametrize("given", ["model", "dem"])
def test_ratios_free_the_faults_that_a_decoder_holds(given, windowed, held):
    """An impossible fault, a certain one and one more likely than not take a ratio as every other fault does, whether a
    sector model brought them or ``update_channel_probs``."""
    dem = _model("superdense")
    options = dict(window=4, detector_rounds=ldpc.window.detector_rounds_from_coordinates(dem, time_coordinate=2))
    options, model = options if windowed else {}, ldpc.sector.SectorModel.from_dem(dem)

    def build(ratio, held=None):
        probabilities = np.full(dem.num_errors, 1 / (1 + np.exp(ratio)))
        probabilities[21] = probabilities[0] if held is None else held
        return ldpc.Vibe(model._with_probabilities(probabilities) if given == "model" else _with(dem, probabilities), **options)

    decoder = build(3.0, held) if given == "model" else build(3.0)
    if given == "dem":
        decoder.update_channel_probs(np.where(np.arange(dem.num_errors) == 21, held, 1 / (1 + np.exp(3.0))))
    shots = np.random.default_rng(2).integers(0, 2, (64, dem.num_detectors), np.uint8)
    rows = [decoder.batch_decode(shots)]
    for ratio in (3.0, 4.0):  # the first builds the decoder again, the second writes into it
        decoder.update_llrs(ratio)
        for updated, expected in zip(_readings(decoder, shots), _readings(build(ratio), shots), strict=True):
            assert updated == expected
        rows.append(decoder.batch_decode(shots))
    assert np.any(rows[0] != rows[1])  # the held fault alone has changed


@pytest.mark.parametrize("backend", ["auto", "cuda"])
def test_a_large_ratio_leaves_a_fault_above_one_half_possible(backend):
    """Its probability in the model stays below 1 where the decoder is built again, here since the fault crossed 1/2."""
    skip_without_cuda(backend)
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel("error(0.7) D0 L0\nerror(0.1) D0\nerror(0.1) D1")
    decoder = ldpc.Vibe(dem, partition=[0, 1], backend=backend)
    decoder.update_channel_probs([0.8, 0.1, 0.1])
    for _ in range(2):
        decoder.update_llrs([40, 50, 5])
        assert decoder.decode([0, 0]).tolist() == [0]


def test_the_least_ratio_leaves_a_fault_above_one_half_the_likelier_answer():
    """Its probability is 1/2 to the last digit, and stays above it where a copy builds the decoder again."""
    stim = pytest.importorskip("stim")
    decoder = ldpc.Vibe(stim.DetectorErrorModel("error(0.7) D0 L0\nerror(0.1) D0 D1\nerror(0.1) D1"), partition=[0, 0])
    for owner in (copy.copy(decoder), decoder):
        for _ in range(2):
            owner.update_llrs(1e-17)
            assert owner.decode([1, 1]).tolist() == [1]  # the first fault and the third, not the second alone


@pytest.mark.filterwarnings("ignore::ldpc.QuantizationWarning")
@pytest.mark.parametrize("cls", [ldpc.BpDecoder, ldpc.BpLsdDecoder])
def test_ratios_that_one_window_refuses_reach_no_window(cls):
    """The last window has more different ratios on identical columns than int8 messages tell apart."""
    pcm = np.zeros((2, 130), np.uint8)
    pcm[0, :2] = pcm[1, 2:] = 1
    decoder = cls(pcm, channel_probs=[.01, .1] + [.1] * 128, precision="i8", fractional_bits=3, max_iterations=4,
                  window=1, detector_rounds=[0, 1])
    crossed = np.r_[1.0, 4.0, np.linspace(1.0, 2.0, 128)]
    for held in (None, np.r_[4.0, 1.0, np.full(128, 3.0)], np.r_[1.0, 4.0, np.full(128, 3.0)]):
        if held is not None:
            decoder.update_llrs(held)
        before = decoder.decode([1, 0]).tolist()
        with pytest.raises(RuntimeError, match="integer message format"):
            decoder.update_llrs(crossed if before[1] else np.r_[4.0, 1.0, crossed[2:]])
        assert decoder.decode([1, 0]).tolist() == before


@pytest.mark.parametrize("pcm,build,ratios,expected", [
    ([[1, 1, 0, 0], [0, 0, 1, 1]],
     lambda pcm: ldpc.OsdDecoder(pcm, channel_probs=0.1, precision="f64", window=1, detector_rounds=[0, 1]),
     [32, 30, 30, 32], [0, 1, 1, 0]),
    ([[1, 1, 0], [1, 0, 1]],
     lambda pcm: copy.copy(ldpc.window.SlidingWindowDecoder(
         pcm, lambda h, p: ldpc.BpOsdDecoder(h, channel_probs=p, max_iterations=0, precision="f64", refinement=8),
         channel_probs=[0.1] * 3, window=1, detector_rounds=[0, 0])),
     [700, 348, 348], [0, 1, 1]),
    ([[1, 1]],
     lambda pcm: copy.copy(ldpc.OsdDecoder(pcm, channel_probs=0.1, precision="f32", window=1, detector_rounds=[0])),
     [1.5e-6, 2.5e-7], [0, 1])], ids=["shared", "copied", "near one half"])
def test_windows_built_again_take_ratios_that_no_probability_holds(pcm, build, ratios, expected):
    """The first update builds the decoders again, the second writes into them, and both give the row of these ratios."""
    decoder = build(pcm)
    compiled = [_compiled(decoder)]
    for _ in range(2):
        decoder.update_llrs(ratios)
        assert decoder.decode([1] * len(pcm)).tolist() == expected
        compiled.append(_compiled(decoder))
    assert compiled[0] is not compiled[1] is compiled[2]


def test_windows_with_equal_probabilities_take_the_ratios_themselves():
    """Two windows whose ratios differ by less than a probability shows share a decoder."""
    decoder = ldpc.OsdDecoder([[1, 1, 0, 0], [0, 0, 1, 1]], channel_probs=0.1, precision="f32", window=1,
                              detector_rounds=[0, 1])
    for _ in range(2):
        decoder.update_llrs([2.0**-20, 2.0**-22, 2.0**-20 + 2.0**-55, 2.0**-22])
        assert decoder.decode([1, 1]).tolist() == [0, 1, 0, 1]


def test_a_decoder_built_again_gives_every_row_of_a_new_one():
    """Also of the shots that BP leaves unsolved, whose rows follow the last digits of the ratios."""
    dem, build = _model("both", 5), COMPOSED["bp window"]
    decoder = copy.copy(build(_model("both")))
    decoder.update_llrs(_ratios("bp window", _probabilities(dem)))
    shots = dem.compile_sampler(seed=9).sample(20_000)[0]
    np.testing.assert_array_equal(decoder.batch_decode(shots), build(dem).batch_decode(shots))


@pytest.mark.parametrize("windowed", [False, True])
@pytest.mark.parametrize("given", ["model", "dem"])
@pytest.mark.parametrize("cls", [ldpc.BpDecoder, ldpc.BpLsdDecoder, ldpc.BpOsdDecoder, ldpc.LsdDecoder,
                                 ldpc.OsdDecoder, ldpc.Vibe])
def test_an_update_of_a_whole_matrix_refuses_the_fault_that_a_new_decoder_refuses(cls, given, windowed):
    """A fault above 1/2 shifts the frame, which a matrix does not hold. A matrix given as one reads it as 1/2."""
    stim = pytest.importorskip("stim")
    options = dict(method="full") if cls is ldpc.Vibe else {}
    if windowed:
        options.update(window=1, detector_rounds=[0, 0])

    def problem(p):
        dem = stim.DetectorErrorModel(f"error({p}) D0 L0\nerror({p}) D0\nerror(0.02) D1\nerror(0.04) D0 D1")
        return dem if given == "dem" else ldpc.sector.SectorModel.from_dem(dem, partition=[0, 1])

    decoder = cls(problem(0.1), **options)
    decoder.update_channel_probs([0.5, 0.2, 0.02, 0.04])
    answers = [decoder.decode(syndrome).tolist() for syndrome in ([0, 0], [1, 0], [0, 1], [1, 1])]
    for fault in (0.6, 1):
        sentence = "a fault above probability 1/2, which" if given == "dem" else "parent probabilities at most 1/2"
        with pytest.raises(ValueError, match=f"^{cls.__name__}: .*{sentence}"):
            cls(problem(fault), **options)
        named = "with these probabilities this detector error model has " if given == "dem" else ".*"
        with pytest.raises(ValueError, match=f"^update_channel_probs: {named}{sentence}"):
            decoder.update_channel_probs([fault, fault, 0.02, 0.04])
        assert [decoder.decode(syndrome).tolist() for syndrome in ([0, 0], [1, 0], [0, 1], [1, 1])] == answers
    ldpc.BpLsdDecoder(PCM, channel_probs=0.1).update_channel_probs(0.6)


def test_the_probabilities_stand_in_the_order_of_compile_dem():
    """It drops an impossible fault and one without a detector, and reads one above 1/2 as its complement."""
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel("""
        error(0) D0 L0\n error(0.7) D1\n error(0.01) D2 D3\n error(0.02) L0\n error(0.03) D0\n error(0.2) D1
        error(0.04) D0 L0\n error(0.05) D0 D2\n error(0) D3\n error(1) D1 D3""")
    decoder = ldpc.Vibe(dem, partition=[0, 1, 0, 1], prior_policy="feedback", proof="syndrome")
    before = decoder.model.parents
    decoder.update_channel_probs(_probabilities(dem))
    assert [parent.detectors for parent in decoder.model.parents] == [parent.detectors for parent in before]
    np.testing.assert_allclose([parent.probability for parent in decoder.model.parents],
                               [parent.probability for parent in before])
    decoder.update_channel_probs(0.1)
    assert [parent.probability for parent in decoder.model.parents] == [0.1, 0.9, 0.1, 0.02, 0.1, 0.1, 0, 1]
    # A ratio reaches the parents that a column names, as its complement the one above 1/2, and no other parent.
    for updated in (copy.copy(decoder), decoder):
        updated.update_llrs(np.log(4.0))
        np.testing.assert_allclose([parent.probability for parent in updated.model.parents], [0.2, 0.8, 0.2, 0.02, 0.2, 0.2, 0, 1])


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("options", [{}, dict(window=1, detector_rounds=[0, 0])], ids=["whole", "window"])
@pytest.mark.parametrize("word", ["probs", "llrs"])
def test_a_fault_merged_to_one_half_stays_the_complement_that_its_sources_give(word, options, copied):
    """``compile_dem`` turns the source at 0.75 before it adds the one at 0.5, so its column is the fault's complement."""
    stim = pytest.importorskip("stim")

    def problem(p, q):
        return stim.DetectorErrorModel(f"""
            error({p}) D0 L0\n error({q}) D0 L0\n error({p}) D0\n error({q}) D0\n error(0.01) D1\n error(0.02) D0 D1""")

    decoder = ldpc.Vibe(problem(0.75, 0.5), partition=[0, 1], **options)
    decoder = copy.copy(decoder) if copied else decoder
    new = problem(0.9, 0)
    given = ldpc.dem.compile_dem(new).channel_probs
    for _ in range(2):
        if word == "probs":
            decoder.update_channel_probs(given)
        else:
            decoder.update_llrs(np.log((1 - given) / given))
        assert decoder.decode([0, 0]).tolist() == ldpc.Vibe(new, partition=[0, 1], **options).decode([0, 0]).tolist() == [1]


@pytest.mark.parametrize("cls", [ldpc.OsdDecoder, ldpc.LsdDecoder, ldpc.Vibe])
def test_an_update_documents_itself_and_leaves_the_record(cls):
    decoder = cls(PCM, channel_probs=[0.1] * 5)
    before = decoder.configuration()
    decoder.update_channel_probs(0.2)
    assert decoder.configuration() == before
    assert "Change the error probability of every fault." in cls(PCM, channel_probs=0.1).update_channel_probs.__doc__
