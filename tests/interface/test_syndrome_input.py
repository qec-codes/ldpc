"""What each class takes as a syndrome: any binary row or batch, whatever its type, layout, alignment or owner.

A form that is read decodes as the contiguous ``uint8`` array it stands for; one that is refused is refused in one sentence,
the same for one shot and a batch, on one thread and on a team, before any conversion, so that 256 never reads as 0.
"""

from __future__ import annotations

import gc
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import ldpc
from ldpc import mod2
from _circuits import both_sides_dem, surface_circuit
from _helpers import batch_info, decoder_named

H = np.array([[1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]], np.uint8)
ROWS = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 1, 0, 1]], np.uint8)
DTYPE = "syndrome batch array must have an integer or boolean dtype"
WIDTH = "syndrome batch width does not match check_count"
BINARY = "syndrome entries must be binary"

_BP = {"max_iterations": 3}
_ENSEMBLE = {"max_iterations": 3, "ensemble_size": 2, "seed": 1, "collect_statistics": True}
CLASSES = {
    "BpDecoder@f32": _BP, "BpDecoder@f64": _BP, "BpDecoder@i16": _BP, "BpDecoder@i8": _BP, "BpOsdDecoder@f32": _BP,
    "BpOsdDecoder@i16": _BP, "BpLsdDecoder@f32": _BP, "OsdDecoder@f32": {}, "LsdDecoder@f32": {},
    "EnsembleBpDecoder@f32": _ENSEMBLE, "EnsembleBpOsdDecoder@f32": _ENSEMBLE, "EnsembleBpLsdDecoder@f32": _ENSEMBLE}


def build(name: str, matrix=H, **keywords):
    return decoder_named(name)(matrix, channel_probs=[0.1] * matrix.shape[1], **{**CLASSES.get(name, _BP), **keywords})


def outcome(call):
    """The rows a call decodes to, or the class and the sentence of the exception it raises."""
    try:
        return "rows", np.asarray(call()).tolist()
    except Exception as error:  # noqa: BLE001 - the refusal is what is compared
        return type(error), str(error)


def unaligned(values: np.ndarray) -> np.ndarray:
    """``values`` as a legal view one byte off its element alignment."""
    view = np.frombuffer(bytearray(values.nbytes + 1), values.dtype, values.size, offset=1).reshape(values.shape)
    view[...] = values
    assert values.itemsize == 1 or not view.flags.aligned
    return view


def forms(batch: np.ndarray, path: Path) -> dict[str, object]:
    """One batch in every layout and ownership; those named read-only have a writable twin among the others."""
    raw, wide = batch.tobytes(), np.repeat(batch, 2, axis=1)
    frozen, strided = batch.copy(), wide.copy()
    frozen.flags.writeable = strided.flags.writeable = False
    np.save(path, batch)
    return {
        "contiguous": batch.copy(), "read-only": frozen, "Fortran": np.asfortranarray(batch), "strided": wide[:, ::2],
        "read-only strided": strided[:, ::2], "unaligned": unaligned(batch), "memoryview": memoryview(batch.copy()),
        "read-only frombuffer": np.frombuffer(raw, batch.dtype).reshape(batch.shape), "read-only map": np.load(path, mmap_mode="r"),
        "map": np.load(path, mmap_mode="r+"), "read-only memoryview": memoryview(batch.copy()).toreadonly()}


def batches():
    """``(name, batch, what it gives)``: the rows, or the refusal, in each dtype."""
    for dtype in (np.uint8, np.bool_, np.int8, np.int16, np.int64, np.uint64, np.float16, np.float32):
        name, floating = np.dtype(dtype).name, np.issubdtype(dtype, np.floating)
        yield f"{name} rows", ROWS.astype(dtype), DTYPE if floating else None
        yield f"{name} narrow", ROWS[:, :3].astype(dtype), DTYPE if floating else WIDTH
        # 0.6 and 1.4 would read as 0 and 1, and 256 and 2**32 as 0, were an entry converted before the check
        for value in (0.6, 1.4) if floating else () if dtype is np.bool_ else (2, -1, 256, 257, 2**32 + 1, int(np.iinfo(dtype).max)):
            if floating or np.iinfo(dtype).min <= value <= np.iinfo(dtype).max:
                wrong = ROWS.astype(dtype)
                wrong[2, 1] = value
                yield f"{name} {value}", wrong, DTYPE if floating else BINARY
    yield "bool view of a 2", (ROWS * 2).view(np.bool_), None  # any byte but 0 is true


@pytest.mark.parametrize("name", CLASSES)
def test_a_batch_is_read_or_refused_alike_in_every_layout_and_by_every_owner(name: str, tmp_path: Path) -> None:
    decoder = build(name)
    want = batch_info(decoder, ROWS)
    for case, batch, refusal in batches():
        for form, given in forms(batch, tmp_path / f"{case}.npy").items():
            if refusal is not None:
                assert outcome(lambda: decoder.batch_decode(given)) == (ValueError, refusal), (case, form)
                continue
            for got, expected in zip(batch_info(decoder, given), want, strict=True):
                np.testing.assert_array_equal(got, expected, err_msg=f"{case} {form}")
            # The check reads each shot once.
            assert decoder.counters.get("zero_classification_shot_scans") in (None, len(ROWS)), (case, form)


@pytest.mark.parametrize("name", ["BpDecoder@f32", "OsdDecoder@f32", "EnsembleBpLsdDecoder@f32"])
def test_a_list_of_rows_is_read_by_the_type_of_its_entries(name: str) -> None:
    decoder = build(name)

    def lists(scalar):
        return [[scalar(entry) for entry in row] for row in ROWS.tolist()]

    want = ("rows", decoder.batch_decode(ROWS).tolist())
    for scalar in (int, bool, np.bool_, np.int8, np.uint8, np.int64):
        assert outcome(lambda: decoder.batch_decode(lists(scalar))) == want, scalar
        for container in (list, tuple):
            assert outcome(lambda: [decoder.decode(container(row)) for row in lists(scalar)]) == want, (container, scalar)
    mixed = ROWS.tolist()
    mixed[1][0] = np.float32(0.9)
    for wrong in (*map(lists, (float, np.float16, np.float32, np.float64, np.complex64)), mixed):
        assert outcome(lambda: decoder.batch_decode(wrong)) == (ValueError, DTYPE)
        for container in (list, tuple):
            assert outcome(lambda: decoder.decode(container(wrong[1]))) == (ValueError, DTYPE.replace(" batch", ""))
    whole = "syndrome batch must be a two-dimensional array of zeros and ones"
    for entries, words in (([[0, 0, 0, 0], [0, 2, 0, 0]], BINARY), ([[0, 0, 0, 0], [0, 1]], whole),
                           (ROWS[1].tolist(), whole), ([ROWS.tolist()], whole), ([[0, -1, 0, 0]], BINARY)):
        with pytest.raises(ValueError, match=words):
            decoder.batch_decode(entries)
    with pytest.raises(ValueError, match="^syndrome must be a one-dimensional array of zeros and ones$"):
        decoder.decode(ROWS.tolist())


@pytest.mark.parametrize("name", CLASSES)
def test_one_shot_is_read_or_refused_as_a_batch_of_one(name: str) -> None:
    decoder = build(name)
    for case, batch, _ in batches():
        for row in (batch[2], np.repeat(batch[2], 2)[::2]):
            single, batched = outcome(lambda: [decoder.decode(row)]), outcome(lambda: decoder.batch_decode(row[None]))
            if "narrow" in case and single[0] != "rows":  # one row has no batch width
                assert issubclass(single[0], (TypeError, ValueError)) and batched[0] is ValueError
                continue
            words = batched[1] if batched[0] == "rows" else batched[1].replace("syndrome batch array", "syndrome array")
            assert single == (batched[0], words), case
    assert outcome(lambda: decoder.decode(ROWS[2].tolist())) == ("rows", decoder.decode(ROWS[2]).tolist())
    for wrong in (lambda: decoder.decode(ROWS), lambda: decoder.batch_decode(ROWS[0])):
        with pytest.raises((ValueError, TypeError)):
            wrong()


#: The team reads the rows of a call of at least this many bytes (``kTeamWalkBytes``).
_TEAM_WALK_BYTES = 1 << 16


@pytest.mark.parametrize("name", [*CLASSES, "scalar", "sector", "window"])
def test_a_wrong_entry_is_refused_on_one_thread_and_on_a_team_and_the_decoder_stays_usable(name: str) -> None:
    circuit = surface_circuit(rounds=4)
    checks = circuit.num_detectors
    if name in ("sector", "window"):
        decoder = ldpc.Vibe(circuit, **({"window": 2} if name == "window" else {}))
    else:
        matrix = np.hstack([np.eye(checks, dtype=np.uint8) + np.eye(checks, k=1, dtype=np.uint8), np.eye(checks, dtype=np.uint8)])
        decoder = build("BpDecoder@f32", matrix, backend="scalar") if name == "scalar" else build(name, matrix)
    shots = np.zeros((_TEAM_WALK_BYTES // checks + 64, checks), np.uint8)
    for row in (0, len(shots) - 1):
        for threads in (1, 2):
            shots[row, checks - 1] = 2
            with pytest.raises(ValueError, match=f"^{BINARY}$"):
                decoder.batch_decode(shots, num_threads=threads)
            shots[row, checks - 1] = 0
            assert not decoder.batch_decode(shots, num_threads=threads).any()


@pytest.mark.parametrize("name", ["BpLsdDecoder@f32", "BpLsdDecoder@f64", "BpOsdDecoder@f32", "BpOsdDecoder@f64", "sector"])
def test_a_refused_call_counts_nothing_and_the_next_one_counts_as_the_last(name: str) -> None:
    if name == "sector":
        circuit = surface_circuit(p=2e-2)
        decoder, shots = ldpc.Vibe(circuit), circuit.compile_detector_sampler(seed=4).sample(12).astype(np.uint8)
        shots = shots[shots.any(axis=1)]  # an empty syndrome runs no pass
    else:
        decoder, shots = build(name, max_iterations=1), ROWS

    def counted() -> tuple[int, ...]:
        if name != "sector":
            return (decoder.last_batch_bp_failed_shots,)
        return decoder.counters["shots"], decoder.counters["passes_run"]

    calls = [(decoder.batch_decode, shots), (decoder.batch_decode_correction, shots)]
    if name == "sector":
        calls += [(decoder.decode, shots[-1]), (decoder.decode_correction, shots[-1])]
    for call, given in calls:
        want, after = call(given, num_threads=1), None
        wrong = given.astype(np.int64)
        wrong[..., -1] = 2
        refused = [(wrong, {}), (wrong.astype(np.uint8), {}), (wrong.tolist(), {}), (given[..., 1:], {}), (given.astype(np.float32), {}),
                   (given[0] if given.ndim == 2 else given[None], {})]
        if name == "sector":
            refused += [(given, options) for options in (dict(num_threads=-1), dict(details=1))[:given.ndim]]
        for syndromes, options in refused:
            np.testing.assert_array_equal(call(given, num_threads=1), want)
            assert min(counted()) > 0 and after in (None, counted())
            after = counted()
            with pytest.raises((ValueError, TypeError)):
                call(syndromes, **{"num_threads": 1, **options})
            assert counted() == (0,) * len(after), (syndromes, options)


def test_every_call_reads_an_array_of_ctypes() -> None:
    """ctypes, and so ``multiprocessing.RawArray``, gives the buffer of an array without strides."""
    circuit = surface_circuit(p=2e-2)
    shots, priors = circuit.compile_detector_sampler(seed=4).sample(4).view(np.uint8), np.full(5, 0.1)
    bp, lsd, matrix = (cls(H, channel_probs=priors) for cls in (ldpc.BpDecoder, ldpc.LsdDecoder, ldpc.BpLsdDecoder))
    window, higher = ldpc.Vibe(circuit, window=2), ldpc.BpLsdDecoder(H, channel_probs=priors, lsd_method="LSD_CS", lsd_order=2)

    def streamed(rows):
        with window.start_stream(len(shots)) as stream:
            stream.push(rows)
            while stream.next_round is not None:
                stream.push(shots[:, stream.next_rows])
            return stream.finish()[0]

    calls = [(streamed, shots[:, window.start_stream(1).next_rows]), (mod2.rank, H), (lsd.batch_decode, ROWS),
             (lambda x: lsd.decode(ROWS[1], llrs=x), priors), (lambda x: lsd.batch_decode(ROWS, llrs=x), np.ones((5, 5))),
             (lambda x: ldpc.BpDecoder(x, channel_probs=priors).batch_decode(ROWS), H),
             (lambda x: ldpc.BpDecoder(H, channel_probs=priors, logical_observables=x).batch_decode(ROWS), H)]
    for name, update in (("channel_probs", bp.update_channel_probs), ("channel_llrs", bp.update_llrs)):
        calls += [(lambda x, name=name: ldpc.BpDecoder(H, **{name: x}).channel_llrs, priors),
                  (lambda x, update=update: update(x) or bp.channel_llrs, priors)]
    for decoder, rows in ((matrix, ROWS), (higher, ROWS), (window, shots), (ldpc.Vibe(circuit), shots),
                          (ldpc.Vibe(circuit, method="full"), shots)):
        calls += [(call, rows.astype(kind)[part]) for kind in (np.uint8, bool, np.int64)
                  for call, part in ((decoder.decode, 1), (decoder.batch_decode, ...))]
        calls.append((lambda x, decoder=decoder: decoder.batch_decode(x, bit_packed=True), np.packbits(rows, axis=1, bitorder="little")))
    for call, given in calls:
        np.testing.assert_array_equal(call(np.ctypeslib.as_ctypes(np.ascontiguousarray(given))), call(given))


def test_a_window_and_its_stream_refuse_a_syndrome_of_the_wrong_width() -> None:
    circuit = surface_circuit(rounds=4)
    decoder = ldpc.Vibe(circuit, window=2, method="full", max_iterations=3)
    with pytest.raises(ValueError):
        decoder.batch_decode(np.zeros((2, circuit.num_detectors + 1), np.uint8))
    stream = decoder.start_stream(1)
    with pytest.raises(ValueError):
        stream.push_round(stream.next_round, np.zeros((1, len(stream.next_rows) + 1), np.uint8))


@pytest.mark.parametrize("options", ({}, dict(ensemble_size=8), dict(window=2), dict(method="full")), ids=str)
def test_every_form_of_one_shot_of_a_circuit_reads_the_same(options: dict) -> None:
    """The array itself where it is a contiguous uint8 or bool row, any other form converted; each answer a new array."""
    dem = both_sides_dem(1.2e-2) if "ensemble_size" in options else surface_circuit(p=2e-2).detector_error_model()
    decoder = ldpc.Vibe(dem, **options)  # with eight paths, a decoder of two halves
    shots = np.uint8(dem.compile_sampler(seed=4).sample(100)[0])
    shots = shots[np.argsort(~decoder.batch_decode(shots).any(axis=1))][:12]  # those that flip an observable come first
    shots[0] = 0
    expected = decoder.batch_decode(shots, num_threads=1)
    assert expected.any()

    class Row(np.ndarray):
        pass

    kept = []
    for shot, want in zip(shots, expected):
        frozen = shot.copy()
        frozen.setflags(write=False)
        for form in (shot, frozen, shot.astype(bool), (2 * shot).view(bool), np.repeat(shot, 2)[::2], shot[::-1].copy()[::-1],
                     np.repeat(shot.astype(bool), 3)[::3], shot.astype(np.int64), shot.astype(">i4"), shot.view(Row),
                     shot.tolist()):
            before = np.array(form)
            for threads in (1, 0):
                got = decoder.decode(form, num_threads=threads)
                assert type(got) is np.ndarray and got.dtype == np.uint8 and got.flags.writeable
                np.testing.assert_array_equal(got, want)
                got ^= 1  # the caller's own memory
                kept.append((got, want ^ 1))
            np.testing.assert_array_equal(np.array(form), before)
        above, outside = shot.copy(), shot.astype(np.int64)
        above[0], outside[0] = 2, 256
        for refused in (above, outside, shot[1:], np.r_[shot, shot[:1]], shot.astype(bool)[1:], shot[1:].tolist(), shots,
                        np.zeros((), np.uint8), shot.astype(np.float32)):
            with pytest.raises((ValueError, TypeError)):
                decoder.decode(refused)
        np.testing.assert_array_equal(decoder.decode(shot), want)
    for width in (255, 256, 257):  # a short correction is copied, a long one is the decoder's own buffer
        shot = np.arange(width, dtype=np.uint8) % 3 % 2
        kept += [(ldpc.BpDecoder(np.eye(width, dtype=np.uint8), channel_probs=0.1).decode(shot), shot)]
    gc.collect()
    for got, want in kept:
        np.testing.assert_array_equal(got, want)


@pytest.mark.skipif("cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="optional CUDA build is disabled")
def test_a_cuda_batch_is_read_or_refused_alike_in_every_layout_and_by_every_owner(tmp_path: Path) -> None:
    decoder = build("BpDecoder@f32", backend="cuda", logical_observables=np.array([[1, 0, 0, 0, 0]], np.uint8))
    want = ("rows", decoder.batch_decode(ROWS).tolist())
    for case, batch, refusal in batches():
        for form, given in forms(batch, tmp_path / f"{case}.npy").items():
            got = outcome(lambda: decoder.batch_decode(given))
            assert got == want if refusal is None else got[0] in (ValueError, RuntimeError) and got[1] == refusal, (case, form)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/statm")
@pytest.mark.skipif(any(name in os.environ.get("LD_PRELOAD", "") for name in ("asan", "tsan")),
                    reason="a preloaded sanitizer runtime maps its own memory under the address-space limit")
def test_a_row_that_memory_cannot_hold_twice_is_refused_and_the_process_lives() -> None:
    child = textwrap.dedent("""
        import resource, numpy as np, ldpc
        decoder = ldpc.BpDecoder(np.array([[1, 1, 0], [0, 1, 1]], np.uint8), channel_probs=[.1, .2, .05], max_iterations=3)
        row = np.zeros(1 << 28, np.uint8)  # of a wrong length
        used = int(open('/proc/self/statm').read().split()[0]) * resource.getpagesize()
        resource.setrlimit(resource.RLIMIT_AS, (used + (64 << 20), resource.getrlimit(resource.RLIMIT_AS)[1]))
        try:
            decoder.decode(row)
        except TypeError:
            print("refused")
    """)
    result = subprocess.run([sys.executable, "-c", child], capture_output=True, text=True, timeout=120)
    assert (result.returncode, result.stdout.strip()) == (0, "refused"), result.stderr[-400:]


@pytest.mark.parametrize("precision,error", [("f32", MemoryError), ("i16", ValueError)])
def test_a_batch_of_more_rows_than_an_array_can_hold_is_refused(precision: str, error) -> None:
    decoder = ldpc.BpDecoder(ldpc.PCM(0, 0, [0], []), channel_llrs=[], precision=precision,
                             logical_observables=np.empty((1, 0), np.uint8))
    rows = np.lib.stride_tricks.as_strided(np.empty(0, np.uint8), (np.iinfo(np.intp).max // 4 + 1, 0), (0, 0), writeable=False)
    with pytest.raises(error):
        decoder.batch_decode(rows, num_threads=1)
