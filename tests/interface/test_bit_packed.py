"""``batch_decode(..., bit_packed=True)`` on every decoder: Stim's b8 rows in, rows of the same format out.

The reference is the ordinary call on the same shots, one byte a bit: the packed call returns its rows, packed, and its
details, whatever the layout of the caller's array and the unused bits of a last byte.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _circuits import both_sides_dem, circuit
from _helpers import decoder_named, process_scalar_capped

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

BP_FAMILIES = ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder", "EnsembleBpDecoder", "EnsembleBpLsdDecoder",
               "EnsembleBpOsdDecoder")


def pack(rows) -> np.ndarray:
    return np.packbits(np.asarray(rows, np.uint8), axis=1, bitorder="little")


def assert_packed_as_bytes(decoder, syndromes: np.ndarray, threads=(1, 3)) -> None:
    """The packed call against the ordinary one, from rows with set unused bits in a wider read-only array."""
    packed = pack(syndromes)
    width = packed.shape[1]
    storage = np.full((len(packed), width + 3), 173, np.uint8)
    storage[:, :width] = packed
    if syndromes.shape[1] % 8:
        storage[:, width - 1] |= np.uint8(0xFF << syndromes.shape[1] % 8 & 0xFF)
    before, storage.flags.writeable = storage.copy(), False
    for count in threads:
        rows, details = decoder.batch_decode(syndromes, num_threads=count, details=True)
        actual, flags = decoder.batch_decode(storage[:, :width], num_threads=count, details=True, bit_packed=True)
        assert actual.dtype == np.uint8 and actual.flags.c_contiguous
        np.testing.assert_array_equal(actual, pack(rows))
        for field in ("converged", "iterations", "route", "selected_member"):
            np.testing.assert_array_equal(getattr(flags, field), getattr(details, field), err_msg=field)
        np.testing.assert_array_equal(decoder.batch_decode(packed, num_threads=count, bit_packed=True), actual)
    np.testing.assert_array_equal(storage, before)
    for layout in (np.asfortranarray(packed), packed[::-1].copy()[::-1], np.repeat(packed, 2, axis=1)[:, ::2]):
        np.testing.assert_array_equal(decoder.batch_decode(layout, bit_packed=True), actual)
    assert decoder.batch_decode(packed[:0], bit_packed=True).shape == (0, actual.shape[1])
    np.testing.assert_array_equal(decoder.batch_decode(packed[-1:], bit_packed=True), actual[-1:])


@pytest.mark.parametrize("family,axis,precision", [
    (family, axis, precision) for family in BP_FAMILIES
    for axis in ("SerialHorizontalCheckwise", "SerialVerticalBitwise") for precision in ("f32", "f64", "i16", "i8")
] + [(solver, None, precision) for solver in ("LsdDecoder", "OsdDecoder") for precision in ("f32", "f64")])
def test_a_matrix_decoder(family, axis, precision) -> None:
    """Corrections of 17 bits, and predictions of 70 observables."""
    rng = np.random.default_rng(3201)
    checks, bits = 9, 17
    matrix = np.hstack([np.eye(checks, dtype=np.uint8), rng.integers(0, 2, (checks, bits - checks), dtype=np.uint8)])
    keywords = dict(channel_probs=[0.1] * bits, precision=precision)
    if axis is not None:
        keywords.update(max_iterations=2, schedule=getattr(ldpc.BpSchedule, axis), layered=False)
    if family.startswith("Ensemble"):
        keywords.update(ensemble_size=2, seed=19)
        if precision == "i16" and ldpc.simd_backend() == "scalar" and not process_scalar_capped():
            pytest.skip("this build has no int16 ensemble lanes")
    syndromes = rng.integers(0, 2, (65, checks), dtype=np.uint8)
    syndromes[:9] = 0
    for observables in ({}, {"logical_observables": rng.integers(0, 2, (70, bits), dtype=np.uint8)}):
        assert_packed_as_bytes(decoder_named(family)(matrix, **keywords, **observables), syndromes)


@pytest.mark.parametrize("cls", [ldpc.LsdDecoder, ldpc.OsdDecoder])
def test_a_solver_with_ratios_of_each_shot(cls) -> None:
    rng = np.random.default_rng(3205)
    matrix = np.hstack([np.eye(9, dtype=np.uint8), rng.integers(0, 2, (9, 8), dtype=np.uint8)])
    decoder = cls(matrix, channel_probs=[0.1] * 17)
    syndromes, llrs = rng.integers(0, 2, (20, 9), dtype=np.uint8), rng.normal(2, 2, (20, 17))
    rows, details = decoder.batch_decode(syndromes, llrs=llrs, details=True)
    actual, flags = decoder.batch_decode(pack(syndromes), llrs=llrs, details=True, bit_packed=True)
    np.testing.assert_array_equal(actual, pack(rows))
    np.testing.assert_array_equal(flags.converged, details.converged)


#: One decoder for each batch entry a circuit reaches, with the circuit and the keywords.
CIRCUIT_DOORS = {
    "sectors": ("surface_uniform_d3_x_p1e-3", {}),
    "sectors, 12 observables": ("bb72_uniform_d6_p1e-3_xz", {}),
    "sectors, float": ("superdense_uniform_d3_p1e-3", {"precision": "f32", "ensemble_size": 3}),
    "sectors, four paths": ("superdense_uniform_d5_p1e-3", {"ensemble_size": 4}),
    "window": ("surface_uniform_d5_x_p1e-3", {"window": 3, "commit": 2}),
    "window over every round": ("surface_uniform_d3_x_p1e-3", {"window": 40}),
    "window, whole matrix": ("superdense_uniform_d3_p1e-3", {"method": "full", "window": 3, "max_iterations": 5}),
    "whole matrix": ("superdense_uniform_d3_p1e-3", {"method": "full", "max_iterations": 5}),
}


@pytest.mark.parametrize("door", CIRCUIT_DOORS)
def test_a_circuit_decoder(door) -> None:
    """The shots of the circuit at ten times its noise, some of them without a detection event."""
    name, keywords = CIRCUIT_DOORS[door]
    problem = circuit(name, rounds=2 if name.startswith("bb72") else None, p="0.01")
    events = problem.compile_detector_sampler(seed=5).sample(300, separate_observables=True)[0].astype(np.uint8)
    events[40:80] = 0
    assert_packed_as_bytes(ldpc.Vibe(problem, **keywords), events)


@pytest.mark.parametrize("count", [1, 7, 8, 9, 65])
def test_the_bits_of_the_last_byte(count) -> None:
    """An error a detector, each with an observable of its own: the predictions are the detection events."""
    stim = pytest.importorskip("stim")
    dem = stim.DetectorErrorModel("\n".join(f"error(0.1) D{bit} L{bit}" for bit in range(count)))
    decoders = [ldpc.Vibe(dem, method="full", max_iterations=2), ldpc.BpOsdDecoder(dem, max_iterations=2)]
    if count > 1:
        partition = [bit % 2 for bit in range(count)]
        decoders += [ldpc.Vibe(dem, partition=partition), ldpc.Vibe(dem, partition=partition, precision="f64"),
                     ldpc.Vibe(dem, method="full", max_iterations=2, detector_rounds=range(count), window=2, commit=1)]
    ones = np.full((33, (count + 7) // 8), 0xFF, np.uint8)
    expected = ones.copy()
    expected[:, -1] = 0xFF >> -count % 8
    for decoder in decoders:
        for shots in (0, 1, 8, 33):
            np.testing.assert_array_equal(decoder.batch_decode(ones[:shots], bit_packed=True), expected[:shots])


@pytest.mark.parametrize("flips", ["", " L{0}"])
def test_errors_of_fixed_value(flips) -> None:
    """Seventy errors, a detector each, one certain and one that never happens: corrections, or predictions of as many
    observables, are the detection events."""
    stim = pytest.importorskip("stim")
    odds = {3: 1, 5: 0}
    dem = stim.DetectorErrorModel("\n".join(f"error({odds.get(bit, 0.1)}) D{bit}" + flips.format(bit) for bit in range(70)))
    events = np.random.default_rng(7).integers(0, 2, (33, 70), dtype=np.uint8)
    events[:, 3], events[:, 5] = 1, 0
    decoder = ldpc.Vibe(dem, partition=[bit % 2 for bit in range(70)], proof="syndrome")
    np.testing.assert_array_equal(decoder.batch_decode(pack(events), bit_packed=True), pack(events))
    assert_packed_as_bytes(decoder, events)
    assert_packed_as_bytes(decoder, 1 - events)


def test_unused_bits_give_an_empty_shot_no_work() -> None:
    """A row whose set bits all lie beyond the 18 detectors is answered as an empty shot: no tile is decoded."""
    decoder = ldpc.Vibe(circuit("superdense_uniform_d3_p1e-3"))
    rows = np.zeros((40, 3), np.uint8)
    rows[:, -1] = 0xFC
    assert not decoder.batch_decode(rows, bit_packed=True).any()
    assert decoder.counters["tiles"] == 0


def test_two_halves_xor_their_packed_rows() -> None:
    dem = both_sides_dem()
    decoder = ldpc.Vibe(dem, ensemble_size=7)
    assert type(decoder).__name__ == "_SectorHalvesDecoder"
    assert_packed_as_bytes(decoder, dem.compile_sampler(seed=11).sample(200)[0].astype(np.uint8))


@pytest.mark.parametrize("keywords", [{}, {"window": 3, "commit": 2}, {"method": "full", "max_iterations": 5}])
def test_what_the_packed_call_refuses(keywords) -> None:
    problem = circuit("surface_uniform_d3_x_p1e-3")
    decoder = ldpc.Vibe(problem, **keywords)
    rows = np.zeros((4, (problem.num_detectors + 7) // 8), np.uint8)
    form = "^bit_packed=True needs a two-dimensional uint8 array, eight bits to a byte$"
    for wrong in (rows.astype(np.int16), rows.astype(bool), rows.tolist(), rows[0]):
        with pytest.raises(ValueError, match=form):
            decoder.batch_decode(wrong, bit_packed=True)
    width = rows.shape[1]
    for wrong in (np.zeros((4, width + 1), np.uint8), rows[:, 1:], np.zeros((0, 1), np.uint8)):
        with pytest.raises(ValueError, match=rf"^bit_packed syndromes of \d+ bits have {width} bytes a shot, not "):
            decoder.batch_decode(wrong, bit_packed=True)
    with pytest.raises(ValueError, match="syndrome"):  # without the word the rows are too short
        decoder.batch_decode(rows)


@pytest.fixture
def host_headroom():
    """Set the host preflight's headroom (``ldpc._core._set_host_headroom_for_testing``); restored afterwards."""
    yield ldpc._core._set_host_headroom_for_testing
    ldpc._core._set_host_headroom_for_testing(None)


@pytest.mark.parametrize("family,precision", [("BpDecoder", "f32"), ("BpDecoder", "i8"), ("BpLsdDecoder", "f64"),
                                              ("EnsembleBpOsdDecoder", "f32")])
def test_a_matrix_decoder_prices_its_byte_rows_before_it_makes_them(host_headroom, family, precision) -> None:
    """One byte short refuses with a MemoryError that names the batch that fits; that batch decodes."""
    rng = np.random.default_rng(3209)
    checks, bits, shots = 11, 23, 37
    matrix = np.hstack([np.eye(checks, dtype=np.uint8), rng.integers(0, 2, (checks, bits - checks), dtype=np.uint8)])
    seed = {"ensemble_size": 2, "seed": 29} if family.startswith("Ensemble") else {}
    decoder = decoder_named(family)(matrix, precision=precision, channel_probs=[0.08] * bits, max_iterations=3, **seed)
    packed = pack(rng.integers(0, 2, (shots, checks), dtype=np.uint8))
    expected = decoder.batch_decode(packed, num_threads=1, bit_packed=True)
    host_headroom(0)
    with pytest.raises(MemoryError, match="not even one shot fits") as refused:
        decoder.batch_decode(packed, num_threads=1, bit_packed=True)
    growth = int(str(refused.value).split(" needs ")[1].split(" ")[0])
    assert growth % shots == 0 and growth // shots in (checks + bits, bits), str(refused.value)
    host_headroom(growth - 1)
    with pytest.raises(MemoryError, match=f"decode at most {shots - 1} shots a call"):
        decoder.batch_decode(packed, num_threads=1, bit_packed=True)
    np.testing.assert_array_equal(decoder.batch_decode(packed[1:], num_threads=1, bit_packed=True), expected[1:])
    host_headroom(growth)
    np.testing.assert_array_equal(decoder.batch_decode(packed, num_threads=1, bit_packed=True), expected)
