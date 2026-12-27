"""``batch_decode(..., bit_packed=True)`` on CUDA: the rows and details of the ordinary call, over several chunks."""
import re

import numpy as np
import pytest
import ldpc
from _circuits import circuit
from _helpers import decoder_named
from test_bit_packed import CIRCUIT_DOORS, assert_packed_as_bytes, pack

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"],
    reason="optional CUDA build is disabled",
)


def assert_batches(decoder, syndromes: np.ndarray) -> None:
    assert_packed_as_bytes(decoder, syndromes, threads=(0, 1))  # a CUDA window refuses another count


def assert_single_shots(decoder, syndromes: np.ndarray) -> None:
    """One shot a call, the forms in turns: the packed call keeps the all-zero answer, which then serves both."""
    for shot in range(len(syndromes)):
        calls = [lambda: decoder.batch_decode(pack(syndromes[shot:shot + 1]), bit_packed=True),
                 lambda: pack(decoder.batch_decode(syndromes[shot:shot + 1]))]
        first, second = (call() for call in calls[::-1 if shot % 2 else 1])
        np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("family,precision", [
    (family, precision)
    for family in ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder", "EnsembleBpDecoder",
                   "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder", "LsdDecoder", "OsdDecoder")
    for precision in ("f32", "f64", "i16", "i8")
    if family not in ("LsdDecoder", "OsdDecoder") or precision in ("f32", "f64")
])
def test_a_matrix_decoder(family, precision):
    """Corrections of 17 bits, and predictions of 1 and of 70 observables, in chunks of 16 shots."""
    rng = np.random.default_rng(451)
    matrix = np.hstack([np.eye(9, dtype=np.uint8), rng.integers(0, 2, (9, 8), dtype=np.uint8)])
    options = dict(backend="cuda", precision=precision, channel_probs=[0.1] * 17, chunk_shots=16)
    if family not in ("LsdDecoder", "OsdDecoder"):
        options.update(max_iterations=2, schedule="SerialHorizontalCheckwise")
    if family.startswith("Ensemble"):
        options.update(ensemble_size=2, layered=False, member_cutoff="complete_round")
    syndromes = rng.integers(0, 2, (65, 9), dtype=np.uint8)
    syndromes[:9] = 0
    for observables in (None, 1, 70):
        logical = {} if observables is None else {
            "logical_observables": rng.integers(0, 2, (observables, 17), dtype=np.uint8)}
        decoder = decoder_named(family)(matrix, **options, **logical)
        assert_batches(decoder, syndromes)
        assert_single_shots(decoder, syndromes[6:14])


@pytest.mark.parametrize("cls", [ldpc.LsdDecoder, ldpc.OsdDecoder])
def test_a_solver_with_ratios_of_each_shot(cls):
    rng = np.random.default_rng(3205)
    matrix = np.hstack([np.eye(9, dtype=np.uint8), rng.integers(0, 2, (9, 8), dtype=np.uint8)])
    decoder = cls(matrix, channel_probs=[0.1] * 17, backend="cuda")
    syndromes, llrs = rng.integers(0, 2, (20, 9), dtype=np.uint8), rng.normal(2, 2, (20, 17))
    rows, details = decoder.batch_decode(syndromes, llrs=llrs, details=True)
    actual, flags = decoder.batch_decode(pack(syndromes), llrs=llrs, details=True, bit_packed=True)
    np.testing.assert_array_equal(actual, pack(rows))
    np.testing.assert_array_equal(flags.converged, details.converged)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("door", CIRCUIT_DOORS)
def test_a_circuit_decoder(door, streaming):
    name, keywords = CIRCUIT_DOORS[door]
    problem = circuit(name, p="0.01")
    events = problem.compile_detector_sampler(seed=5).sample(300, separate_observables=True)[0].astype(np.uint8)
    events[40:80] = 0
    decoder = ldpc.Vibe(problem, backend="cuda", chunk_shots=128, stream_chunks=streaming, **keywords)
    assert_batches(decoder, events)
    assert_single_shots(decoder, events[34:46])


@pytest.mark.parametrize("keywords", [{}, {"window": 3}, {"window": 40}])
def test_likely_faults_and_detectors_in_any_order(keywords):
    """Faults above probability 1/2 flip a detector and two of twelve observables of every shot, the empty ones too.
    The detectors of a round lie apart."""
    model = circuit("surface_uniform_d3_x_p1e-3", p="0.01").detector_error_model().flattened()
    order = np.random.default_rng(3).permutation(model.num_detectors)
    text = re.sub(r"D(\d+)", lambda found: f"D{order[int(found[1])]}", str(model))
    dem = type(model)(f"{text}\nerror(0.8) D0 L0\nerror(0.9) L11")
    events = dem.compile_sampler(seed=9).sample(150)[0].astype(np.uint8)
    events[:20] = 0
    decoder = ldpc.Vibe(dem, backend="cuda", chunk_shots=64, **keywords)
    assert decoder.batch_decode(events)[:, 11].all()
    assert_batches(decoder, events)
    assert_single_shots(decoder, events[16:24])


@pytest.mark.parametrize("window", [{}, {"window": 3}, {"window": 40}])
@pytest.mark.parametrize("family", ["Vibe", "BpDecoder", "BpLsdDecoder"])
def test_the_corrections_of_a_circuit(family, window):
    """Without observables the rows are corrections."""
    noisy = circuit("superdense_uniform_d3_p1e-3", p="0.01")
    problem = type(noisy)("\n".join(line for line in str(noisy).splitlines() if "OBSERVABLE_INCLUDE" not in line))
    events = problem.compile_detector_sampler(seed=7).sample(150).astype(np.uint8)
    events[:20] = 0
    options = {} if family == "Vibe" else {"max_iterations": 2}
    decoder = getattr(ldpc, family)(problem, backend="cuda", chunk_shots=64, **options, **window)
    assert decoder.batch_decode(events[:1]).shape[1] > problem.num_detectors
    assert_batches(decoder, events)
    assert_single_shots(decoder, events[17:23])


@pytest.mark.parametrize("keywords", [{}, {"window": 3, "commit": 2}, {"method": "full", "max_iterations": 5}])
def test_what_the_packed_call_refuses(keywords):
    problem = circuit("surface_uniform_d3_x_p1e-3")
    decoder = ldpc.Vibe(problem, backend="cuda", **keywords)
    rows = np.zeros((4, (problem.num_detectors + 7) // 8), np.uint8)
    for wrong in (rows.astype(np.int16), rows.astype(bool), rows[0]):
        with pytest.raises(ValueError, match="^bit_packed=True needs a two-dimensional uint8 array"):
            decoder.batch_decode(wrong, bit_packed=True)
    with pytest.raises(ValueError, match="bytes a shot, not"):
        decoder.batch_decode(rows[:, 1:], bit_packed=True)
    with pytest.raises(ValueError, match="num_threads must be non-negative"):
        decoder.batch_decode(rows, num_threads=-1, bit_packed=True)


def test_cuda_repair_byte_budget_readback_and_refusal():
    h = np.eye(9, dtype=np.uint8)
    for family in (ldpc.LsdDecoder, ldpc.OsdDecoder):
        decoder = family(h, backend="cuda", channel_probs=[0.1] * 9,
                         repair_memory=64 * 1024)
        assert decoder.repair_workspace_budget_bytes == 64 * 1024
        actual = decoder.batch_decode(np.ones((17, 9), dtype=np.uint8))
        np.testing.assert_array_equal(actual, np.ones((17, 9), dtype=np.uint8))
        with pytest.raises(ValueError, match="repair_memory"):
            family(h, backend="cuda", channel_probs=[0.1] * 9, repair_memory=-1)
