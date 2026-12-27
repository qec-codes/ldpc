"""Large LSD clusters on the device.

Every CUDA LSD route runs each cluster's growth and elimination to completion, as the CPU's LSD-0 does. At noise
rates up to 10 % (clusters that merge across most of the matrix) and on arbitrary, possibly inconsistent,
syndromes, the device correction equals the CPU's, satisfies every consistent syndrome and repeats exactly. The
compact coefficient arena restarts an overflowing shot in the dense slot from its untouched inputs, so its answer
is the dense one.
"""

import numpy as np
import pytest
stim = pytest.importorskip("stim")
import ldpc  # noqa: E402
from _circuits import circuit as packaged_circuit, circuit_syndromes, raw_matrices, surface_circuit
from _helpers import EnsembleBpLsdDecoder, rows_and_flags  # noqa: E402

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="CUDA build required")


def satisfied_rows(h, corrections, syndromes):
    return np.all((corrections.astype(np.int64) @ h.T.astype(np.int64)) % 2 == syndromes, axis=1)


def corrections(decoder, syndromes):
    """Correction rows of a batch."""
    return np.asarray(decoder.batch_decode(syndromes))


@pytest.mark.parametrize("p", [0.02, 0.05, 0.10])
def test_bp_lsd_at_high_noise_is_the_cpu_answer_and_satisfies_every_shot(p):
    circuit = surface_circuit(5, basis="x", p=p)
    raw = raw_matrices(circuit.detector_error_model(decompose_errors=False))
    h, priors = raw.check_matrix, raw.channel_probs
    syndromes = circuit_syndromes(circuit, 256, 3110700 + int(p * 100))
    # The layer order is named: an omitted one is inferred differently on the two backends.
    options = dict(channel_probs=priors, max_iterations=5, schedule="SerialHorizontalCheckwise", layered=False)
    # Both hand LSD the final posteriors: the clusters under test, not the history.
    cuda = ldpc.BpLsdDecoder(h, backend="cuda", chunk_shots=64, llr_history="final", **options)
    cpu = ldpc.BpLsdDecoder(h, llr_history="final", **options)
    device = corrections(cuda, syndromes)
    assert satisfied_rows(h, device, syndromes).all()
    np.testing.assert_array_equal(device, corrections(cpu, syndromes))
    np.testing.assert_array_equal(device, corrections(cuda, syndromes))
    # One shot at a time takes the single-shot solve width; the answer is unchanged.
    for shot in range(0, 256, 37):
        np.testing.assert_array_equal(np.asarray(cuda.decode(syndromes[shot])), device[shot])


def test_ensemble_lsd_at_high_noise_is_the_cpu_answer():
    circuit = surface_circuit(5, basis="x", p=0.05)
    raw = raw_matrices(circuit.detector_error_model(decompose_errors=False))
    h, priors = raw.check_matrix, raw.channel_probs
    syndromes = circuit_syndromes(circuit, 128, 3110705)
    options = dict(channel_probs=priors, max_iterations=4, ensemble_size=2, layered=False, seed=5, member_cutoff="complete_round")
    cuda = EnsembleBpLsdDecoder(h, backend="cuda", chunk_shots=32, **options)
    cpu = EnsembleBpLsdDecoder(h, **options)
    device = corrections(cuda, syndromes)
    assert satisfied_rows(h, device, syndromes).all()
    np.testing.assert_array_equal(device, corrections(cpu, syndromes))


@pytest.mark.parametrize("density", [0.05, 0.5])
def test_standalone_lsd_on_arbitrary_syndromes_is_the_cpu_answer(density):
    # A code with dependent checks: arbitrary syndromes include inconsistent ones,
    # which exhaust every frontier and take the global column-basis fallback.
    raw = raw_matrices(packaged_circuit("bb72_uniform_d6_p1e-3_xz").detector_error_model(decompose_errors=False))
    h, priors = raw.check_matrix, raw.channel_probs
    rng = np.random.default_rng(3110772)
    syndromes = (rng.random((6, h.shape[0])) < density).astype(np.uint8)
    syndromes[2], syndromes[5] = h[:, 0], 0  # two that a correction satisfies, in chunks with others
    cuda = ldpc.LsdDecoder(h, channel_probs=priors, backend="cuda", chunk_shots=2)
    cpu = ldpc.LsdDecoder(h, channel_probs=priors)
    reference = corrections(cpu, syndromes)
    satisfied = satisfied_rows(h, reference, syndromes)
    assert satisfied[[2, 5]].all() and not satisfied.all()
    for decoder in (cpu, cuda, cuda):
        rows, proved = rows_and_flags(decoder.batch_decode(syndromes, details=True))
        np.testing.assert_array_equal(rows, reference)
        np.testing.assert_array_equal(proved, satisfied)


def test_a_check_past_the_first_warp_of_a_column_still_stops_a_certified_wave():
    # z joins checks 0 and 40, so the next wave has two row minima and the candidates t0, t1, g. Only t0's checks
    # 32..39 expose u, dearer than t0 and cheaper than t1: the wave must stop after t0. t1 = t0 + u, so reading
    # t1 before u would swap the correction's columns.
    h = np.eye(48, 54, 6, dtype=np.uint8)
    t0, u, t1, w, z, g = range(6)
    h[0:40, t0] = 1
    h[32:40, u] = 1
    h[0:32, t1] = 1
    h[1:32, w] = 1
    h[[0, 40], z] = 1
    h[[40, 41], g] = 1
    priors = np.array([0.30, 0.28, 0.26, 0.24, 0.40, 0.22] + [0.01] * 48)
    syndromes = np.zeros((1, 48), dtype=np.uint8)
    syndromes[0, 0] = 1
    device = corrections(ldpc.LsdDecoder(h, channel_probs=priors, precision="f32", backend="cuda"), syndromes)
    np.testing.assert_array_equal(device, corrections(ldpc.LsdDecoder(h, channel_probs=priors, precision="f32"), syndromes))
    assert device[0].nonzero()[0].tolist() == [t0, u, w]


def test_compact_arena_overflow_restarts_in_the_dense_slot():
    circuit = surface_circuit(5, basis="x", p=0.05)
    raw = raw_matrices(circuit.detector_error_model(decompose_errors=False))
    h, priors = raw.check_matrix, raw.channel_probs
    syndromes = circuit_syndromes(circuit, 96, 3110706)
    options = dict(channel_probs=priors, max_iterations=3, schedule="SerialHorizontalCheckwise",
                   layered=False, backend="cuda", chunk_shots=32)
    dense = ldpc.BpLsdDecoder(h, **options)
    compact = ldpc.BpLsdDecoder(h, _lsd_local_columns=4, _lsd_local_rows=4, _lsd_overflow_slots=2, **options)
    expected = corrections(dense, syndromes)
    assert satisfied_rows(h, expected, syndromes).all()
    np.testing.assert_array_equal(corrections(compact, syndromes), expected)
