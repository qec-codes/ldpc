"""CUDA logical output is the GF(2) projection of the same owner's physical output.

Two observables of about 150 columns each push the projection onto its
warp-per-row branch; every output form is checked against ``L @ physical``.
"""
import numpy as np
import pytest
import ldpc
from test_cuda_device_input import DeviceArray, cuda  # noqa: F401  (fixture)
from _helpers import decoder_named, ensemble_native, packed_logical  # noqa: E402

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="CUDA build required")

CHECKS, BITS, SHOTS = 120, 400, 64
_rng = np.random.default_rng(20261005)
H = np.zeros((CHECKS, BITS), np.uint8)
for _column in range(BITS):
    H[_rng.choice(CHECKS, 3, replace=False), _column] = 1
L = np.zeros((2, BITS), np.uint8)
for _row in L:
    _row[_rng.choice(BITS, 150, replace=False)] = 1
PRIORS = _rng.uniform(0.01, 0.03, BITS)
_errors = (_rng.random((SHOTS, BITS)) < 0.02).astype(np.uint8)
S = np.vstack([_errors @ H.T % 2, np.zeros((1, CHECKS), np.uint8),
               _rng.integers(0, 2, (1, CHECKS), dtype=np.uint8), (_errors[:1] @ H.T % 2)]).astype(np.uint8)
ZERO, RANDOM = SHOTS, SHOTS + 1

HS, VS = "SerialHorizontalCheckwise", "SerialVerticalBitwise"
HC, VB = ensemble_native.SerialEnsembleAxis.HorizontalChecks, ensemble_native.SerialEnsembleAxis.VerticalBits
FORMATS = ("f32", "i8", "i16")
OWNERS = {
    "bp_lsd": ("BpLsdDecoder", {}, FORMATS),
    "m1": ("EnsembleBpDecoder", dict(ensemble_size=1, schedule=HS), FORMATS),
    "m8_h": ("EnsembleBpDecoder", dict(ensemble_size=8, schedule=HS), FORMATS),
    "m8_v": ("EnsembleBpDecoder", dict(ensemble_size=8, schedule=VS), FORMATS),
    "m1_v": ("EnsembleBpDecoder", dict(ensemble_size=1, schedule=VS), FORMATS),
    "bp_lsd_v": ("BpLsdDecoder", dict(schedule=VS), FORMATS),
    "lsd_m4": ("EnsembleBpLsdDecoder", dict(ensemble_size=4, schedule=HS), FORMATS),
    "lsd_m4_first_two": ("EnsembleBpLsdDecoder", dict(ensemble_size=4, schedule=HS, failure_aggregate="first_two"),
                         FORMATS),
    "mixed_1h7v": ("EnsembleBpLsdDecoder", dict(ensemble_size=8, axes=[HC] + [VB] * 7), FORMATS),
    "osd_m4": ("EnsembleBpOsdDecoder", dict(ensemble_size=4, schedule=HS), FORMATS),
}
CASES = [(owner, precision) for owner, (_, _, precisions) in OWNERS.items() for precision in precisions]


def make(owner, precision):
    cls, options, _ = OWNERS[owner]
    if cls.startswith("Ensemble"):
        # Each test compares two calls, so the ensembles run the deterministic
        # K-of-M cutoff, not the timing-dependent 'arrival'.
        options = dict(options, member_cutoff="complete_round")
    return decoder_named(cls)(H, backend="cuda", precision=precision, channel_probs=PRIORS,
                              logical_observables=L, max_iterations=10,
                              **options)


def projection(physical):
    return (physical.astype(np.int64) @ L.T % 2).astype(np.uint8)


def physical(decoder, rows=S):
    corrections = np.asarray(decoder.batch_decode_correction(rows))
    return corrections, np.array(decoder.batch_satisfied, dtype=bool)


@pytest.mark.parametrize("owner,precision", CASES)
def test_packed_logical_is_the_projection(owner, precision):
    decoder = make(owner, precision)
    corrections, satisfied = physical(decoder)
    packed = np.asarray(packed_logical(decoder, np.packbits(S, axis=1, bitorder="little")))
    np.testing.assert_array_equal(packed, np.packbits(projection(corrections), axis=1, bitorder="little"))
    np.testing.assert_array_equal(np.array(decoder.batch_satisfied, dtype=bool), satisfied)


@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("owner,precision", CASES)
def test_device_logical_is_the_projection_of_device_physical(cuda, owner, precision, defer):  # noqa: F811
    decoder = make(owner, precision)
    source = DeviceArray(cuda, S)
    physical_out = DeviceArray(cuda, np.zeros((len(S), BITS), np.uint8))
    logical_out = DeviceArray(cuda, np.zeros((len(S), 2), np.uint8))
    decoder.batch_decode_device_into(source, physical_out, logical=False, defer_validation=defer)
    satisfied = np.array(decoder.batch_satisfied, dtype=bool)
    decoder.batch_decode_device_into(source, logical_out, logical=True, defer_validation=defer)
    np.testing.assert_array_equal(logical_out.get(), projection(physical_out.get()))
    np.testing.assert_array_equal(np.array(decoder.batch_satisfied, dtype=bool), satisfied)


@pytest.mark.parametrize("owner,precision", CASES)
def test_batch_one_logical_is_the_projection(owner, precision):
    decoder = make(owner, precision)
    _, satisfied = physical(decoder)
    rows = [ZERO, RANDOM] + [int(i) for i in np.flatnonzero(~satisfied)[:2]] + [0]
    for row in rows:
        correction = np.asarray(decoder.decode_correction(S[row]))
        proved = bool(decoder.converged)
        np.testing.assert_array_equal(np.asarray(decoder.decode(S[row])),
                                      projection(correction[None, :])[0])
        assert bool(decoder.converged) == proved
