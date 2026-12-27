"""What a route reports agrees with what ran.

* The int8 cross-shot route reports its workers and chunks under ``collect_statistics``.
* ``_simd_mode=Force`` at int8 reports no floor on the active lanes, because that route has none.
* A malformed ``LDPC_SIMD_BACKEND`` raises its message and never aborts.
* Under a process cap the reasons name the cap and not the CPU.
"""

from __future__ import annotations

import numpy as np
import pytest

from _helpers import ensemble_native, EnsembleBpDecoder, force_or_skip, skip_without_forced_simd
from _subprocess import run_under_cap


_CHECKS = 24
_BITS = 48
_MEMBERS = 4
_ITERATIONS = 6
_SHOTS = 256
_SEED = 20260906


def _problem():
    rng = np.random.default_rng(_SEED)
    pcm = np.zeros((_CHECKS, _BITS), dtype=np.uint8)
    for row in range(_CHECKS):
        for column in rng.choice(_BITS, size=6, replace=False):
            pcm[row, column] = 1
    probs = [0.02] * _BITS
    syndromes = rng.integers(0, 2, size=(_SHOTS, _CHECKS), dtype=np.uint8)
    # A batch of all-zero syndromes takes a different route; make sure most
    # shots carry weight.
    syndromes[0] = 0
    return pcm, probs, np.ascontiguousarray(syndromes)


def _ensemble(precision: str, simd_mode):
    pcm, probs, syndromes = _problem()
    options = dict(
        problem=pcm,
        channel_probs=probs,
        ensemble_size=_MEMBERS,
        max_iterations=_ITERATIONS,
        precision=precision,
        collect_statistics=True,
        seed=_SEED,
    )
    if simd_mode == ensemble_native.SerialEnsembleSimdMode.Force:
        decoder = force_or_skip(EnsembleBpDecoder, **options)
    else:
        decoder = EnsembleBpDecoder(_simd_mode=simd_mode, **options)
    return decoder, syndromes


@pytest.mark.parametrize("simd_mode", ("Force", "Auto"))
def test_the_int8_cross_shot_route_publishes_its_partition(
    simd_mode: str,
) -> None:
    """The int8 route has no batch report of its own and builds the record of its partition itself."""
    decoder, syndromes = _ensemble(
        "i8", getattr(ensemble_native.SerialEnsembleSimdMode, simd_mode))
    decoder.batch_decode(syndromes, num_threads=4)
    counters = decoder.counters
    if counters["selected_backend"] == ensemble_native.SerialEnsembleBackend.Scalar:
        pytest.skip("no int8 cross-shot engine is reachable in this process")
    assert counters["executed_chunks"] >= 1
    assert counters["effective_workers"] > 0
    assert counters["effective_workers_min"] > 0
    assert counters["effective_workers_min"] <= counters["effective_workers"]


def test_forced_int8_does_not_publish_a_lane_floor_fallback() -> None:
    """The floor belongs to the float route; int8 under ``Force`` runs its single-shot object."""
    decoder, syndromes = _ensemble("i8", ensemble_native.SerialEnsembleSimdMode.Force)
    decoder.decode(syndromes[1].tolist())
    reason = str(decoder.counters["auto_fallback_reason"])
    assert "forced SIMD floor" not in reason, (
        f"the int8 single-shot route published a floor fallback: {reason!r}"
    )


def test_a_cross_shot_batch_names_the_call_shape_for_the_within_shot_devices(
) -> None:
    """A cross-shot batch gives a reason in ``node_lane_decline_reason``, because the node lane runs one shot."""
    decoder, syndromes = _ensemble(
        "f32", ensemble_native.SerialEnsembleSimdMode.Force)
    decoder.batch_decode(syndromes, num_threads=4)
    counters = decoder.counters
    if counters["adopted_shots"] == 0:
        pytest.skip("no cross-shot route ran in this process")
    assert str(counters["node_lane_decline_reason"]) != ""


_MALFORMED_CONSTRUCTION = """
import numpy as np
import ldpc
pcm = np.eye(4, dtype=np.uint8)
ldpc._native_core._BpDecoderI16(
    pcm=pcm, channel_probs=[0.1, 0.1, 0.1, 0.1], max_iterations=2)
"""


def test_a_malformed_process_cap_raises_on_the_direct_route() -> None:
    """``AVX2`` is malformed, because the words are lower case. The exit code is compared exactly, so an abort fails."""
    result = run_under_cap("AVX2", _MALFORMED_CONSTRUCTION)
    assert result.returncode == 1, (
        f"expected a raised diagnostic, got exit {result.returncode}"
    )
    assert (
        "LDPC_SIMD_BACKEND must be one of: avx512, avx2, scalar, off"
        in result.stderr
    )


_CAPPED_BATCH = """
import numpy as np
import ldpc
from _helpers import ensemble_native
rng = np.random.default_rng(20260906)
pcm = np.zeros((24, 48), dtype=np.uint8)
for row in range(24):
    for column in rng.choice(48, size=6, replace=False):
        pcm[row, column] = 1
syndromes = np.ascontiguousarray(
    rng.integers(0, 2, size=(128, 24), dtype=np.uint8))
decoder = ldpc._EnsembleBpDecoder(
    problem=pcm, channel_probs=[0.02] * 48, ensemble_size=4, max_iterations=6,
    precision='f32', _simd_mode=ensemble_native.SerialEnsembleSimdMode.Auto,
    collect_statistics=True, seed=20260906)
decoder.batch_decode(syndromes, num_threads=4)
print(repr(str(decoder.counters['auto_fallback_reason'])))
"""


def test_a_capped_process_names_the_cap_and_not_the_cpu() -> None:
    """A CPU with AVX2 in a process capped to scalar: the sentence must name the cap as a cause."""
    skip_without_forced_simd()
    result = run_under_cap("scalar", _CAPPED_BATCH)
    assert result.returncode == 0, result.stderr
    reason = result.stdout.strip()
    if reason in ("''", '""'):
        pytest.skip("this process published no fallback reason")
    assert "LDPC_SIMD_BACKEND" in reason, (
        f"a capped process blamed something other than the cap: {reason}"
    )
