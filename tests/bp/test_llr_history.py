"""``llr_history``: which posteriors of a failed shot its repair receives. ``'round_minimum'``, the default, takes the least
reliable one of all iterations for each bit, ``'final'`` those of the last iteration.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import ldpc
from _circuits import surface_circuit
from _helpers import EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, skip_without_int16_object
from ldpc.dem import compile_dem
from ldpc.window import detector_rounds_from_coordinates

pytest.importorskip("stim")

CUDA = ["cuda"] if "cuda" in ldpc._decoder_support_matrix()["BpDecoder"] else []
SINGLE, PATHS = (ldpc.BpLsdDecoder, ldpc.BpOsdDecoder), (EnsembleBpLsdDecoder, EnsembleBpOsdDecoder)
RATIOS = dict(check_update="ProductSumProbabilityRatios", schedule="Flooding")


@pytest.fixture(scope="module")
def surface() -> SimpleNamespace:
    circuit = surface_circuit(5, p=0.012)
    matrices = compile_dem(circuit.detector_error_model(decompose_errors=False))
    return SimpleNamespace(
        matrix=matrices.check_matrix, given=dict(channel_probs=np.asarray(matrices.channel_probs), max_iterations=4),
        shots=circuit.compile_detector_sampler(seed=3).sample(200).astype(np.uint8),
        rounds=detector_rounds_from_coordinates(circuit, time_coordinate=2))


@pytest.mark.parametrize("backend", ["auto", *CUDA])
@pytest.mark.parametrize("precision, count", [("f32", None), ("i16", 6), ("i8", 2)])
@pytest.mark.parametrize("cls, paths", [*((cls, None) for cls in SINGLE), *((cls, paths) for cls in PATHS for paths in (1, 4))])
def test_the_default_hands_over_the_least_reliable_posteriors(surface, cls, paths, precision, count, backend) -> None:
    """Every backend gives the rows of the scalar route, in a batch and for a shot alone, and other ones than ``'final'``."""
    options = dict(surface.given, precision=precision, fractional_bits=count)
    if paths is None:
        options |= dict(layered=False)
    else:
        options |= dict(member_cutoff="complete_round", members=list(cls(surface.matrix, ensemble_size=paths, seed=11, **surface.given).members))
    omitted, named, final = (cls(surface.matrix, backend=backend, **options, **word)
                             for word in ({}, dict(llr_history="round_minimum"), dict(llr_history="final")))
    assert (omitted.llr_history, named.llr_history, final.llr_history) == ("round_minimum", "round_minimum", "final")
    rows = omitted.batch_decode(surface.shots)
    np.testing.assert_array_equal(named.batch_decode(surface.shots), rows)
    moved = np.flatnonzero((final.batch_decode(surface.shots) != rows).any(axis=1))
    assert moved.size
    if (backend, precision) != ("cuda", "f32") or paths is None:  # members in f32 round otherwise on a GPU
        np.testing.assert_array_equal(cls(surface.matrix, backend="scalar", **options).batch_decode(surface.shots), rows)
    for shot in moved[:4]:
        np.testing.assert_array_equal(omitted.decode(surface.shots[shot]), rows[shot])
    if precision == "i8" and paths is None:  # the default count of a repair in every backend
        assert cls(surface.matrix, backend=backend, **surface.given, precision=precision).fractional_bits == count


@pytest.mark.parametrize("cls, options, words", [
    *((cls, RATIOS, "ProductSumProbabilityRatios") for cls in SINGLE),
    *((cls, dict(ensemble_size=4, failure_aggregate="combined", **more), "'combined' has none") for cls in PATHS
      for more in ({}, dict(precision="i16", backend="scalar"), dict(precision="i8"), *(dict(backend=name, member_cutoff="complete_round") for name in CUDA)))])
def test_a_decoder_without_a_minimum_hands_over_the_last_posteriors_and_refuses_the_word(surface, cls, options, words) -> None:
    assert cls(surface.matrix, **surface.given, **options).llr_history == "final"
    with pytest.raises((ValueError, RuntimeError), match=words):
        cls(surface.matrix, **surface.given, **options, llr_history="round_minimum")
    if cls in PATHS:  # of two members the combined row is the row of the first two
        assert cls(surface.matrix, **surface.given, **(options | dict(ensemble_size=2))).llr_history == "round_minimum"


@pytest.mark.parametrize("backend", ["auto", *CUDA])
@pytest.mark.parametrize("precision", ["f32", "i16", "i8"])
@pytest.mark.parametrize("cls, options", [*((cls, dict(layered=False)) for cls in SINGLE), *((ldpc.Vibe, options) for options in (
    dict(ensemble_size=2), dict(ensemble_size=4), dict(ensemble_size=4, _failure_aggregate="first_two"),
    dict(ensemble_size=4, _failure_aggregate="combined")))])
def test_a_window_states_the_posteriors_that_its_decoders_hand_over(surface, cls, options, precision, backend) -> None:
    """Its record is written before a decoder is built, by the rule of the native classes."""
    skip_without_int16_object(precision)
    given = dict(surface.given, **options, precision=precision, window=3, detector_rounds=surface.rounds)
    default = "final" if "combined" in options.values() else "round_minimum"
    for word in (None, "final", "RoundMinimum", ldpc._core.LlrHistoryMode.RoundMinimum) if cls in SINGLE else (None,):
        window = cls(surface.matrix, **given, llr_history=word, backend=backend)
        stated = window.explain()["repair"]["resolved"]["llr_history"]
        assert {stated} == {inner.llr_history for inner in window._decoder._inners} == {word if word == "final" else default}
        if cls in SINGLE and precision != "f32":
            scalar = cls(surface.matrix, **given, llr_history=stated, backend="scalar")
            np.testing.assert_array_equal(window.batch_decode(surface.shots), scalar.batch_decode(surface.shots))
    with pytest.raises(ValueError, match="llr_history must be one of"):
        cls(surface.matrix, **given, llr_history="minimum")
