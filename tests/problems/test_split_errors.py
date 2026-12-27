"""A detector error model whose errors are split into parts (``decompose_errors=True``) is decoded as it is given.

Each part is an error of its own, with the probability of the error it comes from: every class builds what it builds on
the model that names each part on a line of its own. Each construction warns once, at the caller's line. The adapter for
Sinter, which splits errors by itself, joins them instead (``tests/sinter_adapter/test_sinter_collect.py``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

stim = pytest.importorskip("stim")

import ldpc  # noqa: E402
from ldpc.dem import DemPolicy, Mechanism, compile_dem, iter_mechanisms  # noqa: E402
from ldpc.recommended import tune  # noqa: E402
from ldpc.sector import SectorModel, split_detectors  # noqa: E402

TEXT = ("this detector error model has its errors split into parts (decompose_errors=True). Each part is decoded as an "
        "error of its own, so the link between the parts is lost and the decoder fails more often, on colour codes many "
        "times more often. Pass the stim.Circuit, or circuit.detector_error_model().")
CLASSES = ("Vibe", "BpDecoder", "BpLsdDecoder", "BpOsdDecoder", "LsdDecoder", "OsdDecoder")
RAW = DemPolicy(merge_duplicates=False, canonicalise=False, prune=False)
CIRCUITS = {f"{basis} d{distance} {rounds} rounds": stim.Circuit.generated(
    f"surface_code:rotated_memory_{basis}", distance=distance, rounds=rounds,
    after_clifford_depolarization=0.005, before_measure_flip_probability=0.004)
    for basis, distance, rounds in (("x", 3, 5), ("z", 3, 20), ("x", 5, 5), ("z", 5, 5))}


def by_hand(dem: stim.DetectorErrorModel) -> stim.DetectorErrorModel:
    """The same model with one error for each part, built without its text, which rounds the probabilities on some systems."""
    lines = stim.DetectorErrorModel()
    for step in dem.flattened():
        targets = step.targets_copy()
        cuts = [-1, *(place for place, target in enumerate(targets) if target.is_separator()), len(targets)]
        for before, end in zip(cuts, cuts[1:]):
            lines.append(step.type, step.args_copy(), targets[before + 1:end])
    return lines


def told(call) -> tuple[object, list[warnings.WarningMessage]]:
    """What a call returns, or its refusal, and its warnings about split errors."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            result = call()
        except (TypeError, ValueError) as error:
            result = f"{type(error).__name__}: {error}"
    return result, [item for item in seen if "split into parts" in str(item.message)]


def test_each_part_is_an_error_of_its_own() -> None:
    dem = stim.DetectorErrorModel("""
        error(0.1) D1 L0 ^ D0 D1 D1
        repeat 2 {
            error(0.2) D0 ^ D1 L0
            shift_detectors 1
        }
    """)
    a, b, c = (Mechanism(*parts) for parts in (((1,), (0,), 0.1), ((0,), (), 0.1), ((0,), (), 0.2)))
    assert list(iter_mechanisms(dem)) == [
        a, b, c, Mechanism((1,), (0,), 0.2), Mechanism((1,), (), 0.2), Mechanism((2,), (0,), 0.2)]
    with pytest.warns(UserWarning, match="split into parts"):
        merged = compile_dem(dem)
    assert [(mechanism.detectors, mechanism.observables) for mechanism in merged.mechanisms] == [
        ((1,), (0,)), ((0,), ()), ((1,), ()), ((2,), (0,))]
    np.testing.assert_allclose(merged.channel_probs, [0.26, 0.26, 0.2, 0.2])
    assert merged.source_to_column == (0, 1, 1, 0, 2, 3)


@pytest.mark.parametrize("name", CIRCUITS)
def test_the_matrices_are_those_of_one_line_for_each_part(name) -> None:
    split = CIRCUITS[name].detector_error_model(decompose_errors=True)
    lines = by_hand(split)
    assert "^" in str(split) and "^" not in str(lines) and lines.num_errors > split.num_errors
    for policy in (DemPolicy(), RAW):
        with pytest.warns(UserWarning, match="split into parts"):
            given = compile_dem(split, policy=policy)
        assert given.fingerprint == compile_dem(lines, policy=policy).fingerprint
    assert given.source_to_column == tuple(range(lines.num_errors))


@pytest.mark.parametrize("name", CLASSES)
def test_every_class_decodes_the_parts(name) -> None:
    """Whatever else is given, the outcome is that of the model written by hand: its rows or its refusal."""
    circuit = CIRCUITS["x d3 5 rounds"]
    split = circuit.detector_error_model(decompose_errors=True)
    lines = by_hand(split)
    syndromes = circuit.compile_detector_sampler(seed=5).sample(500)
    decoded = 0
    for keywords in ({}, dict(window=3), dict(window=8, commit=5), dict(commit=2), dict(method="full"),
                     dict(method="sector_passing"), dict(method="sector_passing", window=3), dict(backend="gpu"),
                     dict(ensemble_size=4, window=3), dict(repair=None),
                     dict(partition=[0] * lines.num_detectors), dict(repair="osd", window=3), dict(no_keyword=1)):
        expected, silent = told(lambda: getattr(ldpc, name)(lines, **keywords).batch_decode(syndromes))
        rows, seen = told(lambda: getattr(ldpc, name)(split, **keywords).batch_decode(syndromes))
        assert silent == [] and len(seen) in ({0, 1} if isinstance(rows, str) else {1}), keywords
        np.testing.assert_array_equal(rows, expected, err_msg=str(keywords))
        decoded += not isinstance(rows, str)
    assert decoded >= 1


DOORS = {
    **{name: getattr(ldpc, name) for name in CLASSES},
    "problem=": lambda dem: ldpc.BpLsdDecoder(problem=dem),
    "a window": lambda dem: ldpc.Vibe(dem, window=3),
    "a window of a class": lambda dem: ldpc.BpOsdDecoder(dem, window=3),
    "one path": lambda dem: ldpc.BpLsdDecoder(dem, method="sector_passing"),
    "a record": lambda dem: ldpc.Vibe.from_configuration(dem, {"ensemble_size": 2}),
    "SectorModel": SectorModel.from_dem,
    "split_detectors": split_detectors,
    "compile_dem": compile_dem,
    "tune": lambda dem: tune(dem, seconds=0.2, shots=200, num_threads=1),
}


@pytest.mark.parametrize("door", DOORS)
def test_each_construction_warns_once_at_the_callers_line(door) -> None:
    circuit = CIRCUITS["x d3 5 rounds"]
    result, seen = told(lambda: DOORS[door](circuit.detector_error_model(decompose_errors=True)))
    assert not isinstance(result, str), result
    warning, = seen
    assert (warning.category, str(warning.message), warning.filename) == (UserWarning, TEXT, __file__)
    whole = circuit.detector_error_model()
    for silent in (whole, stim.DetectorErrorModel(str(whole).replace("error(", "error[a^b](", 1))):
        result, seen = told(lambda: DOORS[door](silent))
        assert not isinstance(result, str) and seen == []
