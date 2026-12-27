"""Windows of a circuit with many more rounds than its distance: rounds, parents and the slices of the window plan."""

from __future__ import annotations

import pytest

pytest.importorskip("stim")

from _circuits import circuit, long_superdense  # noqa: E402


@pytest.mark.parametrize("name, rounds, times", [("superdense_uniform_d5_p1e-3", 20, 20),
                                                 ("surface_uniform_d7_x_p1e-3", 9, 10)])
def test_more_rounds_give_more_detector_times_and_the_same_observables(name, rounds, times):
    long, short = circuit(name, rounds=rounds), circuit(name)
    assert len({c[2] for c in long.get_detector_coordinates().values()}) == times
    assert long.num_observables == short.num_observables


@pytest.mark.parametrize("window, commit, count", [(3, 1, 18), (5, 2, 9), (7, 2, 8)])
def test_the_windows_of_twenty_rounds_commit_each_round_once(window, commit, count):
    from ldpc._sector.model import original_parent_matrices
    from ldpc.sector import SectorModel
    from ldpc.window import _SlidingWindowPlan

    long, rounds = long_superdense(20)
    assert (long.num_detectors, long.num_observables, int(rounds.max()) + 1) == (360, 1, 20)
    model = SectorModel.from_circuit(long)
    assert model.parent_count == 13583
    detectors, _, _ = original_parent_matrices(model)
    slices = _SlidingWindowPlan(detectors, rounds, window=window, commit=commit).windows
    assert len(slices) == count
    assert slices[-1]["commit_end"] == 20 and slices[-1]["begin"] == (count - 1) * commit
    assert all(b["begin"] == a["commit_end"] for a, b in zip(slices, slices[1:]))
