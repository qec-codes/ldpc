"""An ensemble builds its layouts, scratch and memos at construction. A later call prepares only the worker clones that a wider
team needs, whose number the call alone decides; ``counters['preparations_performed']`` counts every such step."""

from __future__ import annotations

import numpy as np
import pytest

from _circuits import sampled_problem
from _helpers import decoder_named


@pytest.mark.parametrize("name", ["EnsembleBpDecoder", "EnsembleBpOsdDecoder", "EnsembleBpLsdDecoder"])
@pytest.mark.parametrize("precision", ["f32", "f64", "i16", "i8"])
@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("policy", ["PathParallelLatency", "AsyncMemberCohort"])
def test_a_later_call_prepares_nothing_but_the_clones_of_a_wider_team(name: str, precision: str, axis: str, policy: str) -> None:
    matrix, probabilities, syndromes = sampled_problem("surface_uniform_d5_x_p1e-3")
    try:
        decoder = decoder_named(name)(matrix, channel_probs=probabilities, max_iterations=4, ensemble_size=4, _execution_policy=policy,
                                      layered=True, axes=[axis], precision=precision, collect_statistics=True, seed=24301)
    except (RuntimeError, ValueError) as error:
        if "unavailable in this build or CPU" in str(error):
            pytest.skip(str(error))
        raise

    def prepared() -> int:
        return decoder.counters["preparations_performed"]

    at_construction = prepared()
    assert at_construction > 0
    if policy == "PathParallelLatency":
        shot = next(row for row in syndromes if row.any())
        for _ in range(2):
            decoder.decode(shot)
            assert prepared() == at_construction
        return
    shots = np.ascontiguousarray(syndromes[:64])
    counts = []
    for threads in (4, 4, 2, 8, 8):
        decoder.batch_decode(shots, num_threads=threads)
        counts.append(prepared())
    four, again, narrower, wider, wider_again = counts
    assert at_construction <= four == again == narrower <= wider == wider_again
