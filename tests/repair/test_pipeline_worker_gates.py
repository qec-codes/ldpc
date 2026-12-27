"""BP with a repair runs its paths as BP alone does: the same counters in every field and the same route for a batch of any
size, also where one decoder takes batches of one and of several in turn.
"""

from __future__ import annotations

import numpy as np
import pytest

from _circuits import node_lane_sample
from _helpers import (
    edge_object_witness, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, f32_node_lane_backend,
    is_neon_build, node_lane_width, process_scalar_capped, uniform_syndromes)

PIPELINES = pytest.mark.parametrize("pipeline", (EnsembleBpLsdDecoder, EnsembleBpOsdDecoder))


def _counters(decoder, alone):
    """The fields of BP alone but the reason for an executor that it alone has and the rows of failed shots, which a repair
    writes. How many rounds a team runs behind the cutoff depends on the time, those before it do not.
    """
    counters = {name: decoder.counters[name] for name in alone.counters}
    del counters["auto_fallback_reason"], counters["physical_output_rows_materialised"]
    total, behind = counters.pop("total_member_rounds"), counters.pop("post_cutoff_member_rounds")
    return counters | {"rounds up to the cutoff": total - behind}


@PIPELINES
@pytest.mark.parametrize("statistics", (True, False))
@pytest.mark.parametrize("check", ("RoundBoundary", "EveryLayer"))
@pytest.mark.parametrize("num_threads", (1, 2))
def test_the_counters_of_the_workers_are_summed_in_every_field(pipeline, statistics, check, num_threads):
    rng = np.random.default_rng(20260808)
    matrix, probabilities = (rng.random((9, 18)) < 0.3).astype(np.uint8), rng.uniform(0.03, 0.2, 18)
    syndromes = np.asarray(uniform_syndromes(rng, 9, 128), np.uint8)
    syndromes[::16] = 0
    options = dict(channel_probs=probabilities, ensemble_size=4, seed=11, max_iterations=6, correction_limit=2,
                   convergence_check=check, collect_statistics=statistics)
    alone, repaired = EnsembleBpDecoder(matrix, **options), pipeline(matrix, **options)
    for _ in range(2):  # a second batch starts from zero
        rows, details = alone.batch_decode(syndromes, details=True, num_threads=num_threads)
        solved = repaired.batch_decode(syndromes, num_threads=num_threads)
        np.testing.assert_array_equal(solved[details.converged], rows[details.converged])
        assert 0 < details.converged.sum() < len(syndromes)
        counters = _counters(repaired, alone)
        assert counters == _counters(alone, alone)
        worked = {"rounds up to the cutoff", "bp_success_shots", "all_members_failed_shots", "zero_syndrome_fastpath_shots",
                  "scalar_fallback_shots", *(("serial_step_early_stops",) if check == "EveryLayer" else ())}
        assert {name for name in worked if counters[name]} == (worked if statistics else set())
        assert bool(counters["node_lane_decline_reason"]) == statistics


@PIPELINES
@pytest.mark.parametrize("mode", ("Off", "Force"))
def test_a_batch_of_one_takes_the_node_lanes_and_a_batch_of_several_does_not(pipeline, mode):
    """With ``Force`` a batch of one stands below the floor of the tiles: the reason says so and the backend is what ran."""
    pcm, probs, rows, members = node_lane_sample()
    rows = np.asarray(rows)[np.any(rows, axis=1)][:24]
    lanes = f32_node_lane_backend()
    if process_scalar_capped() or lanes is None:
        pytest.skip("no compiled and available f32 node-lane ISA object")
    options = dict(channel_probs=probs, members=members, max_iterations=8, correction_limit=1, collect_statistics=True, _simd_mode=mode,
                   _execution_policy="ShotParallel", **({"backend": "neon"} if is_neon_build() else {}))
    alone, repaired = EnsembleBpDecoder(pcm, **options), pipeline(pcm, **options)
    for shots in (1, 24, 1, 24, 24, 1) if mode == "Off" else (1,):
        for decoder in (alone, repaired):
            decoder.batch_decode(rows[:shots], num_threads=2)
        assert _counters(repaired, alone) == _counters(alone, alone)
        route = tuple(repaired.counters[name] for name in ("selected_backend", "selected_vector_width"))
        assert route == ((lanes, node_lane_width()) if shots == 1 else edge_object_witness())
        assert bool(alone.counters["auto_fallback_reason"]) == (mode == "Force")
