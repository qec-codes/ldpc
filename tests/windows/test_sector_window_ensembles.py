"""Low-budget complete paths keep their proof through node lanes and windows."""
from dataclasses import replace

import numpy as np
import pytest

stim = pytest.importorskip("stim")
from ldpc._decoders.repair import from_sector_keywords
from _circuits import cross_round_dem
from _helpers import (
    DecodingPlan, ExecutionProfile, RepairOptions, row_and_flag, rows_and_flags, SectorDecoder, WindowOptions)
from ldpc.sector import SectorModel


# Pair coverage. Three marginal visits cannot share a one-iteration per-sector
# budget; that boundary has its own rejection test.
CASES = [
    (4, 2, False, 1, True),
    (16, 2, True, 4, True),
    (32, 4, True, 1, True),
]
HARD = [0, 3, 4, 5, 6, 10, 11, 14, 16, 17, 18, 20, 22, 23, 24, 28,
        29, 30, 33, 36, 37, 40, 43, 46, 47]


def problem():
    """Independent row waves, real cross-round faults, and one impossible check."""
    dem = cross_round_dem(.017)
    dem.append("detector", [], [stim.target_relative_detector_id(48)])
    model = SectorModel.from_dem(dem, partition=[0, 0, 1, 1] * 12 + [0])
    rounds = np.array([row // 16 for row in range(48)] + [2])
    syndromes = np.zeros((4, model.detector_count), dtype=np.uint8)
    syndromes[1, HARD] = 1
    syndromes[2] = syndromes[1]
    syndromes[2, -1] = 1
    syndromes[3, [0, 2, 19, 30, 36]] = 1
    return model, rounds, syndromes


def recipe(paths, total, layered, *, repair=None):
    return DecodingPlan("vibe", options=dict(method="sector_passing", passes=3, iterations_per_pass=[(total + 1) // 2, total, total // 2], ensemble_size=paths, layered=layered,
        _min_feedback_visits=1, stop_at_first_valid=True,
        stop_at_first_valid_path=True, interface_rule="minsum", direction="sector_0_first"),
            repair=from_sector_keywords(repair=repair))


def compile_cpu(plan, model, rounds, threads):
    return plan.compile(model, detector_rounds=rounds if plan.window else None,
                        execution=ExecutionProfile("auto", threads))


def project(model, physical):
    check = np.zeros((len(physical), model.detector_count), dtype=np.uint8)
    logical = np.zeros((len(physical), model.observable_count), dtype=np.uint8)
    for column, parent in enumerate(model.parents):
        check[:, parent.detectors] ^= physical[:, column, None]
        logical[:, parent.observables] ^= physical[:, column, None]
    return check, logical


def verify(model, syndromes, physical, valid, logical, logical_valid):
    assert valid.dtype == np.bool_
    assert physical.shape == (len(syndromes), model.parent_count)
    check, expected_logical = project(model, physical)
    assert not np.any(valid & np.any(check != syndromes, axis=1))
    np.testing.assert_array_equal(logical, expected_logical)
    np.testing.assert_array_equal(logical_valid, valid)


def inner_counters(owner):
    inners = owner._decoder._inners if owner._plan.window else (owner._decoder,)
    return [inner.counters for inner in inners]


@pytest.mark.parametrize("paths,total,layered,threads,first", CASES)
@pytest.mark.parametrize("width", [None, 3, 2])
def test_small_budgets_large_paths_and_cold_windows(paths, total, layered, threads, first, width):
    model, rounds, samples = problem()
    plan = recipe(paths, total, layered)
    plan = replace(plan, options=dict(plan.options, stop_at_first_valid_path=first))
    if width is not None:
        plan = replace(plan, window=WindowOptions(width, chunk_shots=3))
    actual = compile_cpu(plan, model, rounds, threads)
    for syndrome in samples:
        bits, valid = row_and_flag(actual.batch_decode_correction, syndrome)
        logical, logical_valid = row_and_flag(actual.batch_decode, syndrome)
        verify(model, syndrome[None], bits[None], np.array([valid]),
               logical[None], np.array([logical_valid]))
    # This impossible target cannot trigger a first-valid cutoff, so every
    # configured complete path is visited. It also executes nonzero local work.
    actual.decode_correction(samples[2])
    counters = inner_counters(actual)
    if width is None or width == 3:
        assert sum(counter["paths_started"] for counter in counters) == paths
        assert sum(counter["candidates_proven"] for counter in counters) == 0
    physical, valid = actual.batch_decode_correction(samples, details=True)
    valid = valid.converged
    logical, logical_valid = actual.batch_decode(samples, details=True)
    logical_valid = logical_valid.converged
    verify(model, samples, physical, valid, logical, logical_valid)
    if width == 3:
        direct = compile_cpu(replace(plan, window=None), model, rounds, threads)
        direct_bits, direct_good = direct.batch_decode_correction(samples, details=True)
        direct_good = direct_good.converged
        np.testing.assert_array_equal(physical, direct_bits)
        np.testing.assert_array_equal(valid, direct_good)
    if width == 2:
        assert actual._decoder.plan.rounds == 3
        assert actual._decoder.plan.window_count == 2
        assert any(len(set(rounds[list(parent.detectors)])) > 1 for parent in model.parents)


def test_feasible_all_bp_failed_candidate_is_repaired_and_proven():
    model, rounds, samples = problem()
    # The independent pair at one iteration per sector, its BP proves nothing on this shot.
    base = recipe(4, 1, False)
    plan = replace(base, options=dict(base.options, passes=2, iterations_per_pass=[1, 1], stop_at_first_valid=False, _min_feedback_visits=0))
    failed = compile_cpu(plan, model, rounds, 1)
    assert not row_and_flag(failed.batch_decode_correction, samples[1])[1]
    assert failed._decoder.counters["paths_started"] == 4
    assert failed._decoder.counters["candidates_proven"] == 0
    repaired = compile_cpu(replace(plan, repair=RepairOptions("lsd")), model, rounds, 1)
    # First-valid selection uses row repair on failed shots.
    assert repaired.explain(correction=True)["repair"]["resolved"]["sector_repair"] == "rows: both, secs"
    physical, valid = row_and_flag(repaired.batch_decode_correction, samples[1])
    assert valid
    assert repaired._decoder.last_result["route"] == "sector_repair"
    assert repaired._decoder.counters["sector_repairs"] > 0
    logical, good = row_and_flag(repaired.batch_decode, samples[1])
    verify(model, samples[1:2], physical[None], np.array([valid]),
           logical[None], np.array([good]))


@pytest.mark.parametrize("layered", [False, True])
def test_path_orders_and_visit_records_are_prefix_stable(layered):
    model, _, _ = problem()
    small = SectorDecoder(model, ensemble_size=4, layered=layered)
    large = SectorDecoder(model, ensemble_size=32, layered=layered)
    for path in range(4):
        assert small.pass_plan(path) == large.pass_plan(path)
        for sector in (0, 1):
            np.testing.assert_array_equal(small.path_order(path, sector), large.path_order(path, sector))


def window_commits(owner, cohort, **keywords):
    """Every commitment of a live session, then its final logical rows and flags."""
    blocks = []
    with owner.start_stream(len(cohort), **keywords) as session:
        while True:
            while session.decode_ready():
                block = session.pop_committed()
                blocks.append([np.array(block[key]) for key in ("columns", "corrections", "logical_delta", "satisfied")])
            if session.next_round is None:
                break
            session.push_round(session.next_round, np.ascontiguousarray(cohort[:, session.next_rows]))
        blocks.append([np.array(part) for part in session.finish()])
    return blocks


@pytest.mark.parametrize("proof", ["syndrome", "logical_sector"])
@pytest.mark.parametrize("width,commit", [(3, 1), (4, 2)])
def test_one_shot_windows_at_one_worker_publish_the_rows_of_every_path(proof, width, commit):
    """A one-shot window call at one worker arms each inner's unique-optimum exit on its local model. Its rows and
    flags, and a live session's commitments, are those of the same window running every path
    (correction_limit=paths), on shots an inner ends at its first proof and on shots where every path runs. The votes on
    a window's commit, which end more shots, are off (tests/windows/test_window_early_end.py holds them)."""
    from ldpc.window import SlidingWindowDecoder, detector_rounds_from_coordinates

    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=6,
                                     after_clifford_depolarization=0.004)
    model = SectorModel.from_circuit(circuit)
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    shots = circuit.compile_detector_sampler(seed=11).sample(300).astype(np.uint8)
    options = dict(ensemble_size=8, stop_at_first_valid_path=False, stop_at_first_valid=True, proof=proof)
    window = SlidingWindowDecoder._from_sector(model, rounds, window=width, commit=commit, _commit_votes=0, **options)
    complete = SlidingWindowDecoder._from_sector(model, rounds, window=width, commit=commit, **options,
                                                correction_limit=8)
    physical = proof == "syndrome"
    ended = ran_every_path = 0
    for shot in shots[shots.any(axis=1)]:
        row = np.ascontiguousarray(shot[None, :])
        for call in ("batch_decode",) + (("batch_decode_correction",) if physical else ()):
            got, flags = rows_and_flags(getattr(window, call)(row, num_threads=1, details=True))
            started = [inner.counters["paths_started"] for inner in window._inners]
            wanted, wanted_flags = rows_and_flags(getattr(complete, call)(row, num_threads=1, details=True))
            np.testing.assert_array_equal(got, wanted)
            np.testing.assert_array_equal(flags, wanted_flags)
        ended += any(0 < count < 8 for count in started)
        ran_every_path += any(count == 8 for count in started)
        live = window_commits(window, row, num_threads=1, publish_corrections=physical)
        every = window_commits(complete, row, num_threads=1, publish_corrections=physical)
        assert len(live) == len(every)
        for block, wanted_block in zip(live, every):
            for part, wanted_part in zip(block, wanted_block):
                np.testing.assert_array_equal(part, wanted_part)
    assert ended and ran_every_path
