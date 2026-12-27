"""Finite cold windows' live sessions against their batch answer.

A live ``start_stream`` session over a finite :class:`~ldpc._decoders.plan_options.WindowOptions`
owner, fed one round at a time and drained with ``pop_committed``, must publish
exactly what the owner's batch call publishes for the same horizon: the
committed physical prefix of every round, the satisfied flag and the logical
prediction. Every inner runs on a two-sector template with correlated faults:
BP+OSD-0, BP+LSD-0, the ensemble pipelines and sector passing at f32, i16 and i8. The window recipe of
sector passing, with eight and with four paths, runs the same check on the many-round sd5 R20 circuit. A packet that waits for a round past its window fails every one of them.

Every case is seeded from its parameters, so a failure names a reproducible
shot.
"""

from __future__ import annotations

import numpy as np
import pytest

from _circuits import long_superdense
from _helpers import (
    DecodingPlan, drain, ExecutionProfile, live_packets, owner_plan, RepairOptions, rows_and_flags,
    skip_without_int16_object, WindowOptions)
from ldpc._sector.model import _ParentRecord
from ldpc.recommended import _sector_options
from ldpc.sector import SectorModel
from ldpc.window import SlidingWindowDecoder


_ONE_THREAD = ExecutionProfile("auto", 1)


def _finite_problem(faults, detectors, rounds):
    """The finite matrix of ``rounds`` rounds: support past the horizon is cut."""
    kinds = len(faults)
    matrix = np.zeros((rounds * detectors, rounds * kinds), dtype=np.uint8)
    logical = np.zeros((1, rounds * kinds), dtype=np.uint8)
    probabilities = np.zeros(rounds * kinds)
    for birth in range(rounds):
        for kind, fault in enumerate(faults):
            column = birth * kinds + kind
            probabilities[column] = fault["probability"]
            for offset, slot in fault["detectors"]:
                if birth + offset < rounds:
                    matrix[(birth + offset) * detectors + slot, column] ^= 1
            for observable in fault.get("observables", ()):
                logical[observable, column] ^= 1
    return matrix, probabilities, logical


def height_model(faults, detectors, labels, rounds, observable_count=1):
    """The SectorModel of ``rounds`` rounds of a repeating fault template, births in round order.

    ``labels`` is the sector label of each detector slot; support past the horizon is cut, as in
    :func:`_finite_problem`, whose columns these parents are.
    """
    records = []
    for birth in range(rounds):
        for fault in faults:
            support = tuple((birth + offset) * detectors + slot
                            for offset, slot in fault["detectors"] if offset < rounds - birth)
            records.append(_ParentRecord(fault["probability"], support, tuple(fault.get("observables", ()))))
    return SectorModel._from_parent_records(
        records, detector_count=rounds * detectors, observable_count=observable_count,
        labels=tuple(labels) * rounds,
        source={"kind": "window", "decomposition": "compact", "max_bicliques": 0,
                "max_row_xors": 0, "rewrite_candidate_budget": 16384, "min_edge_saving": 1})


# Every inner on a template with two sectors and correlated faults.
_SLOTS = 3
_BP = {"max_iterations": 6}
_ENSEMBLE = {"max_iterations": 6, "ensemble_size": 2, "seed": 3, "correction_limit": 1, "layered": False,
             "member_cutoff": "complete_round"}
_SECTOR = {"ensemble_size": 2, "passes": 3, "iterations_per_pass": [2, 4, 2]}


def _two_sector_template():
    faults = []
    for slot in range(_SLOTS):
        logical = [0] if slot == 0 else []
        faults += [{"probability": .02, "detectors": [(0, slot)], "observables": logical},
                   {"probability": .02, "detectors": [(0, _SLOTS + slot)]},
                   {"probability": .02, "detectors": [(0, slot), (0, _SLOTS + slot)], "observables": logical},
                   {"probability": .02, "detectors": [(0, slot), (1, slot)], "observables": []},
                   {"probability": .02, "detectors": [(0, _SLOTS + slot), (1, _SLOTS + slot)], "observables": []}]
    for slot in range(_SLOTS - 1):
        faults += [{"probability": .02, "detectors": [(0, slot), (0, slot + 1)], "observables": []},
                   {"probability": .02, "detectors": [(0, _SLOTS + slot), (0, _SLOTS + slot + 1)], "observables": []}]
    return 2 * _SLOTS, faults


def inner_recipes():
    """(name, plan) of every window inner, at each precision."""
    recipes = []
    for precision in ("f32", "i16", "i8"):
        for method in ("osd", "lsd"):
            recipes.append((f"bp_{method}_{precision}", DecodingPlan(
                "bp", precision=precision, options=_BP, repair=RepairOptions(method))))
            recipes.append((f"ensemble_{method}_{precision}", DecodingPlan(
                "vibe", precision=precision, options=_ENSEMBLE, repair=RepairOptions(method))))
        recipes.append((f"sector_{precision}", DecodingPlan(
            "vibe", precision=precision, options={**_SECTOR, "method": "sector_passing"})))
    return recipes


def compiled_window(inference, execution, rounds, window, commit):
    """The finite window of ``rounds`` rounds of the two-sector template."""
    detectors, faults = _two_sector_template()
    matrix, probabilities, logical = _finite_problem(faults, detectors, rounds)
    labels = np.repeat(np.arange(rounds), detectors)
    plan = owner_plan(inference.family, precision=inference.precision, options=dict(inference.options),
                        repair=inference.repair, window=WindowOptions(window, commit))
    if inference._stage == "sector":
        model = height_model(faults, detectors, [0] * _SLOTS + [1] * _SLOTS, rounds)
        owner = plan.compile(model, detector_rounds=labels, execution=execution)
    else:
        owner = plan.compile(matrix, channel_probs=probabilities, logical_observables=logical,
                             detector_rounds=labels, execution=execution)
    return owner, matrix, probabilities, logical, labels


def live_session(owner, syndromes, labels):
    """Feed one cohort round by round, each packet due before the next round; the corrections, proof and logical bits."""
    plan = owner._decoder.plan
    bits = np.zeros((len(syndromes), plan.pcm.bit_count), np.uint8)
    with owner.start_stream(len(syndromes)) as session:
        packets, faults = live_packets(session, syndromes, plan, labels)
        logical, satisfied = session.finish()
    assert not faults, faults
    for packet in packets:
        bits[:, packet["columns"]] = packet["corrections"]
    return bits, satisfied, logical


_RECIPES = dict(inner_recipes())


def check_inner(name, window, commit, execution):
    """One recipe's live session against its finite window's batch call on ``execution``."""
    rounds = 2 * window + 1
    owner, matrix, probabilities, logical, labels = compiled_window(
        _RECIPES[name], execution, rounds, window, commit)
    rng = np.random.default_rng(1009 * window + commit)
    errors = (rng.random((12, matrix.shape[1])) < probabilities).astype(np.uint8)
    syndromes = (errors @ matrix.T % 2).astype(np.uint8)
    expected, satisfied = rows_and_flags(owner.batch_decode_correction(syndromes, details=True))
    bits, flags, logicals = live_session(owner, syndromes, labels)
    np.testing.assert_array_equal(bits, expected)
    np.testing.assert_array_equal(flags, satisfied)
    np.testing.assert_array_equal(logicals, expected @ logical.T % 2)


@pytest.mark.filterwarnings("ignore:serial ensemble members trace only")
@pytest.mark.parametrize("window, commit", [(3, 1), (4, 2)], ids=str)
@pytest.mark.parametrize("name", list(_RECIPES))
def test_every_inner_live_session_publishes_the_finite_window_answer(name, window, commit):
    if "ensemble" in name:
        skip_without_int16_object(name.rsplit("_", 1)[1])
    check_inner(name, window, commit, _ONE_THREAD)


MANY_ROUND_GEOMETRIES = [(2, 1), (3, 1), (5, 2), (5, 4), (7, 2)]


def recipe_windows(model, labels, paths, window, commit, execution, chunk=None, **changes):
    """The window of ``paths`` sector-passing paths on ``model``, built directly and through a plan, each read back on every
    inner. The recipe proves the logical sector, so a live session withholds corrections and publishes logical deltas."""
    cuda = execution.backend == "cuda"
    options = {**_sector_options(model, True, cuda, size=paths)[0], **changes}
    graph = {"use_cuda_graph": execution.options["use_cuda_graph"]} if "use_cuda_graph" in execution.options else {}
    direct = SlidingWindowDecoder._from_sector(model, labels, window=window, commit=commit, chunk_shots=chunk, **options,
                                               **({"backend": "cuda"} if cuda else {}), **graph)
    rest = dict(options, method="sector_passing")
    repair = RepairOptions("lsd", llr_history=rest.pop("llr_history"), refinement=rest.pop("refinement"))
    plan = DecodingPlan("vibe", precision=rest.pop("precision", None), options=rest, repair=repair,
                        window=WindowOptions(window=window, commit=commit, chunk_shots=chunk))
    compiled = plan.compile(model, execution=execution, detector_rounds=labels)
    for inner in (*direct._inners, *compiled._decoder._inners):
        assert inner.refinement == options["refinement"] and inner.ensemble_size == options["ensemble_size"]
        assert inner.precision == options.get("precision", "f32")
        assert {key: inner._options[key] for key in ("llr_history", "proof", "min_sum_normalization")} == {
            key: options[key] for key in ("llr_history", "proof", "min_sum_normalization")}
    return direct, compiled


def sd5_r20_shots(count, seed=10880001):
    """sd5 R20, its round labels, and `count` natural shots led by an all-zero row and a crafted boundary row
    (the first and the last round's detectors set)."""
    circuit, labels = long_superdense(20)
    natural = circuit.compile_detector_sampler(seed=seed).sample(count).astype(np.uint8)
    boundary = np.isin(labels, (0, labels.max())).astype(np.uint8)
    return circuit, labels, np.vstack([np.zeros_like(boundary), boundary, natural])


@pytest.mark.parametrize("window, commit", MANY_ROUND_GEOMETRIES, ids=str)
@pytest.mark.parametrize("paths", (8, 4))
def test_a_many_round_sector_window_streams_its_finite_answer(paths, window, commit):
    # sd5 R20 through the recipe's windows: a direct window's live session (publish_corrections=False) and the
    # compiled plan's publish the finite call's logical rows and flags, for the all-zero shot, the boundary shot and
    # the whole cohort; the logical deltas XOR to the final rows, a repeated finish and a second same-size session
    # repeat them.
    circuit, labels, shots = sd5_r20_shots(32)
    direct, compiled = recipe_windows(SectorModel.from_circuit(circuit), labels, paths, window, commit, _ONE_THREAD)
    for cohort in (shots[:1], shots[1:2], shots):
        want, flags = direct.batch_decode(cohort, num_threads=1, details=True)
        flags = flags.converged
        assert flags.any()
        for start in (lambda: direct.start_stream(len(cohort), publish_corrections=False),
                      lambda: compiled.start_stream(len(cohort))):
            for _ in range(2):
                with start() as session:
                    final, final_flags, live = drain(session, cohort, direct.plan, labels)
                    assert np.array_equal(session.finish()[0], final)
                np.testing.assert_array_equal(final, want)
                np.testing.assert_array_equal(live, want)
                np.testing.assert_array_equal(final_flags, flags)
        np.testing.assert_array_equal(compiled.batch_decode(cohort), want)
