"""Windows with the same local problem share one inner owner.

A memory circuit has a few distinct local window problems however many rounds
it runs, so preparation builds one inner owner per distinct local problem (a
pipeline window by its local matrix and priors; a sector window by its local
``SectorModel``) and every window with that problem
uses it. Each test decodes the same shots with the shared decoder and with a
reference holding a fresh owner for every window, and requires identical
corrections, logical bits and proof flags.
"""
from __future__ import annotations

import gc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from typing import NamedTuple

import numpy as np
import pytest

import ldpc
from ldpc._decoders import quantization as _quantization
from _helpers import DecodingPlan, ExecutionProfile, owner_plan, RepairOptions, rows_and_flags, WindowOptions
from ldpc._sector.model import original_parent_matrices
from ldpc.sector import SectorModel
from ldpc.window import (SlidingWindowDecoder, _SlidingWindowPlan, _prepare_sector_windows,
                          detector_rounds_from_coordinates)
from _circuits import parent_matrices as matrices, circuit as packaged_circuit

stim = pytest.importorskip("stim")

CHUNK = 7


class Problem(NamedTuple):
    model: SectorModel
    rounds: np.ndarray
    syndromes: np.ndarray
    window: int
    commit: int
    sharing: list  # per window, the first window holding the same local problem


def temporal(edit=None) -> Problem:
    """Two detectors per round (X then Z) over eight rounds.

    Round 0 has one extra fault and the last round has no outgoing timelike
    faults, so the six windows of three rounds hold a first problem, four equal
    middle problems and a last problem. ``edit(lines, partition)`` may change
    the model before it is built.
    """
    rounds = 8
    lines = ["error(0.07) D0 L0"]
    for r in range(rounds):
        x, z = 2 * r, 2 * r + 1
        lines += [f"error(0.09) D{x}", f"error(0.08) D{z}", f"error(0.05) D{x} D{z} L0"]
        if r + 1 < rounds:
            lines += [f"error(0.04) D{x} D{x + 2}", f"error(0.03) D{z} D{z + 2} L0",
                      f"error(0.02) D{x} D{z + 2}"]
    partition = [0, 1] * rounds
    if edit:
        edit(lines, partition)
    model = SectorModel._from_dem(stim.DetectorErrorModel("\n".join(lines)),
                                 partition=partition, merge_duplicate_mechanisms=False)
    errors = np.random.default_rng(3).random((96, model.parent_count)) < 0.1
    syndromes = errors.astype(np.uint8) @ matrices(model)[0].T % 2
    return Problem(model, np.repeat(np.arange(rounds), 2), syndromes.astype(np.uint8), 3, 1,
                   [0, 1, 1, 1, 1, 5])


def superdense() -> Problem:
    """Superdense colour code, distance 5, eight rounds (four distinct windows of four)."""
    circuit = packaged_circuit("superdense_uniform_d5_p1e-3", rounds=8)
    rounds = np.asarray(detector_rounds_from_coordinates(circuit, time_coordinate=2))
    shots = circuit.compile_detector_sampler(seed=5).sample(128).astype(np.uint8)
    return Problem(SectorModel.from_circuit(circuit), rounds, shots, 4, 1, [0, 1, 2, 2, 4])


PROBLEMS = {"temporal": temporal, "superdense": superdense}


def profile(backend):
    """``cuda`` replays graphs; ``cuda-nograph`` launches every kernel directly."""
    cuda = backend.startswith("cuda")
    if cuda and not ldpc._decoder_support_matrix()["BpDecoder"].get("cuda"):
        pytest.skip("CUDA was not compiled")
    options = {"chunk_shots": CHUNK, "use_cuda_graph": backend == "cuda"} if cuda else {}
    return ExecutionProfile("cuda" if cuda else backend, 1, options)


def compile_windows(plan, source, problem, execution):
    plan = replace(plan, window=WindowOptions(problem.window, commit=problem.commit, chunk_shots=CHUNK))
    return plan.compile(source, execution=execution, detector_rounds=problem.rounds)


def sharing(owners):
    ids = [id(owner) for owner in owners]
    return [ids.index(i) for i in ids]


def reference_pipeline(problem, build):
    """The pipeline route with ``build(pcm, probabilities)`` called for every window."""
    h, probabilities, logical = original_parent_matrices(problem.model)
    geometry = _SlidingWindowPlan(h, problem.rounds, window=problem.window, commit=problem.commit)
    return SlidingWindowDecoder(geometry, build, channel_probs=probabilities,
                                logical_observables=logical, chunk_shots=CHUNK)


def reference_sector(problem, build):
    """The sector route with a fresh ``build(local)`` owner per window."""
    geometry, locals_, logical = _prepare_sector_windows(
        problem.model, problem.rounds, window=problem.window, commit=problem.commit, rounds=None)
    owners = [build(local) for local in locals_]
    reference = SlidingWindowDecoder.__new__(SlidingWindowDecoder)
    reference._initialise(geometry, owners, logical, CHUNK)
    return reference


def repairs(decoder):
    """The repair totals of the latest call (CPU windows publish them)."""
    return {k: v for k, v in decoder.counters.items() if k.endswith("_invocations")}


def assert_identical(shared, reference, problem, *, repaired=False, proof_is_whole=True):
    """Equal corrections, logical bits and proof flags (and CPU repair totals), batch and single shot.

    The shared decoder's logical bits are its own physical correction projected through the observables, and its
    proof flags say, with ``proof_is_whole``, whether that correction satisfies the syndrome.
    """
    syndromes, (checks, observables) = problem.syndromes, matrices(problem.model)
    # A CUDA window sizes device work by chunk_shots and refuses a CPU thread count above 1.
    for threads in (1, 4) if shared.backend == "cpu" else (1,):
        results = []
        for method in ("batch_decode_correction", "batch_decode"):
            results.append(rows_and_flags(getattr(shared, method)(syndromes, num_threads=threads, details=True)))
            expected_pair = rows_and_flags(getattr(reference, method)(syndromes, num_threads=threads, details=True))
            for actual, expected in zip(results[-1], expected_pair):
                np.testing.assert_array_equal(actual, expected)
            assert repairs(shared) == repairs(reference)
        (physical, proof), (logical, logical_proof) = results
        assert physical.shape[1] == problem.model.parent_count
        np.testing.assert_array_equal(logical, physical @ observables.T % 2)
        np.testing.assert_array_equal(logical_proof, proof)
        if proof_is_whole:
            np.testing.assert_array_equal(proof, (physical @ checks.T % 2 == syndromes).all(axis=1))
    if repaired and shared.backend == "cpu":
        assert sum(repairs(reference).values()) > 0
    for row, syndrome in enumerate(syndromes[:4]):
        for owner in (shared, reference):
            np.testing.assert_array_equal(owner.decode_correction(syndrome), physical[row])
            np.testing.assert_array_equal(owner.decode(syndrome), logical[row])


ITER = dict(max_iterations=2)
MEMBERS = dict(ITER, layered=True, correction_limit=1, seed=69)
# The deterministic cutoff on CUDA, named: the arrival rule lets either member win a shot both prove, so the
# windowed owner and its reference could publish different valid corrections.
CUDA_MEMBERS = dict(MEMBERS, member_cutoff="complete_round")
VERTICAL = dict(schedule="SerialVerticalBitwise", layered=True)
PIPELINES = [pytest.param(backend, family, precision, options, name, id=case)
             for case, backend, family, precision, options, name in [
    ("scalar-bp", "scalar", "bp", "f32", ITER, "temporal"),
    ("scalar-bp_lsd", "scalar", "bp_lsd", "f32", dict(ITER, layered=True), "temporal"),
    ("scalar-bp_lsd-vertical", "scalar", "bp_lsd", "f32", dict(ITER, **VERTICAL), "temporal"),
    ("scalar-bp_osd-f64", "scalar", "bp_osd", "f64", ITER, "temporal"),
    ("scalar-bp_lsd-i8", "scalar", "bp_lsd", "i8", ITER, "temporal"),
    ("auto-bp_lsd-i16", "auto", "bp_lsd", "i16", ITER, "temporal"),
    ("scalar-ensemble_lsd-m3", "scalar", "ensemble_bp_lsd", "f32", dict(MEMBERS, ensemble_size=3), "temporal"),
    ("scalar-ensemble_lsd-m1", "scalar", "ensemble_bp_lsd", "f32", dict(MEMBERS, ensemble_size=1), "temporal"),
    ("cuda-bp", "cuda", "bp", "f32", ITER, "temporal"),
    ("cuda-bp_lsd", "cuda", "bp_lsd", "f32", ITER, "temporal"),
    ("cuda-bp_osd", "cuda", "bp_osd", "f32", ITER, "temporal"),
    ("cuda-ensemble_lsd-m4", "cuda", "ensemble_bp_lsd", "f32", dict(CUDA_MEMBERS, ensemble_size=4), "temporal"),
    ("cuda-ensemble_lsd-m4-nograph", "cuda-nograph", "ensemble_bp_lsd", "f32", dict(CUDA_MEMBERS, ensemble_size=4),
     "temporal"),
    ("cuda-ensemble_lsd-m4-vertical", "cuda", "ensemble_bp_lsd", "f32",
     dict(CUDA_MEMBERS, ensemble_size=4, **VERTICAL), "temporal"),
    ("cuda-ensemble_lsd-m1", "cuda", "ensemble_bp_lsd", "f32", dict(MEMBERS, ensemble_size=1), "temporal"),
    ("cuda-ensemble_lsd-i8", "cuda", "ensemble_bp_lsd", "i8", dict(CUDA_MEMBERS, ensemble_size=2), "temporal"),
    ("cuda-ensemble_lsd-i16", "cuda", "ensemble_bp_lsd", "i16", dict(CUDA_MEMBERS, ensemble_size=2), "temporal"),
    ("cuda-ensemble_lsd-superdense", "cuda", "ensemble_bp_lsd", "f32", dict(CUDA_MEMBERS, ensemble_size=4),
     "superdense"),
]]


@pytest.mark.parametrize("backend,family,precision,options,name", PIPELINES)
def test_pipeline_windows_share_one_owner_per_distinct_local_problem(backend, family, precision, options, name):
    problem, execution = PROBLEMS[name](), profile(backend)
    plan = owner_plan(family, precision=precision, options=options)
    compiled = compile_windows(plan, problem.model, problem, execution)
    inner = replace(plan, window=None)
    reference = reference_pipeline(
        problem, lambda pcm, p: inner.compile(pcm, channel_probs=p, execution=execution)._decoder)
    assert sharing(compiled._decoder._inners) == problem.sharing
    assert_identical(compiled._decoder, reference, problem, repaired=family.endswith(("lsd", "osd")))
    if not backend.startswith("cuda"):  # each decoder inside receives one chunk at a time, whatever the call
        assert [record["shots"] for record in compiled.explain(64)["executors"]] == [CHUNK] * len(problem.sharing)
    if precision.startswith("i"):  # one readback record per window, as without sharing
        def formats(readback):
            return [(o["owner"], o["token"], o["q_format"]) for o in readback["owners"]]

        shown = formats(compiled.explain(correction=True)["quantization"])
        assert shown == formats(_quantization.readback(reference, precision=precision))
        assert len(shown) == len(problem.sharing)


def test_public_constructor_calls_its_factory_once_per_window():
    problem = temporal()
    h, probabilities, _ = original_parent_matrices(problem.model)
    calls = []

    def factory(pcm, p):
        calls.append(pcm)
        return ldpc.BpDecoder(pcm, channel_probs=p, max_iterations=2)

    decoder = SlidingWindowDecoder(_SlidingWindowPlan(h, problem.rounds, window=3), factory,
                                   channel_probs=probabilities)
    assert len(calls) == len(set(map(id, decoder._inners))) == len(problem.sharing)


@pytest.mark.parametrize("width, reads", [(3, 1), (8, 0)])
def test_vibe_materialises_only_the_window_maps_it_uses(monkeypatch, width, reads):
    problem = temporal()
    windows = _SlidingWindowPlan.windows.fget
    calls = []

    def counted(plan):
        calls.append(plan.window_count)
        return windows(plan)

    monkeypatch.setattr(_SlidingWindowPlan, "windows", property(counted))
    decoder = ldpc.Vibe(problem.model, detector_rounds=problem.rounds, window=width, commit=1,
                         proof="syndrome", prior_policy="feedback", backend="scalar", precision="f32", ensemble_size=2)
    assert calls == [len(problem.sharing)] * reads
    assert sharing(decoder._decoder._inners) == (problem.sharing if reads else [0])


SECTORS = [("scalar", "f32", "horizontal"), ("scalar", "f32", "vertical"), ("scalar", "i8", "horizontal"),
           ("auto", "i16", "horizontal"), ("cuda", "f32", "horizontal"), ("cuda", "f32", "vertical"),
           ("cuda", "f64", "horizontal"), ("cuda-nograph", "f32", "horizontal")]


@pytest.mark.parametrize("backend,precision,axis", SECTORS)
def test_sector_windows_share_one_decoder_per_distinct_local_model(backend, precision, axis):
    problem, execution = temporal(), profile(backend)
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", passes=3, iterations_per_pass=[1, 2, 1], ensemble_size=2, layered=True, interface_rule="minsum",
                               axes=axis), precision=precision)
    compiled = compile_windows(plan, problem.model, problem, execution)
    inner = replace(plan, window=None)
    reference = reference_sector(problem, lambda local: inner.compile(local, execution=execution)._decoder)
    assert sharing(compiled._decoder._inners) == problem.sharing
    assert_identical(compiled._decoder, reference, problem)
    # Per-window surfaces keep one entry per window.
    assert len(compiled.diagnostics["inners"]) == len(compiled.explain(8, correction=True)["executors"]) == len(problem.sharing)
    for window, owner in enumerate(reference._inners):
        assert compiled.pass_plan(1, window=window) == owner.pass_plan(1)


EDITS = {  # each changes one timelike fault from round 3 to round 4, or round 3's labels
    "prior": lambda lines, partition: lines.__setitem__(lines.index("error(0.04) D6 D8"), "error(0.045) D6 D8"),
    "observable": lambda lines, partition: lines.__setitem__(lines.index("error(0.03) D7 D9 L0"), "error(0.03) D7 D9 L1"),
    "partition": lambda lines, partition: partition.__setitem__(slice(6, 8), [1, 0]),
}


@pytest.mark.parametrize("change", EDITS)
def test_a_changed_prior_observable_or_partition_separates_window_owners(change):
    problem = temporal(EDITS[change])
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", passes=3, iterations_per_pass=[1, 2, 1], ensemble_size=2, layered=True, interface_rule="minsum"))
    compiled = compile_windows(plan, problem.model, problem, profile("scalar"))
    # Windows 1-4 each hold the change at a different place, so no two of them share.
    assert sharing(compiled._decoder._inners) == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("kind", ["ensemble", "sector"])
def test_cuda_live_stream_over_shared_owners_matches_the_batch(kind):
    from test_cuda_window_stream import _consume
    problem, execution = temporal(), profile("cuda")
    plan = {"ensemble": DecodingPlan("vibe", options=dict(CUDA_MEMBERS, ensemble_size=2), repair=RepairOptions("lsd")),
            "sector": DecodingPlan("vibe", options=dict(method="sector_passing", passes=3, iterations_per_pass=[1, 2, 1], interface_rule="minsum"))}[kind]
    shared = compile_windows(plan, problem.model, problem, execution)._decoder
    inner = replace(plan, window=None)
    if kind == "ensemble":
        reference = reference_pipeline(
            problem, lambda pcm, p: inner.compile(pcm, channel_probs=p, execution=execution)._decoder)
    else:
        reference = reference_sector(problem, lambda source: inner.compile(source, execution=execution)._decoder)
    assert sharing(shared._inners) == problem.sharing
    expected, expected_proof = reference.batch_decode_correction(problem.syndromes, details=True)
    expected_proof = expected_proof.converged
    h, logical = matrices(problem.model)
    for count in (1, 7):
        with shared.start_stream(count) as session:
            physical, _, proof, _ = _consume(session, shared.plan, problem.rounds,
                                             problem.syndromes[:count], h, logical)
        np.testing.assert_array_equal(physical, expected[:count])
        np.testing.assert_array_equal(proof, expected_proof[:count])


def test_two_cuda_windows_over_the_same_sector_inners_take_turns_and_refuse_an_overlap():
    """Calls in turns, and an inner decoder used by itself between them, keep every row; a call during another's raises."""
    problem, execution = temporal(), profile("cuda")
    plan = DecodingPlan("vibe", options=dict(method="sector_passing", passes=3, iterations_per_pass=[1, 2, 1],
                                             ensemble_size=2, layered=True, interface_rule="minsum"))
    first = compile_windows(plan, problem.model, problem, execution)._decoder
    geometry, _, logical = _prepare_sector_windows(
        problem.model, problem.rounds, window=problem.window, commit=problem.commit, rounds=None)
    second = SlidingWindowDecoder.__new__(SlidingWindowDecoder)
    second._initialise(geometry, first._inners, logical, CHUNK)
    want = np.asarray(first.batch_decode(problem.syndromes))
    inner = first._inners[1]
    local = problem.syndromes[:, :inner.model.detector_count]
    alone = np.asarray(inner.batch_decode_correction(local))
    entered, release = Event(), Event()

    class Paused:
        def __array__(self, dtype=None, copy=None):
            entered.set()
            assert release.wait(20), "the test did not release its input"
            return problem.syndromes

    def turns():
        for window in (second, first, second):
            np.testing.assert_array_equal(window.batch_decode(problem.syndromes), want)
            for shot in range(4):
                np.testing.assert_array_equal(window.decode(problem.syndromes[shot]), want[shot])
            np.testing.assert_array_equal(inner.batch_decode_correction(local), alone)

    turns()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(first.batch_decode, Paused())
        try:
            assert entered.wait(20), "the first window did not enter its call"
            for call in (lambda: second.batch_decode(problem.syndromes), lambda: second.decode(problem.syndromes[0]),
                         lambda: second.trim(), lambda: inner.batch_decode_correction(local)):
                with pytest.raises(RuntimeError, match="already in use"):
                    call()
        finally:
            release.set()
        np.testing.assert_array_equal(pending.result(timeout=20), want)
    first.trim()
    turns()
    del first
    gc.collect()
    np.testing.assert_array_equal(second.batch_decode(problem.syndromes), want)
