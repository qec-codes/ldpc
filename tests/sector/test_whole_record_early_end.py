"""The early end of a whole record's paths: a shot stops once the paths that prove the logicals of the cheapest proof
outnumber the others by two, on CUDA as on the CPU.

``SectorOptions::commit_votes`` states the rule. The oracle of ``test_window_early_end.py`` works it out a second time
from decoders of one path each, here with the logicals a proof flips as its vote.
"""


import numpy as np
import pytest

import ldpc
from ldpc.sector import SectorModel
from _circuits import circuit as packaged_circuit, parent_matrices
from _helpers import SectorDecoder, process_scalar_capped, rows_and_flags, sector_cuda_owner, split_launch
from test_window_early_end import MIXED, PATHS, SOFT, paths, problem, the_rule

stim = pytest.importorskip("stim")

WHOLE = dict(_commit_columns=b"")


def logicals(decoder, shot):
    return np.asarray(decoder.decode(shot)).tobytes()


@pytest.mark.parametrize("precision", ["i16", "f32"])
@pytest.mark.parametrize("proof, policies", [("syndrome", MIXED), ("logical_sector", MIXED), ("syndrome", SOFT)],
                         ids=["syndrome", "logical_sector", "soft"])
def test_a_shot_ends_once_the_paths_of_one_class_lead_by_two(proof, policies, precision):
    model, _, shots, _ = problem("syndrome")
    ran = the_rule(model, shots, logicals, proof, precision, policies, lambda votes, count: 2 * votes - count >= 2)
    assert (ran == 2).any() and (ran > 2).any() and (ran == 0).any(), np.bincount(ran)
    # A proof of one sector has no whole correction, so there the logicals themselves are compared.
    entry = "batch_decode_correction" if proof == "syndrome" else "batch_decode"
    batch = lambda decoder, threads: rows_and_flags(  # noqa: E731
        getattr(decoder, entry)(shots, num_threads=threads, details=True))
    ends = {m: batch(paths(model, m, proof, precision, policies), 1) for m in range(2, PATHS + 1)}
    want, flags = [np.stack([ends[m or PATHS][k][i] for i, m in enumerate(ran)]) for k in (0, 1)]
    flips = want @ parent_matrices(model)[1].T % 2 if proof == "syndrome" else want
    decoder = paths(model, PATHS, proof, precision, policies, **WHOLE)
    for threads in (1, 4, 0):
        answers = [(batch(decoder, threads), want)]
        if proof == "syndrome":
            answers.append((rows_and_flags(decoder.batch_decode(shots, num_threads=threads, details=True)), flips))
        for got, wanted in answers:
            assert np.array_equal(got[0], wanted) and np.array_equal(got[1], flags), f"batch on {threads} threads"
    decoder = paths(model, PATHS, proof, precision, policies, **WHOLE)
    for threads in (1, 4):
        for shot, flip, count in zip(shots, flips, ran):
            assert np.array_equal(decoder.decode(shot, num_threads=threads), flip), f"single shots on {threads} threads"
            assert threads > 1 or decoder.counters["paths_started"] <= (count or PATHS)
    if proof == "syndrome":  # every path, another lead and a window's two votes are told apart
        for fault in (dict(_commit_votes=0), dict(_commit_votes=1), dict(_commit_votes=4),
                      dict(_commit_columns=bytes([1]) * len(model.parents))):
            other = paths(model, PATHS, proof, precision, policies, **{**WHOLE, **fault})
            assert not np.array_equal(batch(other, 1)[0], want), fault


def test_vibe_ends_a_whole_record_early_and_names_it():
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=3, after_clifford_depolarization=0.01)
    early = lambda **options: ldpc.Vibe(circuit, **options)._native.options.get("vote_lead", 0)  # noqa: E731
    assert early() == early(ensemble_size=2) == early(proof="syndrome") == 2
    assert early(stop_at_first_valid_path=False) == early(stop_at_first_valid_path=True) == 0
    assert early(ensemble_size=1) == early(correction_limit=2) == early(_path_refill=True) == early(_commit_votes=0) == 0
    decoder = ldpc.Vibe(circuit)
    assert "early end: 2 more paths prove the logicals" in decoder.explain()["description"]
    assert "early end" not in ldpc.Vibe(circuit, stop_at_first_valid_path=False).explain()["description"]
    assert ldpc.Vibe.from_configuration(circuit, decoder.configuration())._native.options == decoder._native.options
    # Without observables there are no classes to agree on: every path runs.
    dem = stim.DetectorErrorModel("\n".join(line for line in str(circuit.detector_error_model()).replace(" L0", "").splitlines()
                                            if "logical_observable" not in line))
    labels = SectorModel.from_circuit(circuit).partition.labels
    bare = SectorDecoder(SectorModel.from_dem(dem, partition=list(labels)), ensemble_size=4, proof="syndrome", **WHOLE)
    started = set()
    for shot in circuit.compile_detector_sampler(seed=1).sample(64).astype(np.uint8):
        bare.decode(shot, num_threads=1)
        started.add(bare.counters["paths_started"])
    assert 4 in started and started <= {0, 1, 4}, started  # 1: its correction is certified as the one cheapest


@pytest.mark.parametrize("options", [{}, {"proof": "syndrome"}], ids=["vibe", "syndrome"])
def test_a_batch_starts_a_path_and_solves_a_repair_once(options):
    """A shot that its tile leaves unsettled goes on with its next path. So a batch, in one block of shots or several,
    starts the paths and solves the repairs that its shots start and solve one by one. A scalar batch can start more paths,
    and solve their repairs."""
    noise = dict.fromkeys(("after_clifford_depolarization", "before_measure_flip_probability",
                           "after_reset_flip_probability"), 0.006)
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=3, **noise)
    shots = circuit.compile_detector_sampler(seed=31).sample(9000).astype(np.uint8)
    decoder = ldpc.Vibe(circuit, **options)

    def work():
        ran = decoder.counters
        # What a visit runs again (paths_rederived) and the solves inside a path's visits stay out.
        return np.array([ran["shots"], ran["paths_started"], ran["sector_repairs"] - ran["auxiliary_repairs"],
                         ran["checkpoint0_repairs"], ran["sector_repair_routes"], ran["unresolved"]])

    rows, alone = [], 0
    for shot in shots:
        rows.append(decoder.decode(shot, num_threads=1))
        alone += work()
    assert alone[1] < 4 * len(shots) and alone[3] > 100, alone
    for threads in (1, 3):
        assert np.array_equal(decoder.batch_decode(shots, num_threads=threads), np.stack(rows)), threads
        spent = work()
        more = [1, 2] if process_scalar_capped() else []
        assert np.array_equal(np.delete(spent, more), np.delete(alone, more)) and (spent >= alone).all(), threads


@pytest.mark.parametrize("options", [{}, {"proof": "syndrome"}, {"axes": "vertical"}, {"stop_at_first_valid_path": False}],
                         ids=["vibe", "syndrome", "vertical", "every_path"])
def test_batches_and_single_shots_end_alike(options):
    """Enough shots that a batch fills its tiles again between two paths, at any lane width and thread count."""
    circuit = packaged_circuit("superdense_uniform_d5_p3e-3")
    shots = circuit.compile_detector_sampler(seed=29).sample(1500).astype(np.uint8)
    decoder = ldpc.Vibe(circuit, **options)
    rows, flags = rows_and_flags(decoder.batch_decode(shots, num_threads=1, details=True))
    assert decoder.counters["paths_started"] < 5 * len(shots) or "stop_at_first_valid_path" in options
    joint = decoder.counters["joint_repairs"]  # shots that a repair of both sectors decides
    assert joint > 0
    scalar = ldpc.Vibe(circuit, backend="scalar", **options)
    assert np.array_equal(scalar.batch_decode(shots[:200], num_threads=1), rows[:200])
    for threads in (2, 5, 0):
        again, satisfied = rows_and_flags(decoder.batch_decode(shots, num_threads=threads, details=True))
        assert np.array_equal(again, rows) and np.array_equal(satisfied, flags), threads
        assert decoder.counters["joint_repairs"] == joint, threads
    for threads in (1, 3, 8):
        assert np.array_equal(np.vstack([decoder.decode(shot, num_threads=threads) for shot in shots[:200]]), rows[:200]), threads
    for size in (1, 7, 100):
        assert np.array_equal(np.vstack([decoder.batch_decode(shots[i:i + size]) for i in range(0, 200, size)]), rows[:200 + (-200) % size]), size


@pytest.mark.parametrize("options, repairs", [
    (dict(precision="i8", fractional_bits=3), False), (dict(precision="i8", fractional_bits=2), False), (dict(precision="i8"), True),
    (dict(precision="i8", fractional_bits=0), True), (dict(precision="i16", fractional_bits=8), True),
    (dict(precision=["f32", "i8"] * 4, fractional_bits=[0, 2] * 4), False), (dict(precision=["f32", "i8"] * 4), True),
    (dict(precision="i8", fractional_bits=[1] * 7 + [2]), False)],
    ids=["three_bits", "two_bits", "one_bit", "no_bit", "sixteen", "a_path_of_two", "paths_of_one", "a_count_a_path"])
@pytest.mark.filterwarnings("ignore::ldpc.QuantizationWarning")
def test_messages_of_a_small_range_leave_the_joint_repair_out(options, repairs):
    circuit = packaged_circuit("superdense_uniform_d5_p3e-3")
    shots = circuit.compile_detector_sampler(seed=29).sample(1500).astype(np.uint8)
    decoder, without, named = (ldpc.Vibe(circuit, **options, **more) for more in ({}, {"_joint_repair": False}, {"_joint_repair": True}))
    assert (decoder._native.joint_repair, named._native.joint_repair) == (repairs, True)
    rows = decoder.batch_decode(shots)
    assert np.array_equal(rows, (named if repairs else without).batch_decode(shots))
    record = decoder.configuration()
    assert "joint_repair" not in str(record)
    assert np.array_equal(ldpc.Vibe.from_configuration(circuit, record).batch_decode(shots), rows)


@pytest.mark.parametrize("size", [8, 4])
def test_vibe_ends_a_whole_record_on_a_card_as_on_the_cpu(size):
    """The predictions of the CPU's default in the same number format, from one shot, from many, and on both sides of the
    launch size above which the last paths wait for the first two (``voting_paths``). Some of these shots have another
    answer once every path runs."""
    circuit = packaged_circuit("superdense_uniform_d5_p3e-3")
    sector_cuda_owner(SectorModel.from_circuit(circuit))  # or a skip
    shots = circuit.compile_detector_sampler(seed=3).sample(16384).astype(np.uint8)
    card = ldpc.Vibe(circuit, backend="cuda", ensemble_size=size)
    every = ldpc.Vibe(circuit, backend="cuda", ensemble_size=size, stop_at_first_valid_path=False)
    assert card._native.options["vote_lead"] == 2 and "vote_lead" not in every._native.options
    rows, flags = rows_and_flags(ldpc.Vibe(circuit, precision="f32", ensemble_size=size).batch_decode(shots, details=True))
    other = np.union1d(0, np.flatnonzero((every.batch_decode(shots) != rows).any(axis=1)))  # shot 0 beside them
    assert len(other) < 20
    limit = split_launch(card, 2)
    first = np.r_[other, np.setdiff1d(np.arange(len(shots)), other)]
    sides = [np.resize(first, count) for count in (limit, limit + 1)] if limit else []
    for some in (first[:1], first[:300], np.random.default_rng(7).permutation(len(shots)), *sides):
        got, proved = rows_and_flags(card.batch_decode(shots[some], details=True))
        assert np.array_equal(got, rows[some]) and np.array_equal(proved, flags[some]), len(some)
    assert np.array_equal(np.vstack([card.decode(shot) for shot in shots[other]]), rows[other])
    if not limit:
        pytest.skip("this CUDA device splits no launch that its chunk admits: the two sides of that size stay uncovered")
