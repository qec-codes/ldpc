"""The bounded exchange entry of CUDA sector passing (``bounded_reweight_trajectories``).

A launch of more (shot, path) tasks than the device holds of that entry runs it, a smaller launch runs the unbounded
entry, and the two return the same rows: one call of many shots equals the same shots in calls the device holds at once,
and a full chunk with a short last chunk equals the same shots in one chunk. A cohort with a vertical path or a min-sum
path takes an instance of its own of that entry, and so does a launch of more than four times those tasks whose soft
paths all have the three default visits: that instance stores no message of the last visit and decides from their signs.
A call's later launches find most tasks done, so their blocks take the others from a list, one after another; where shots
end early, the second part of a call starts the long paths of a large plan on a block each.
One word for soft paths takes the entry that a list of one word a path takes."""

import numpy as np
import pytest

import ldpc
from _circuits import circuit as packaged_circuit
from ldpc.sector import SectorModel
from _helpers import SectorDecoder, split_launch
from test_sector_cuda import model, require_cuda_device  # noqa: F401  (the device fixture)

stim = pytest.importorskip("stim")

CIRCUIT = "superdense_uniform_d5_p1e-3"


MIXED = ["feedback", "hard_reweight"] * 4
COHORTS = {
    "default": {},
    "vertical path": dict(axes=["horizontal", "horizontal", "vertical", "vertical"] * 2, _node_lane_mode="force",
                          _cooperative_threads=128),
    "four passes": dict(passes=4, iterations_per_pass=[1, 2, 4, 2]),
    "whole-syndrome proof": dict(proof="syndrome"),
    "no repair": dict(repair=None),
    "min-sum path": dict(prior_policy=MIXED, _interface_rule=["minsum", "exact", "exact", "exact"] * 2),
    "soft paths": dict(prior_policy="feedback"),
    "warm soft paths": dict(prior_policy="feedback", _warm=True),
    "four soft paths, five passes": dict(prior_policy="feedback", ensemble_size=4, refinement=0, passes=5,
                                         iterations_per_pass=[1, 2, 4, 2, 4]),
    "one soft path": dict(prior_policy="feedback", ensemble_size=1),
}


def compare_launches(problem, circuit, options):
    """One call that fills the device, the same shots in calls the device holds at once, and the CPU's rows. Half of the
    shots have eight times the circuit's noise: there the messages of a path's last visit change its decisions."""
    decoder = ldpc.Vibe(problem, backend="cuda", **options)
    paths, held = decoder.ensemble_size, decoder._native._bounded_exchange_tasks
    if not held:
        pytest.skip("this CUDA device holds no more blocks of the bounded exchange entry than of the unbounded one")
    small = held // paths  # shots a call of which runs the unbounded entry; the whole call runs the bounded one
    loud = stim.Circuit(str(circuit).replace("(0.001)", "(0.008)"))
    shots = np.concatenate([noise.compile_detector_sampler(seed=11).sample(3 * held // paths) for noise in (circuit, loud)])
    count, shots = len(shots), shots.astype(np.uint8)
    # The first launch of the whole call has more than four times the tasks held: the chunk admits them.
    assert paths * min(count, decoder._native.options["chunk_shots"]) > 4 * held and held >= paths * small > 0
    whole, proved = decoder.batch_decode(shots, details=True)
    whole, proved = np.asarray(whole).copy(), np.asarray(proved.converged).copy()
    parts = [decoder.batch_decode(shots[at:at + small], details=True) for at in range(0, count, small)]
    assert np.array_equal(np.concatenate([np.asarray(rows) for rows, _ in parts]), whole)
    assert np.array_equal(np.concatenate([np.asarray(record.converged) for _, record in parts]), proved)
    host = {name: value for name, value in options.items() if name not in ("_node_lane_mode", "_cooperative_threads")}
    twin = {} if decoder._native.joint_repair else dict(_cuda_twin=True)  # the twin has no joint repair
    rows, record = ldpc.Vibe(problem, precision="f32", **twin, **host).batch_decode(shots, details=True)
    assert np.array_equal(np.asarray(rows), whole) and np.array_equal(np.asarray(record.converged), proved)


@pytest.mark.parametrize("cohort", COHORTS)
def test_a_device_filling_launch_returns_the_rows_of_small_launches(cohort):
    circuit = packaged_circuit(CIRCUIT)
    compare_launches(circuit, circuit, COHORTS[cohort])


def test_long_paths_of_a_split_launch_return_the_rows_of_small_launches():
    """A call whose shots end early, on a plan of more than kLongTaskEntries entries: the second part of the launch returns
    the rows of calls that run every path at once, and those of the CPU. It starts the other paths of the shots that two
    paths leave open, and of no other shot, and those paths solve the repairs that they solve in small calls. After a call
    whose shots all stay open the decoder starts every path at once."""
    circuit = packaged_circuit("bb90_uniform_d10_p3e-3_xz")
    problem = SectorModel.from_circuit(circuit)
    assert sum(problem.sector_matrix(sector).nnz for sector in (0, 1)) > 20000
    build = lambda: ldpc.Vibe(circuit, backend="cuda", _commit_columns=b"", _joint_repair=False)  # as the CPU twin
    limit = split_launch(build(), 2)
    if not limit:
        pytest.skip("this CUDA device splits no launch that its chunk admits")
    shots = circuit.compile_detector_sampler(seed=15).sample(limit + 200).astype(np.uint8)
    host = ldpc.Vibe(circuit, precision="f32", _cuda_twin=True, _commit_columns=b"")

    def decode(decoder, shots, size):
        """The rows and flags of the shots in calls of ``size``, and the paths and repairs of all those calls."""
        rows, flags, work = [], [], np.zeros(2, int)
        for at in range(0, len(shots), size):
            some, record = decoder.batch_decode(shots[at:at + size], details=True)
            rows.append(np.asarray(some).copy())
            flags.append(np.asarray(record.converged).copy())
            work += [decoder._native.counters[name] for name in ("paths_started", "sector_repairs")]
        return np.concatenate(rows), np.concatenate(flags), work

    def left_open(shot):
        host.decode(shot, num_threads=1)
        return host.counters["paths_started"] > 2

    left = np.array([left_open(shot) for shot in shots])
    assert 20 < left.sum() < len(shots) // 2
    for some, others in ((shots, left.sum()), (np.resize(shots[left], (limit + 1, shots.shape[1])), limit + 1)):
        decoder = build()
        whole, small = decode(decoder, some, len(some)), decode(build(), some, min(limit, 256))
        rows, record = host.batch_decode(some, details=True)
        for got in (whole, small):
            assert np.array_equal(got[0], np.asarray(rows)) and np.array_equal(got[1], np.asarray(record.converged))
        assert whole[2][0] == 2 * len(some) + (decoder.ensemble_size - 2) * others
    assert np.array_equal(whole[2], small[2])  # in the second pair every shot starts every path, in both sizes
    rows, _, work = decode(decoder, shots, len(shots))
    assert np.array_equal(rows, np.asarray(host.batch_decode(shots))) and work[0] == decoder.ensemble_size * len(shots)


@pytest.mark.parametrize("few", [1, 2, 5])
def test_a_group_of_hundreds_of_faults_returns_the_rows_of_small_launches(few):
    """A sector of `few` detectors gathers hundreds of faults in a group: its frame holds them in a row."""
    circuit = packaged_circuit(CIRCUIT)
    labels = np.zeros(circuit.num_detectors, int)
    labels[len(labels) // 2:][:few] = 1
    compare_launches(SectorModel.from_circuit(circuit, partition=labels.tolist()), circuit, {})


@pytest.mark.parametrize("tail", [1, 63, 64, 65, 127, 128, 129, 511, 512, 513])
def test_a_short_last_chunk_returns_the_rows_of_the_whole_call(tail):
    """The last chunk of a call takes the entry of its own size: one shot, a launch the device holds, or a larger one."""
    circuit = packaged_circuit(CIRCUIT)
    decoder = ldpc.Vibe(circuit, backend="cuda")
    paths, held = decoder.ensemble_size, decoder._native._bounded_exchange_tasks
    chunk = max(5 * held // paths, 600)
    shots = circuit.compile_detector_sampler(seed=12).sample(chunk + tail).astype(np.uint8)
    whole, proved = decoder.batch_decode(shots, details=True)
    split = ldpc.Vibe(circuit, backend="cuda", chunk_shots=chunk)
    for block in (chunk + tail, tail):  # the tail after a full chunk of the same call, then as a call of its own
        rows, record = split.batch_decode(shots[-block:], details=True)
        assert np.array_equal(np.asarray(rows), np.asarray(whole)[-block:])
        assert np.array_equal(np.asarray(record.converged), np.asarray(proved.converged)[-block:])


SOFT = {
    "eight paths": {},
    "one path": dict(ensemble_size=1),
    "warm visits": dict(_warm=True),
    "whole-syndrome proof": dict(proof="syndrome"),
    "a window": dict(window=3, commit=1),
    "an early end": dict(_commit_columns=b""),
    "every path": dict(stop_at_first_valid_path=False),
}


@pytest.mark.parametrize("shape", SOFT)
def test_one_word_for_soft_paths_decodes_as_the_same_word_for_every_path(shape):
    """``prior_policy="feedback"`` runs the exchange entry that a list of one word a path runs, with its rows."""
    circuit = packaged_circuit(CIRCUIT)
    paths = SOFT[shape].get("ensemble_size", 8)
    loud = stim.Circuit(str(circuit).replace("(0.001)", "(0.008)"))
    shots = np.concatenate([noise.compile_detector_sampler(seed=13).sample(2048) for noise in (circuit, loud)]).astype(np.uint8)
    results = []
    for policy in ("feedback", ["feedback"] * paths):
        decoder = ldpc.Vibe(circuit, backend="cuda", prior_policy=policy, **SOFT[shape])
        rows, record = decoder.batch_decode(shots, details=True)
        rows, kernels = np.asarray(rows).copy(), []
        if "window" not in SOFT[shape]:  # a window's counters name no kernel
            kernels.append(decoder.counters["kernel"])
        for row, shot in zip(rows[:3], shots):  # one shot runs the entry of its own width
            assert np.array_equal(np.asarray(decoder.decode(shot)), row)
            if kernels:
                kernels.append(decoder.counters["kernel"])
        results.append((rows, np.asarray(record.converged).copy(), kernels))
    word, each = results
    assert np.array_equal(word[0], each[0]) and np.array_equal(word[1], each[1])
    assert word[2] == each[2] and all(word[2])


@pytest.mark.parametrize("end", [dict(_commit_columns=b""), dict(stop_at_first_valid_path=False)], ids=["early end", "every path"])
def test_soft_paths_of_different_visit_plans_return_the_rows_of_the_cpu(end):
    """A list of words refuses such paths, so one word is their only way to the exchange entry."""
    circuit = packaged_circuit(CIRCUIT)
    model = SectorModel.from_circuit(circuit)
    rows = [list(range(model.sector_matrix(sector, rewritten=True, dense=True).shape[0])) for sector in (0, 1)]
    options = dict(ensemble_size=6, _explicit_orders=[*rows * 3, *(order[::-1] for order in rows * 3)], refinement=32,
                   _path_visit_options=[[2, 5, 0], [5, 5, 1], [4, 5, 0], [2, 5, 1], [5, 5, 0], [4, 5, 1]],
                   prior_policy="feedback", **end)
    loud = stim.Circuit(str(circuit).replace("(0.001)", "(0.008)"))
    shots = np.concatenate([noise.compile_detector_sampler(seed=14).sample(4096) for noise in (circuit, loud)]).astype(np.uint8)
    card = SectorDecoder(model, backend="cuda", **options)
    host = SectorDecoder(model, precision="f32", _cuda_twin=True, **options)
    for entry in ("batch_decode", "batch_decode_correction"):
        rows, record = getattr(card, entry)(shots, details=True)
        expected, proved = getattr(host, entry)(shots, details=True)
        assert np.array_equal(np.asarray(rows), np.asarray(expected))
        assert np.array_equal(np.asarray(record.converged), np.asarray(proved.converged))
    assert "_segmented_" in card.counters["kernel"]
    for row, shot in zip(np.asarray(expected)[-8:], shots[-8:]):
        assert np.array_equal(np.asarray(card.decode_correction(shot)), row)
