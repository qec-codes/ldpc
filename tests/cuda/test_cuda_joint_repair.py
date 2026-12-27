"""The joint repair of both sectors on the device (``gpu/sector_joint.cuh``) gives the predictions of the CPU's."""
import functools
import itertools

import numpy as np
import pytest
import ldpc

from _circuits import circuit, circuit_syndromes
from _helpers import skip_without_cuda

stim = pytest.importorskip("stim")

EVERY_PATH = {"stop_at_first_valid_path": False}
#: A circuit, its noise and options: the joint repair takes at least 66 of 2,000 shots.
CASES = {
    "surface_d3": ("surface_uniform_d3_z_p1e-3", "0.02", {}),
    "surface_d5": ("surface_uniform_d5_x_p1e-3", "0.008", {}),
    "superdense_d3": ("superdense_uniform_d3_p1e-3", "0.008", {}),
    "superdense_d5": ("superdense_uniform_d5_p1e-3", "0.004", {}),
    "superdense_d5_every_path": ("superdense_uniform_d5_p1e-3", "0.004", EVERY_PATH),
    "superdense_d3_long": ("superdense_uniform_d3_p1e-3", "0.008", {}),
    "paired": (None, None, {"partition": [0] * 7 + [1] * 15}),
    "bb72": ("bb72_uniform_d6_p1e-3_xz", "0.004", {}),
}
#: Faults beside those of the circuit that the correction of every shot of a long case has.
LONE_FAULTS = 122


def lengthened(source, shots):
    """The circuit's model with more detectors, each with a fault of its own and set in every shot. Some corrections then
    have more than the 128 faults that the joint repair takes."""
    model = source.detector_error_model()
    place = model.get_detector_coordinates(0)[0]
    for detector in range(source.num_detectors, source.num_detectors + LONE_FAULTS):
        target = [stim.DemTarget.relative_detector_id(detector)]
        model.append("error", 0.1, target)
        model.append("detector", place, target)
    return model, np.hstack([shots, np.ones((len(shots), LONE_FAULTS), dtype=shots.dtype)])


def paired(count, seed=28):
    """A random model of 128 faults, each of which flips detectors of both sectors, and `count` shots of it. A start may
    then set a group that no fault sets alone."""
    rng = np.random.default_rng(seed)
    groups = []
    for sector in (range(7), range(7, 22)):
        few = [some for number in (1, 2, 3) for some in itertools.combinations(sector, number)]
        groups.append([few[k] for k in rng.choice(len(few), 2 * len(sector), replace=False)])
    logical = rng.integers(0, 2, len(groups[0]))
    pairs = [divmod(int(k), len(groups[1])) for k in rng.choice(len(groups[0]) * len(groups[1]), 128, replace=False)]
    chance = rng.uniform(0.005, 0.05, len(pairs))
    model, flips = stim.DetectorErrorModel(), np.zeros((len(pairs), 22), dtype=np.uint8)
    for (a, b), p, flipped in zip(pairs, chance, flips):
        detectors = groups[0][a] + groups[1][b]
        flipped[list(detectors)] = 1
        targets = [stim.DemTarget.relative_detector_id(detector) for detector in detectors]
        model.append("error", p, targets + [stim.DemTarget.logical_observable_id(0)] * int(logical[a]))
    return model, (rng.random((count, len(pairs))) < chance).astype(np.uint8) @ flips % 2


@functools.cache
def reference(case):
    """The case's problem, its shots, and the CPU's predictions, proofs and joint repairs with the joint repair and
    without it."""
    name, noise, options = CASES[case]
    if name:
        source = circuit(name, p=noise)
        shots = circuit_syndromes(source, 2000, 29)
    else:
        source, shots = paired(2000)
    if case.endswith("long"):
        source, shots = lengthened(source, shots)
    rows = []
    for joint in ({}, {"_joint_repair": False}):
        decoder = ldpc.Vibe(source, precision="f32", **options, **joint)
        found, record = decoder.batch_decode(shots, details=True)
        rows.append((np.array(found), np.array(record.converged), decoder.counters["joint_repairs"]))
    return source, shots, *rows


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_batch_has_the_rows_of_the_cpu(case):
    skip_without_cuda()
    source, shots, (rows, proved, opened), (without, _, none) = reference(case)
    options = CASES[case][2]
    decoder = ldpc.Vibe(source, backend="cuda", **options)
    found, record = decoder.batch_decode(shots, details=True)
    np.testing.assert_array_equal(found, rows)
    np.testing.assert_array_equal(record.converged, proved)
    assert decoder.counters["joint_repairs"] == opened > 0 == none
    assert (rows != without).any(), "the joint repair changes an answer"
    off = ldpc.Vibe(source, backend="cuda", _joint_repair=False, **options)
    np.testing.assert_array_equal(off.batch_decode(shots), without)
    assert off.counters["joint_repairs"] == 0


@pytest.mark.parametrize("beside", ("D0", "D0 D1"), ids=("a_fault", "a_loop"))
def test_equal_keys_of_other_faults_change_no_answer(beside):
    """The loops find a fault by a 64-bit key of what it flips. The keys of these 24 detectors cancel, so the last fault has
    the key of another one or of a loop, and is cheaper, but does not explain the shot."""
    skip_without_cuda()
    cancel = (6, 10, 15, 16, 17, 24, 27, 29, 30, 31, 36, 38, 39, 43, 48, 49, 50, 51, 56, 60, 63, 65, 67, 69)
    model = stim.DetectorErrorModel("error(0.1) D0 D1 L0\nerror(0.2) D0\nerror(0.2) D1\nerror(0.1) D2\n"
                                    f"error(0.4) {beside} " + " ".join(f"D{k}" for k in cancel))
    decoder = ldpc.Vibe(model, backend="cuda", partition=[0, 0, 1] + [0] * 67, min_sum_normalization=[0.125, 1.0])
    assert decoder.decode((np.arange(70) < 3).astype(np.uint8)) == [1]
    assert decoder.counters["joint_repairs"] == 1


@pytest.mark.parametrize("options", (dict(chunk_shots=300), dict(chunk_shots=300, stream_chunks=True), dict(chunk_shots=1)),
                         ids=("chunks", "streamed", "one_shot_chunks"))
def test_chunks_have_the_rows_of_the_batch(options):
    """A call gathers the opened shots of its chunks for one joint repair, or for several where they are many."""
    skip_without_cuda()
    source, shots, (rows, *_), _ = reference("superdense_d5")
    count = 200 if options["chunk_shots"] == 1 else len(shots)
    decoder, whole = (ldpc.Vibe(source, backend="cuda", **keywords) for keywords in (options, {}))
    whole.batch_decode(shots[:count])
    for _ in range(2):
        np.testing.assert_array_equal(decoder.batch_decode(shots[:count]), rows[:count])
        assert decoder.counters["joint_repairs"] == whole.counters["joint_repairs"]


@pytest.mark.parametrize("case, count", (("superdense_d5", 100), ("bb72", 300)))
def test_single_shots_have_the_rows_and_the_repairs_of_a_batch(case, count):
    """A pass of the joint repair has more slots than the launch has shots, and a slot stands for a shot there: the counts
    of the shots stay their own."""
    skip_without_cuda()
    source, shots, (rows, *_), _ = reference(case)
    decoder = ldpc.Vibe(source, backend="cuda")
    work = {"sector_repairs": 0, "joint_repairs": 0}
    for shot in range(count):
        np.testing.assert_array_equal(decoder.decode(shots[shot]), rows[shot])
        for name in work:
            work[name] += decoder.counters[name]
    assert work["joint_repairs"]
    for size in (100, 50, 7):
        found = dict.fromkeys(work, 0)
        for first in range(0, count, size):
            decoder.batch_decode(shots[first:min(first + size, count)])
            for name in work:
                found[name] += decoder.counters[name]
        assert found == work, size
