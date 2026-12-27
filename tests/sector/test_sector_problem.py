"""``SectorModel.sector_problem``: one sector's problem for the full decoder classes.

The restriction keeps the sector's rows of the original detector matrix, the
parents with a detector there as columns with their own probabilities, and the
model's observables unchanged; it refuses when the logical has support outside
the sector. A full class decodes it on either backend.
"""

from __future__ import annotations


import numpy as np
import pytest

import ldpc
from _helpers import dense_pcm, skip_without_cuda
from _circuits import circuit as packaged_circuit

stim = pytest.importorskip("stim")
from ldpc._sector.model import _SectorProblem  # noqa: E402
from ldpc.sector import SectorModel  # noqa: E402
from ldpc._sector.model import original_parent_matrices  # noqa: E402


def _model(distance: int = 5):
    circuit = packaged_circuit(f"superdense_uniform_d{distance}_p3e-3")
    return circuit, SectorModel.from_circuit(circuit)


def _unmerged(model, problem):
    """The sector's rows and the parents with support there, sliced from the original matrices."""
    h, probs, logical = original_parent_matrices(model)
    h, logical = dense_pcm(h), dense_pcm(logical)
    columns = np.flatnonzero(h[problem.detectors].any(axis=0))
    return h[np.ix_(problem.detectors, columns)], probs[columns], logical[:, columns], columns, logical


def test_the_restriction_is_the_merged_sector_of_the_original_matrices():
    _, model = _model()
    problem = model.sector_problem()
    assert isinstance(problem, _SectorProblem)
    sector = int(model.partition.labels[problem.detectors[0]])
    np.testing.assert_array_equal(problem.detectors, model.sector_detectors(sector))
    h_s, p_s, l_s, columns, logical = _unmerged(model, problem)
    hm, lm = dense_pcm(problem.check_matrix), dense_pcm(problem.logical_observables)
    # Every observable-flipping parent is kept, so no observable loses a column.
    assert not logical[:, np.setdiff1d(np.arange(model.parent_count), columns)].any()
    # The members partition the kept parents; each member's column is its merged column.
    members = np.concatenate(problem.parent_groups)
    np.testing.assert_array_equal(np.sort(members), columns)
    where = {int(parent): k for k, parent in enumerate(columns)}
    for c, group in enumerate(problem.parent_groups):
        assert group.tolist() == sorted(group.tolist())
        assert problem.parents[c] == group[0], "the representative is the lowest-index member"
        folded = 0.0
        for parent in group:
            k = where[int(parent)]
            np.testing.assert_array_equal(h_s[:, k], hm[:, c])
            np.testing.assert_array_equal(l_s[:, k], lm[:, c])
            folded = folded + p_s[k] - 2.0 * folded * p_s[k]
        assert problem.channel_probs[c] == folded
        backwards = 0.0
        for parent in group[::-1]:
            backwards = backwards + p_s[where[int(parent)]] - 2.0 * backwards * p_s[where[int(parent)]]
        assert problem.channel_probs[c] == pytest.approx(backwards, rel=1e-12)
    assert np.all(np.diff(problem.parents) > 0)
    # No two remaining columns are identical.
    keys = {(hm[:, c].tobytes(), lm[:, c].tobytes()) for c in range(hm.shape[1])}
    assert len(keys) == hm.shape[1] < columns.size
    assert model.sector_problem(sector).parents.tolist() == problem.parents.tolist()


def test_a_merged_correction_scores_as_the_unmerged_problem():
    circuit, model = _model()
    problem = model.sector_problem()
    h_s, _, l_s, columns, _ = _unmerged(model, problem)
    detections = circuit.compile_detector_sampler(seed=1162).sample(200)
    syndromes = np.ascontiguousarray(detections[:, problem.detectors], dtype=np.uint8)
    decoder = ldpc.BpLsdDecoder(problem.check_matrix, channel_probs=problem.channel_probs, max_iterations=4)
    bits = np.asarray(decoder.batch_decode_correction(syndromes, num_threads=1), dtype=np.int64)
    # The merged column names its representative; on the unmerged problem that parent alone.
    unmerged = np.zeros((bits.shape[0], columns.size), dtype=np.int64)
    unmerged[:, np.searchsorted(columns, problem.parents)] = bits
    np.testing.assert_array_equal((unmerged @ h_s.T.astype(np.int64)) % 2, syndromes)
    np.testing.assert_array_equal((unmerged @ l_s.T.astype(np.int64)) % 2,
                                  (bits @ dense_pcm(problem.logical_observables).T.astype(np.int64)) % 2)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_a_full_class_decodes_the_sector_syndrome(precision):
    circuit, model = _model()
    problem = model.sector_problem()
    detections, observables = circuit.compile_detector_sampler(seed=1162).sample(300, separate_observables=True)
    syndromes = np.ascontiguousarray(detections[:, problem.detectors], dtype=np.uint8)
    decoder = ldpc.BpLsdDecoder(problem.check_matrix, channel_probs=problem.channel_probs,
                                 max_iterations=4, precision=precision)
    bits = decoder.batch_decode_correction(syndromes, num_threads=1)
    bits = np.asarray(bits, dtype=np.int64)
    h = dense_pcm(problem.check_matrix).astype(np.int64)
    np.testing.assert_array_equal((bits @ h.T) % 2, syndromes)
    predicted = (bits @ dense_pcm(problem.logical_observables).astype(np.int64).T) % 2
    assert np.mean(np.any(predicted != observables, axis=1)) < 0.5


def test_vibe_on_one_sector_preserves_the_scalar_result_and_the_sector_proof():
    circuit, model = _model()
    problem = model.sector_problem()
    detections = circuit.compile_detector_sampler(seed=1162).sample(96)
    shots = np.ascontiguousarray(detections[:, problem.detectors], dtype=np.uint8)
    options = dict(channel_probs=problem.channel_probs, logical_observables=problem.logical_observables,
                   ensemble_size=8, max_iterations=5, refinement=32)
    decoder = ldpc.Vibe(problem.check_matrix, **options)
    scalar = ldpc.Vibe(problem.check_matrix, backend="scalar", **options)
    bits, info = decoder.batch_decode_correction(shots, num_threads=8, details=True)
    np.testing.assert_array_equal(bits, scalar.batch_decode_correction(shots, num_threads=1))
    np.testing.assert_array_equal((dense_pcm(problem.check_matrix) @ bits.T).T % 2, shots)
    logical = (dense_pcm(problem.logical_observables) @ bits.T).T % 2
    np.testing.assert_array_equal([decoder.decode(shot) for shot in shots], logical)
    assert np.all(info.converged)


def test_a_logical_with_support_in_both_sectors_is_refused():
    # L0 is flipped by a parent seen only in sector 0 and by one seen only in sector 1.
    dem = stim.DetectorErrorModel("""
        error(0.1) D0 L0
        error(0.1) D1 L0
        error(0.1) D0 D1
    """)
    model = SectorModel.from_dem(dem, partition=[0, 1])
    with pytest.raises(ValueError, match="no sector-only form: the logical has support in both sectors"):
        model.sector_problem()
    for sector in (0, 1):
        with pytest.raises(ValueError, match=f"support outside sector {sector}"):
            model.sector_problem(sector)
    undetectable = SectorModel.from_dem(stim.DetectorErrorModel("error(0.1) L0\nerror(0.1) D0 D1"),
                                        partition=[0, 1])
    with pytest.raises(ValueError, match="parent 0 flips an observable and has no detector, so the logical has support outside every sector"):
        undetectable.sector_problem()
    with pytest.raises(ValueError, match="sector must be 0 or 1"):
        SectorModel.from_dem(stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.1) D1"),
                             partition=[0, 1]).sector_problem(2)


def test_a_column_above_one_half_is_refused():
    # A full class reads p >= 1/2 as not flipped: on the zero syndrome it would predict L0 = 0, which is always 1 here.
    for probability in (1, 0.7):
        model = SectorModel.from_dem(stim.DetectorErrorModel(f"error({probability}) D0 L0\nerror(0.1) D0"),
                                     partition=[0])
        with pytest.raises(ValueError, match=r"^no sector-only form: column 0 has probability .* above 1/2"):
            model.sector_problem()
    assert SectorModel.from_dem(stim.DetectorErrorModel("error(0.5) D0 L0\nerror(0.1) D0"),
                                partition=[0]).sector_problem().channel_probs.max() == 0.5


def test_cpu_and_cuda_decode_it_through_the_same_class():
    # The two backends' BP stages are not byte-identical in general, so each
    # backend is held to itself: the helper's problem decodes exactly as the
    # same matrix handed over as a dense array, and every correction
    # satisfies the sector syndrome.
    circuit, model = _model()
    problem = model.sector_problem()
    by_hand = dense_pcm(problem.check_matrix)
    probs = problem.channel_probs
    detections = circuit.compile_detector_sampler(seed=1162).sample(300)
    syndromes = np.ascontiguousarray(detections[:, problem.detectors], dtype=np.uint8)
    for backend in ("cpu", "cuda"):
        options = dict(max_iterations=4, precision="f32")
        if backend == "cuda":
            skip_without_cuda()
            options["backend"] = "cuda"
        helper = ldpc.BpLsdDecoder(problem.check_matrix, channel_probs=problem.channel_probs, **options)
        manual = ldpc.BpLsdDecoder(by_hand, channel_probs=probs, **options)
        rows = [np.asarray(out, dtype=np.uint8)
                for out in (helper.batch_decode(syndromes), manual.batch_decode(syndromes))]
        np.testing.assert_array_equal(rows[0], rows[1])
        np.testing.assert_array_equal((rows[0].astype(np.int64) @ by_hand.T.astype(np.int64)) % 2, syndromes)


def test_a_lifted_correction_scores_the_same_observables_as_the_whole_model():
    circuit, model = _model()
    problem = model.sector_problem()
    detections = circuit.compile_detector_sampler(seed=1162).sample(200)
    syndromes = np.ascontiguousarray(detections[:, problem.detectors], dtype=np.uint8)
    decoder = ldpc.BpLsdDecoder(problem.check_matrix, channel_probs=problem.channel_probs, max_iterations=4)
    bits = np.asarray(decoder.batch_decode_correction(syndromes, num_threads=1), dtype=np.int64)
    lifted = np.zeros((bits.shape[0], model.parent_count), dtype=np.int64)
    lifted[:, problem.parents] = bits
    _, _, logical = original_parent_matrices(model)
    np.testing.assert_array_equal((lifted @ dense_pcm(logical).T.astype(np.int64)) % 2,
                                  (bits @ dense_pcm(problem.logical_observables).T.astype(np.int64)) % 2)


def test_a_model_without_observable_entries_is_answered_not_crashed():
    # Empty CSR index lists must stay integer arrays: the call answers.
    model = SectorModel.from_dem(stim.DetectorErrorModel("error(0.1) D0"), partition=[0])
    problem = model.sector_problem(0)
    assert problem.check_matrix.bit_count == 1 and problem.logical_observables.check_count == 0


def _priors(name, first, signed):
    """Probabilities for the parents of ``first``: other ones, some of them equal, and in ``fixed`` impossible faults.
    ``signed`` adds faults more likely than not, and to ``fixed`` a certain one."""
    probabilities = np.minimum(first * np.random.default_rng(7).uniform(0.3, 3, first.size), 0.4)
    probabilities[::9] = 0.004
    if signed:
        probabilities[5::60] = 0.9
    if name == "fixed":
        probabilities[[4, 40]], probabilities[90] = 0, 1 if signed else 0
    return probabilities


@pytest.mark.parametrize("build,signed", [
    (lambda model, _: ldpc.Vibe(model, precision="f32", prior_policy="feedback"), True),
    (lambda model, _: ldpc.Vibe(model, precision="i8", prior_policy="feedback", proof="syndrome", repair="osd"), True),
    (lambda model, _: ldpc.Vibe(model, precision="i16"), False),
    (lambda model, _: ldpc.BpLsdDecoder(model, method="sector_passing"), False),
    (lambda model, rounds: ldpc.Vibe(model, window=2, detector_rounds=rounds), False),
], ids=["f32", "i8", "i16", "one path", "window"])
def test_other_probabilities_give_the_model_and_the_decoder_of_a_new_construction(build, signed):
    """Every property of the compiled model, and every row, flag and counter, there and back."""
    circuit, model = _model(3)
    rounds = ldpc.window.detector_rounds_from_coordinates(circuit, time_coordinate=2)
    shots = np.asarray(circuit.compile_detector_sampler(seed=1).sample(200), np.uint8)
    first = model._probabilities()
    decoder, updated = build(model, rounds), model
    for name, copies in (("likely", True), ("fixed", False), ("fixed", True), ("first", False)):
        probabilities = first if name == "first" else _priors(name, first, signed)
        # A parent that comes to probability 0 or 1, or leaves it, takes the whole construction.
        assert (updated.native._with_probabilities(probabilities) is not None) == copies
        updated = updated._with_probabilities(probabilities)
        fresh = model._without_native()._with_probabilities(probabilities)
        properties = [name for name in dir(fresh.native) if isinstance(getattr(type(fresh.native), name), property)]
        assert {"llr", "census", "parent_pcm"} <= set(properties)
        for name in properties:
            values = [getattr(one.native, name) for one in (updated, fresh)]
            np.testing.assert_equal(*(dense_pcm(value) if hasattr(value, "csr_ptr") else value for value in values),
                                    err_msg=name)
        assert updated.parents == fresh.parents
        decoder.update_channel_probs(probabilities)
        answers = []
        for one in (decoder, build(fresh, rounds)):
            rows, details = one.batch_decode(shots, details=True, num_threads=1)
            counters, single = one.counters, [one.decode(shot, num_threads=1) for shot in shots[:20]]
            answers.append((rows, details.converged, counters, single, one.counters))
        np.testing.assert_equal(*answers)
