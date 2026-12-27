"""An ensemble of one member is the decoder of one path in that member's order, with every option.

The oracle is ``BpDecoder``, ``BpLsdDecoder`` or ``BpOsdDecoder``. It takes a member's order as ``layers`` on a float store,
and as the order of the rows on an integer store.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _circuits import sample, sampled_problem
from _helpers import (
    builder_named, ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder,
    pack_rows, packed_logical, random_bit_rows, random_case, rows_and_flags, sampled_syndromes, skip_without_int16_object,
    unpack_rows)

H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
SCHEDULE = {H: ldpc.BpSchedule.SerialHorizontalCheckwise, V: ldpc.BpSchedule.SerialVerticalBitwise}
EVERY_LAYER = native.SerialEnsembleConvergenceCheck.EveryLayer
CLASSES = {"bare": (EnsembleBpDecoder, "BpDecoder"), "lsd": (EnsembleBpLsdDecoder, "BpLsdDecoder"),
           "osd": (EnsembleBpOsdDecoder, "BpOsdDecoder")}
kinds = pytest.mark.parametrize("kind", CLASSES)
integers = pytest.mark.parametrize("precision", ("i16", "i8"))
pytestmark = pytest.mark.filterwarnings("ignore::ldpc.QuantizationWarning")

#: Ten rows on which most shots need the repair.
DENSE = random_case(20260816, 10, 24, 0.34)[0]
SYNDROMES = np.vstack([np.zeros((1, 10), dtype=np.uint8), sampled_syndromes(DENSE, 48, rate=0.25, seed=7)])
OBSERVABLES = random_bit_rows(DENSE, seed=11)


def _state(decoder, row):
    """What a single shot leaves, with the posteriors of a decoder without a repair."""
    state = [np.asarray(entry(row)).tobytes() for entry in (decoder.decode, decoder.decode_correction)]
    if hasattr(decoder, "bp_converged"):
        return *state, decoder.iter, decoder.converged, decoder.bp_converged
    soft = decoder.last_posterior_llrs if hasattr(decoder, "last_posterior_llrs") else decoder.log_prob_ratios
    return *state, decoder.iter, decoder.converged, np.asarray(soft).tobytes()


@kinds
@pytest.mark.parametrize("axis", (H, V), ids=("horizontal", "vertical"))
@pytest.mark.parametrize("precision", ("f32", "f64"))
@pytest.mark.parametrize("transform", (
    {}, dict(min_sum_offset=0.35), dict(min_sum_normalization=0.75),
    dict(min_sum_offset=0.2, min_sum_normalization=0.9, min_sum_clamp=6.0)), ids=("plain", "offset", "factor", "all three"))
def test_a_member_of_a_float_store_is_the_decoder_of_its_order(kind, axis, precision, transform):
    """The rows, the posteriors, the rounds, the flags and the count of repairs, shot by shot, in a batch and bit-packed."""
    ensemble_cls, name = CLASSES[kind]
    order = np.random.default_rng(4).permutation(DENSE.shape[0 if axis is H else 1]).tolist()
    shared = dict(channel_probs=np.full(24, 0.12), max_iterations=4, precision=precision, logical_observables=OBSERVABLES,
                  **transform)
    ensemble = ensemble_cls(DENSE, members=[native.SerialEnsembleMember(axis, order)], **shared)
    single = builder_named(name)(DENSE, schedule=SCHEDULE[axis], layers=[[unit] for unit in order], **shared)
    failed = 0
    for row in SYNDROMES:
        assert _state(ensemble, row) == _state(single, row)
        unproved = not getattr(single, "bp_converged", single.converged)
        failed += unproved
        if kind != "bare":
            assert getattr(ensemble, f"last_used_{kind}") == unproved == getattr(ensemble, f"{kind}_invocations")
    assert 0 < failed < len(SYNDROMES)
    for threads in (1, 3):
        for correction in (False, True):
            entries = [decoder.batch_decode_correction if correction else decoder.batch_decode for decoder in (ensemble, single)]
            (rows, details), (expected, expected_details) = (
                entry(SYNDROMES, num_threads=threads, details=True) for entry in entries)
            np.testing.assert_array_equal(rows, expected)
            np.testing.assert_array_equal(details.converged, expected_details.converged)
            np.testing.assert_array_equal(details.iterations, abs(expected_details.iterations))
            assert np.count_nonzero(details.selected_member == -1) == failed
        packed = packed_logical(ensemble, pack_rows(SYNDROMES), threads)
        np.testing.assert_array_equal(unpack_rows(packed, 3), single.batch_decode(SYNDROMES, num_threads=1))
        if kind != "bare":
            assert getattr(ensemble, f"{kind}_invocations") == failed


@pytest.mark.parametrize("kind", ("lsd", "osd"))
def test_a_check_at_every_layer_reaches_the_member_before_a_repair(kind):
    """It ends some shot in an earlier round and none in a later one, as without the repair."""
    options = dict(channel_probs=np.full(24, 0.12), ensemble_size=1, max_iterations=6, precision="f64")
    bare, decoder, whole_rounds = (cls(DENSE, **options, **check) for cls, check in (
        (EnsembleBpDecoder, dict(convergence_check=EVERY_LAYER)), (CLASSES[kind][0], dict(convergence_check=EVERY_LAYER)),
        (CLASSES[kind][0], {})))
    rounds = []
    for row in SYNDROMES:
        for each in (bare, decoder, whole_rounds):
            each.decode(row)
        assert (decoder.iter, decoder.bp_converged) == (bare.iter, bare.converged)
        rounds.append((decoder.iter, whole_rounds.iter))
    assert all(layer <= whole for layer, whole in rounds) and any(layer < whole for layer, whole in rounds)


def _integer_problem():
    """A surface code with shots at fourteen times its rate, and the prior that an ensemble gives its store: float32 LLRs."""
    data = sample("surface_uniform_d3_x_p1e-3")
    pcm, probs = np.asarray(data.pcm, dtype=np.uint8), np.asarray(data.channel_probs, dtype=np.float32).astype(np.float64)
    errors = (np.random.default_rng(20261001).random((48, pcm.shape[1])) < probs * 14).astype(np.uint8)
    syndromes = np.vstack([data.syndromes[:47], np.zeros((1, len(pcm))), errors @ pcm.T % 2]).astype(np.uint8)
    prior = ldpc.BpDecoder(pcm, channel_probs=probs, precision="f32")
    observables = np.asarray(data.logical_observables, dtype=np.uint8)
    return pcm, probs, np.asarray(prior.channel_llrs, dtype=np.float64), syndromes, observables


@kinds
@integers
@pytest.mark.parametrize("shuffled", (False, True))
def test_a_horizontal_member_of_an_integer_store_is_the_integer_decoder(kind, precision, shuffled):
    """A shot that BP proves has the rows and the rounds of that decoder. Another is one repair of the least posteriors of
    the member over its rounds, which decoders of fewer rounds give."""
    skip_without_int16_object(precision, "horizontal")
    pcm, probs, llrs, syndromes, observables = _integer_problem()
    order = np.random.default_rng(3).permutation(len(pcm)) if shuffled else np.arange(len(pcm))
    member = native.SerialEnsembleMember(H, order.tolist())
    ensemble = CLASSES[kind][0](pcm, channel_probs=probs, members=[member], max_iterations=6, precision=precision,
                                logical_observables=observables)
    lanes = [ldpc.BpDecoder(pcm[order], channel_llrs=llrs, max_iterations=rounds, precision=precision)
             for rounds in range(1, 7)]
    expected, converged = [], []
    for row in syndromes:
        least = np.full(pcm.shape[1], np.inf)
        for lane in lanes:
            correction = np.array(lane.decode(row[order]))
            least = np.minimum(least, lane.log_prob_ratios)
        converged.append(lane.converged)
        if kind != "bare" and not lane.converged:
            solver = getattr(ldpc, CLASSES[kind][1].removeprefix("Bp"))(pcm, channel_probs=probs, precision="f32")
            correction = np.array(solver.decode(row, llrs=least.tolist()))
            np.testing.assert_array_equal(pcm @ correction % 2, row)
        expected.append(correction)
        np.testing.assert_array_equal(ensemble.decode_correction(row), correction)
        np.testing.assert_array_equal(ensemble.decode(row), observables @ correction % 2)
        assert ensemble.iter == lane.iter
        if kind == "bare":
            assert (ensemble.converged, ensemble.last_selected_member) == (lane.converged, 0 if lane.converged else -1)
            np.testing.assert_array_equal(ensemble.last_posterior_llrs, lane.log_prob_ratios)
    assert 0 < sum(converged) < len(syndromes)
    for threads in (1, 3):
        rows, details = ensemble.batch_decode_correction(syndromes, num_threads=threads, details=True)
        np.testing.assert_array_equal(rows, expected)
        np.testing.assert_array_equal(details.selected_member, np.where(converged, 0, -1))
        _rows, lane_details = lane.batch_decode(syndromes[:, order], details=True)
        np.testing.assert_array_equal(details.iterations, abs(lane_details.iterations))
        np.testing.assert_array_equal(ensemble.batch_decode(syndromes, num_threads=threads),
                                      np.array(expected) @ observables.T % 2)


def test_what_runs_the_integer_decoder_itself():
    """One horizontal member of a bare ensemble. ``explain``, the counters and the quantisation are then the decoder's own. A
    vertical member, a clamp, a repair and a float store have the kernels of the ensemble."""
    pcm, probs, llrs, syndromes, _observables = _integer_problem()
    failing = syndromes[-1]
    for precision in ("i16", "i8"):
        skip_without_int16_object(precision, "horizontal")
        ensemble = EnsembleBpDecoder(pcm, channel_probs=probs, ensemble_size=1, max_iterations=6, precision=precision,
                                     collect_statistics=True)
        lane = ldpc.BpDecoder(pcm, channel_llrs=llrs, max_iterations=6, precision=precision)
        plan = ensemble.explain(1, entry_point="single")
        assert "-> direct_bp" in plan["configured_executor"]
        assert plan["routes"]["intra_frame"]["isa"] == lane._single_shot_backend
        assert not plan["routes"]["node_lane"]["consulted"] and not plan["routes"]["vertical_wave"]["consulted"]
        ensemble.decode(failing), lane.decode(failing)
        backend = getattr(native.SerialEnsembleBackend, lane._single_shot_backend.capitalize())
        assert ensemble.counters["selected_backend"] is backend
        assert ensemble.counters["selected_vector_width"] == (
            1 if backend is native.SerialEnsembleBackend.Scalar else lane._single_shot_width)
        assert ensemble.quantization == lane.quantization
    others = [(EnsembleBpDecoder, dict(precision="i16", axes=[V])), (EnsembleBpDecoder, dict(precision="i8", axes=[V])),
              (EnsembleBpDecoder, dict(precision="i16", min_sum_clamp=20.0)), (EnsembleBpLsdDecoder, dict(precision="i8")),
              (EnsembleBpOsdDecoder, dict(precision="i16")), (EnsembleBpDecoder, dict(precision="f32"))]
    for cls, options in others:
        decoder = cls(pcm, channel_probs=probs, ensemble_size=1, max_iterations=6, **options)
        assert "-> direct_bp" not in decoder.explain(1)["configured_executor"], options
    assert decoder.quantization is None


@integers
@pytest.mark.parametrize("repair", (None, "lsd", "osd"))
def test_a_plan_of_one_member_is_the_plan_of_one_path(precision, repair):
    """Also where the member is given. Before a repair each has its own count of fractional bits in int8, so it is named."""
    from _helpers import DecodingPlan, RepairOptions

    skip_without_int16_object(precision)
    pcm, probs, llrs, syndromes, _observables = _integer_problem()
    member = native.SerialEnsembleMember(H, list(range(len(pcm))))
    options = dict(precision=precision, repair=None if repair is None else RepairOptions(repair))
    decode = dict(max_iterations=6, **({"fractional_bits": 2} if precision == "i8" else {}))
    single = DecodingPlan("bp", options=decode, **options).compile(pcm, channel_llrs=llrs)
    expected = rows_and_flags(single.batch_decode(syndromes, num_threads=1, details=True))
    for spelling in (dict(ensemble_size=1), dict(members=[member])):
        plan = DecodingPlan("vibe", options=dict(decode, **spelling), **options).compile(pcm, channel_probs=probs)
        rows, flags = rows_and_flags(plan.batch_decode(syndromes, num_threads=3, details=True))
        np.testing.assert_array_equal(flags, expected[1])
        if repair is None:
            np.testing.assert_array_equal(rows, expected[0])
        else:
            np.testing.assert_array_equal(np.asarray(rows) @ pcm.T % 2, syndromes)


@pytest.mark.parametrize("precision", ("f32", "f64"))
@pytest.mark.parametrize("members", (1, 2))
@kinds
def test_every_property_answers(kind, members, precision):
    """One member owns no ensemble, and its properties answer from the decoder that it does own."""
    pcm, probs, _ = sampled_problem("surface_uniform_d3_x_p1e-3")
    decoder = CLASSES[kind][0](pcm, channel_probs=probs, ensemble_size=members, precision=precision)
    names = [name for name in dir(type(decoder)) if isinstance(getattr(type(decoder), name, None), property)]
    assert len(names) > 20
    for name in names:
        getattr(decoder, name)
    assert (decoder.counters["preparations_performed"] > 0) == (members == 2)


@pytest.mark.parametrize("lane", (dict(precision="f32"), dict(precision="f64"), pytest.param(
    dict(backend="cuda"), marks=pytest.mark.skipif("cuda" not in ldpc._decoder_support_matrix()["EnsembleBpDecoder"],
                                                   reason="CUDA was not compiled"))), ids=str)
def test_an_ensemble_without_a_repair_reads_back_the_final_history(lane):
    assert EnsembleBpDecoder(np.array([[1, 1], [0, 1]]), channel_probs=[0.1, 0.1], ensemble_size=2, max_iterations=1,
                             **lane).llr_history == "final"
