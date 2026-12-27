"""An all-zero host shot republishes the first one's answer and launches nothing."""
from __future__ import annotations

import numpy as np
import pytest

import ldpc
from ldpc.dem import compile_dem
from _helpers import builder_named, ExecutionProfile, owner_plan, RepairOptions, row_and_flag, WindowOptions
from ldpc.window import detector_rounds_from_coordinates

stim = pytest.importorskip("stim")
pytestmark = pytest.mark.skipif("cuda" not in ldpc._decoder_support_matrix()["BpLsdDecoder"],
                                reason="optional CUDA build is disabled")


@pytest.fixture(scope="module")
def surface():
    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=4,
                                     after_clifford_depolarization=0.02, before_measure_flip_probability=0.02)
    model = compile_dem(circuit.detector_error_model(decompose_errors=False))
    shots = circuit.compile_detector_sampler(seed=5).sample(64).astype(np.uint8)
    return circuit, model, shots[shots.any(axis=1)]


CELLS = [(name, precision) for name in ("BpDecoder", "BpOsdDecoder", "BpLsdDecoder", "EnsembleBpDecoder",
                                        "EnsembleBpOsdDecoder", "EnsembleBpLsdDecoder")
         for precision in ("f32", "i16", "i8")]


PUBLISHED = ("batch_posteriors", "batch_converged", "batch_satisfied", "batch_iterations", "batch_selected_members",
             "last_selected_member", "converged", "bp_converged", "iter", "lsd_invocations", "osd_invocations")


def _published(decoder, row):
    return dict(bits=np.array(row), **{name: np.array(getattr(decoder, name)) for name in PUBLISHED
                                       if hasattr(decoder, name)})


@pytest.mark.parametrize("name,precision", CELLS)
@pytest.mark.parametrize("logical", [False, True])
def test_a_zero_shot_republishes_the_graphs_answer(surface, name, precision, logical):
    _, model, shots = surface
    kwargs = dict(channel_probs=model.channel_probs, logical_observables=model.logical_observables, backend="cuda",
                  max_iterations=6, precision=precision, collect_posteriors=True, use_cuda_graph=True)
    if name.startswith("Ensemble"):
        kwargs.update(ensemble_size=2, seed=3, member_cutoff="complete_round")
    cls = builder_named(name)
    zero = np.zeros(shots.shape[1], np.uint8)
    decode = lambda d, row: d.decode(row) if logical else d.decode_correction(row)  # noqa: E731
    fresh = cls(model.check_matrix, **kwargs)
    expected = _published(fresh, decode(fresh, zero))  # the graph's answer
    assert expected["bits"].size == (model.logical_observables.check_count if logical else model.check_matrix.bit_count)
    assert fresh.graph_launches + fresh.graph_captures > 0
    replayed = cls(model.check_matrix, **kwargs)
    decode(replayed, zero)
    decode(replayed, shots[0])  # a real shot between them
    launches = replayed.graph_launches + replayed.graph_captures
    got = _published(replayed, decode(replayed, zero))
    assert replayed.graph_launches + replayed.graph_captures == launches
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        np.testing.assert_array_equal(got[key], value, err_msg=key)
    # A nonzero shot after a replay is the ordinary call.
    np.testing.assert_array_equal(decode(replayed, shots[0]), decode(fresh, shots[0]))


@pytest.mark.parametrize("stage", ["bp", "ensemble_bp"])
@pytest.mark.parametrize("precision", ["f32", "i8"])
def test_a_zero_shot_of_a_window_republishes_its_row(surface, stage, precision):
    circuit, model, shots = surface
    options = dict(max_iterations=6, layered=False)
    if stage == "ensemble_bp":
        options.update(ensemble_size=2, seed=3, member_cutoff="complete_round")
    rounds = detector_rounds_from_coordinates(circuit, time_coordinate=2)
    plan = owner_plan(stage, precision=precision, options=options, repair=RepairOptions("lsd"),
                        window=WindowOptions(window=3, commit=1, rounds=int(rounds.max()) + 1))
    compile_ = lambda: plan.compile(model.check_matrix, channel_probs=model.channel_probs,
                                    logical_observables=model.logical_observables,
                                    execution=ExecutionProfile(backend="cuda"), detector_rounds=rounds)
    zero = np.zeros(shots.shape[1], np.uint8)
    fresh, replayed = compile_(), compile_()
    expected = row_and_flag(fresh.batch_decode, zero)
    replayed.decode(zero)
    replayed.decode(shots[0])
    launches = replayed._decoder.counters["graph_launches"]
    got = row_and_flag(replayed.batch_decode, zero)
    assert replayed._decoder.counters["graph_launches"] == launches
    np.testing.assert_array_equal(got[0], expected[0])
    assert got[1] == expected[1]
    np.testing.assert_array_equal(replayed.decode(shots[0]), fresh.decode(shots[0]))


@pytest.mark.parametrize("family", ["BpDecoder", "BpLsdDecoder"])
@pytest.mark.parametrize("graph", [False, True])
def test_completed_work_is_opt_in_and_replay_fresh(family, graph):
    options = dict(backend="cuda", channel_llrs=[1., 2., 3.], max_iterations=3,
                   schedule="SerialHorizontalCheckwise", chunk_shots=3, stream_chunks=True,
                   use_cuda_graph=graph, collect_posteriors=False)
    ctor = builder_named(family)
    matrix = [[1, 1, 0], [0, 1, 1]]
    off, on = ctor(matrix, **options), ctor(matrix, collect_statistics=True, **options)
    assert off.counters == {} and not off.collect_statistics and on.collect_statistics
    assert off.inference_record == on.inference_record
    zero = np.zeros((5, 2), dtype=np.uint8)
    rows = np.array([[1, 0], [0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.uint8)
    for _ in range(3):
        (a, a_details), (b, b_details) = off.batch_decode(rows, details=True), on.batch_decode(rows, details=True)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a_details.iterations, b_details.iterations)
        c = on.counters
        assert c["executed_member_rounds"] >= c["published_member_rounds"] >= c["published_shot_rounds"]
        assert c["admitted_candidates"] >= 1
        on.batch_decode(zero)
        c = on.counters
        assert c["executed_member_rounds"] == c["published_member_rounds"] == c["published_shot_rounds"] == 0
        assert c["admitted_candidates"] == 5
