"""The launch settings that a CUDA decoder chooses, and the named ones that replace them."""
import numpy as np
import pytest
import ldpc
from _helpers import builder_named, ensemble_native, EnsembleBpLsdDecoder

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"],
    reason="optional CUDA build is disabled",
)
H = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], np.uint8)
L = np.array([[1, 0, 1, 1, 0], [0, 1, 0, 1, 1]], np.uint8)
S = np.array([[int(c) for c in f"{i:03b}"] for i in range(8)], np.uint8)
NAMES = ("BpDecoder", "OsdDecoder", "LsdDecoder", "BpOsdDecoder", "BpLsdDecoder",
         "EnsembleBpDecoder", "EnsembleBpOsdDecoder", "EnsembleBpLsdDecoder")


def make(name, precision="f32", **overrides):
    options = dict(backend="cuda", precision=precision,
                   channel_probs=[.1, .2, .05, .3, .15], logical_observables=L)
    if name not in ("OsdDecoder", "LsdDecoder"):
        options.update(max_iterations=3)
        if not name.startswith("Ensemble"):
            options.update(schedule="SerialHorizontalCheckwise", layered=False)
    if name.startswith("Ensemble"):
        axis = ensemble_native.SerialEnsembleAxis.HorizontalChecks
        options.update(members=[ensemble_native.SerialEnsembleMember(axis, [0, 1, 2]),
                                ensemble_native.SerialEnsembleMember(axis, [2, 1, 0])],
                       correction_limit=2)
    if precision in ("i16", "i8"):
        options["fractional_bits"] = 6 if precision == "i16" else 1
    options.update(overrides)
    return builder_named(name)(H, **options)


@pytest.mark.parametrize("name", [name for name in NAMES if name not in ("OsdDecoder", "LsdDecoder")])
def test_the_launch_settings_and_their_named_values(name):
    # An omitted chunk reads back 0, the automatic chunk.
    chunk = 0
    graphs, width, streamed = True, 128, True
    default = make(name)
    assert default.cooperative_threads == width
    assert default.chunk_shots == chunk
    # A logical call without posteriors (the default) the device holds whole runs at the
    # owner's limit, above 2,048 here (an ensemble's: its largest whole-cohort launch); a
    # call publishing posteriors or physical rows, at 2,048.
    published = make(name, collect_posteriors=True)
    assert published.execution_record(4096, True)["fields"]["admitted_chunk_shots"] == "2048"
    assert default.execution_record(4096, False)["fields"]["admitted_chunk_shots"] == "2048"
    light = default
    light.batch_decode(S[np.arange(4096) % len(S)])
    fields = light.execution_record(4096, True)["fields"]
    assert int(fields["admitted_chunk_shots"]) == int(fields["chunk_shots"]) >= 4096
    if name == "EnsembleBpLsdDecoder":
        # Above 2,048 an ensemble's limit is a launch its whole cohort holds: here, and for
        # sixteen members on a 2,000 x 6,000 graph, whose cohort outgrows half the free
        # memory below its 16,384-shot ceiling.
        graph = (np.random.default_rng(3).random((2000, 6000)) < 3 / 2000).astype(np.uint8)
        heavy = EnsembleBpLsdDecoder(graph, backend="cuda", channel_probs=np.full(6000, .01),
                                     max_iterations=3, ensemble_size=16)
        for owner in (light, heavy):
            plan = owner.execution_record(16384, False)["fields"]
            assert plan["chunk_shots"] == "2048" or (
                int(plan["ensemble_plan.whole_shots"]) >= int(plan["chunk_shots"]))
    if name == "BpDecoder":
        # Calls stepping between the two chunks stream through two slots of the chunk's size.
        rows = S[np.arange(16384) % len(S)]
        light.batch_decode_correction(rows[:4096])  # physical: streamed chunks of 2,048
        light.batch_decode(rows[:8192])             # logical call at the automatic width
        np.testing.assert_array_equal(light.batch_decode(rows), default.batch_decode_correction(rows) @ L.T % 2)
    if name in ("BpDecoder", "BpLsdDecoder"):
        # A window over such decoders composes the same large chunk. The native allocation audit takes the memory away: its
        # card is simulated, so that no test fills a real one.
        from ldpc.window import SlidingWindowDecoder, _SlidingWindowPlan
        window = SlidingWindowDecoder(_SlidingWindowPlan(H, [0, 0, 0], window=1), lambda pcm, p: make(name),
                                      channel_probs=[.1, .2, .05, .3, .15], logical_observables=L)
        window.batch_decode(S[np.arange(4096) % len(S)])
        assert window.resolved_chunk_shots >= 4096
    if name == "BpDecoder":
        # The shots that a decoder names are those that a call launches, on a code whose memory limits them too.
        checks, bits = 3000, 9000
        graph = (np.random.default_rng(3).random((checks, bits)) < 3 / checks).astype(np.uint8)
        owner = ldpc.BpDecoder(graph, backend="cuda", channel_probs=[.01] * bits, max_iterations=3,
                               logical_observables=np.arange(bits)[None] % 7 == 0, collect_posteriors=False)
        limit = int(owner.execution_record(1, True)["fields"]["chunk_shots"])
        assert 8192 <= limit < 65535
        owner.batch_decode(np.tile(np.random.default_rng(1).random((64, checks)) < .02, (1024, 1))[:limit])
        fields = owner.execution_record(limit, True)["fields"]
        assert int(fields["admitted_chunk_shots"]) == int(fields["chunk_shots"]) == limit
    assert default.use_cuda_graph is graphs
    assert default.stream_chunks is streamed
    for override in (dict(cooperative_threads=32), dict(chunk_shots=7),
                     dict(use_cuda_graph=not graphs), dict(stream_chunks=not streamed)):
        decoder = make(name, **override)
        expected = dict(cooperative_threads=width, chunk_shots=chunk, use_cuda_graph=graphs,
                        stream_chunks=streamed)
        expected.update(override)
        for key, value in expected.items():
            assert getattr(decoder, key) == value


def test_fixed_width_cohorts_default_to_256_threads():
    # EveryLayer members keep the shape's width: 256 unless explicit.
    options = dict(convergence_check=ensemble_native.SerialEnsembleConvergenceCheck.EveryLayer, correction_limit=1)
    assert make("EnsembleBpLsdDecoder", **options).cooperative_threads == 256
    assert make("EnsembleBpLsdDecoder", cooperative_threads=128, **options).cooperative_threads == 128


def test_the_bare_binding_captures_a_graph():
    """A CUDA class built straight from the binding captures a one-shot call once and then replays it."""
    from ldpc._decoders.capabilities import available_decoder_capabilities
    row = next(r for r in available_decoder_capabilities(ldpc._core)
               if r.central_name == "EnsembleBpDecoder" and r.dtype == "f32"
               and r.cuda_bound_name)
    axis = ensemble_native.SerialEnsembleAxis.HorizontalChecks
    bound = getattr(ldpc._core, row.cuda_bound_name)
    decoder = bound(H, channel_probs=[.1, .2, .05, .3, .15], max_iterations=3,
                    members=[ensemble_native.SerialEnsembleMember(axis, [0, 1, 2]),
                             ensemble_native.SerialEnsembleMember(axis, [2, 1, 0])],
                    correction_limit=1)
    assert decoder.use_cuda_graph is True
    first = decoder.batch_decode(S[1:2])
    captures, launches = decoder.graph_captures, decoder.graph_launches
    assert captures > 0
    np.testing.assert_array_equal(decoder.batch_decode(S[1:2]), first)
    assert decoder.graph_captures == captures and decoder.graph_launches > launches


CASES = [(name, "f32") for name in NAMES] + [
    (name, precision) for name in NAMES if name not in ("OsdDecoder", "LsdDecoder")
    for precision in ("i16", "i8")
]


@pytest.mark.parametrize("name,precision", [case for case in CASES if case[0].startswith("Ensemble")])
def test_small_chunks_change_no_row(name, precision):
    decoder = make(name, precision, collect_posteriors=True)
    small = make(name, precision, collect_posteriors=True, chunk_shots=100)
    for count in (1, 257, 2051, 257, 1):
        rows = S[(np.arange(count) + count) % len(S)].copy()
        expected, expected_details = decoder.batch_decode_correction(rows, details=True)
        actual, actual_details = small.batch_decode_correction(rows, details=True)
        np.testing.assert_array_equal(actual, expected)
        if expected_details.iterations is not None:
            np.testing.assert_array_equal(actual_details.iterations, expected_details.iterations)
        for field in ("batch_posteriors", "batch_converged", "batch_satisfied",
                      "batch_selected_members"):
            np.testing.assert_array_equal(getattr(small, field), getattr(decoder, field))
        assert small.osd_invocations + small.lsd_invocations == decoder.osd_invocations + decoder.lsd_invocations
        expected_logical = expected @ L.T % 2
        np.testing.assert_array_equal(small.batch_decode(rows), expected_logical)
        np.testing.assert_array_equal(decoder.batch_decode(rows), expected_logical)


@pytest.mark.parametrize("shots", (1, 5, 20, 17))
def test_warm_captures_the_graphs_the_next_call_replays(shots):
    # 20 and 17 cross the chunk bound, 17 without dividing by it, so the warm
    # has to key the remainder chunk as well as the full one.
    rows = np.array([[int(c) for c in f"{i % 8:03b}"] for i in range(shots)], np.uint8)
    cold = make("EnsembleBpDecoder", use_cuda_graph=True, chunk_shots=8, collect_posteriors=True)
    warmed = make("EnsembleBpDecoder", use_cuda_graph=True, chunk_shots=8, collect_posteriors=True)
    assert warmed.graph_captures == 0 and warmed.cached_graph_count == 0
    warmed.warm(shots)
    # Only a one-shot chunk (a call of one shot, or 17's remainder) is captured.
    one_shot = shots % 8 == 1
    captured = warmed.graph_captures
    assert bool(captured) == one_shot and bool(warmed.cached_graph_count) == one_shot
    expected = cold.batch_decode(rows)
    actual = warmed.batch_decode(rows)
    assert warmed.graph_captures == captured
    assert bool(cold.graph_captures) == one_shot
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(warmed.batch_posteriors, cold.batch_posteriors)
