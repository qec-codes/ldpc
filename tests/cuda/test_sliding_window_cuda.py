"""Binding-level CUDA window parity, including outer-owned logical matrices."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

import ldpc
from _circuits import circuit as packaged_circuit
from _helpers import (
    builder_named, decoder_named, ensemble_native, ExecutionProfile, is_capability_refusal, owner_plan, row_and_flag,
    rows_and_flags, skip_without_cuda, WindowOptions)
from ldpc.window import _SlidingWindowPlan, SlidingWindowDecoder
from test_sliding_window import FAMILIES, chain, factory


@pytest.fixture(scope="module", autouse=True)
def require_cuda_device():
    skip_without_cuda()


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("precision", ("f32", "f64"))
@pytest.mark.parametrize("width", (3, 6))
@pytest.mark.parametrize("stream_chunks", (False, True))
def test_cuda_window_factory_and_outer_logical(name, precision, width, stream_chunks):
    h, s = chain()
    p = np.linspace(.03, .21, 7)
    obs = np.array([[1, 0, 1, 0, 1, 0, 1]], dtype=np.uint8)
    make = factory(name, precision, "cuda", chunk_shots=17, use_cuda_graph=True, stream_chunks=stream_chunks)
    d = SlidingWindowDecoder(_SlidingWindowPlan(h, range(6), window=width), make,
                            channel_probs=p, logical_observables=obs)
    assert d.backend == "cuda"
    physical, valid = d.batch_decode_correction(s, details=True)
    valid = valid.converged
    np.testing.assert_array_equal(valid, np.all(physical @ h.T % 2 == s, axis=1))
    if width == 6:
        expected = make(h, p).batch_decode(s)
        np.testing.assert_array_equal(physical, expected)
        # The window rejects a byte above 1 in its own words before it delegates to its inner,
        # which does not scan the validated rows again.
        with pytest.raises(ValueError, match="syndrome entries must be binary"):
            d.batch_decode_correction(np.full_like(s, 2))
        np.testing.assert_array_equal(d.batch_decode_correction(s), expected)
    for count in (1, 19, 64, 0, 9):
        logical, status = d.batch_decode(s[:count], details=True)
        status = status.converged
        np.testing.assert_array_equal(logical, physical[:count] @ obs.T % 2)
        np.testing.assert_array_equal(status, valid[:count])
    before = d.workspace_bytes
    d.batch_decode_correction(s[:1])
    assert d.workspace_bytes == before
    if width == 6:
        # A full window's physical call runs on its inner, which grows nothing
        # here: strictly alternating physical and logical calls replay.
        d.batch_decode(s[:1])
        captures = d.counters["graph_captures"]
        for _ in range(3):
            d.batch_decode_correction(s[:1])
            d.batch_decode(s[:1])
        assert d.counters["graph_captures"] == captures


@pytest.mark.parametrize("width", (1, 33, 4200))
def test_a_commit_takes_every_set_column_once(width):
    """A commit scans a shot's decisions eight at a time and flips the rows and observables of the set ones, 8,192 bits a
    pass. The rows of decisions start on every byte of a word, and at 4,200 checks a round a window's rows and observables
    take two passes. A row left out or flipped twice gives the next window another syndrome, so the corrections explain
    the shots only if every commit is right, and the observables of batches and streams are those of the corrections."""
    from scipy import sparse
    times = lambda rows, matrix: (sparse.csr_matrix(rows) @ matrix.T).toarray().astype(np.uint8) & 1  # noqa: E731
    checks, wide, rng = 7 * width, width > 1000, np.random.default_rng(width)
    at = np.arange(checks)
    pairs = [np.stack([at - 1, at], 1)[at % width > 0], np.stack([at[:-width], at[width:]], 1)]  # in a round, between two
    ends = np.concatenate([*pairs, np.stack([at, np.full(checks, -1)], 1)])                      # and alone
    ends = ends[np.argsort(ends.max(1), kind="stable")]
    column, side = np.nonzero(ends >= 0)
    pcm = sparse.csc_matrix((np.ones(len(column), np.uint8), (ends[column, side], column)), shape=(checks, len(ends)))
    some = sparse.random(300 if wide else 9, len(ends), density=min(.3, 40 / len(ends)), random_state=1, dtype=np.uint8, data_rvs=np.ones)
    logical = sparse.csr_matrix(sparse.vstack([some, np.ones((1, len(ends)), np.uint8)]), dtype=np.uint8)
    faults = rng.random((5 if wide else 70, len(ends))) < (.002 if wide else .08)
    faults[0] = False
    shots = times(faults, pcm)
    plan = _SlidingWindowPlan(pcm, at // width, window=3, commit=2)
    assert plan.window_count > 2 and (max(len(w["rows"]) for w in plan.windows) > 8192) == wide
    card = SlidingWindowDecoder(plan, factory("BpLsdDecoder", "f32", "cuda"), channel_probs=np.full(len(ends), .03),
                                logical_observables=logical)
    want, proved = rows_and_flags(card.batch_decode_correction(shots, details=True))
    np.testing.assert_array_equal(times(want, pcm), shots)
    observed = times(want, logical)
    assert proved.all() and observed.any() and not want[0].any()
    got, proved = rows_and_flags(card.batch_decode(shots, details=True))
    np.testing.assert_array_equal(got, observed)
    assert proved.all()
    for publish in (False, True):
        with card.start_stream(len(shots), publish_corrections=publish) as stream:
            while stream.next_round is not None:
                stream.push_round(stream.next_round, shots[:, stream.next_rows])
                while stream.decode_ready():
                    commit = stream.pop_committed()
                    if publish:
                        np.testing.assert_array_equal(commit["corrections"], want[:, commit["columns"]])
            got, proved = stream.finish()
        np.testing.assert_array_equal(got, observed)
        assert np.all(proved)


def test_cuda_window_chunk_readbacks_refuse_an_overlapping_call():
    # The chunk readbacks take the owner's busy guard, as its byte readbacks
    # do: read while another thread holds a call, they raise the established
    # busy error, and they answer again once that call returns.
    h, s = chain()
    d = SlidingWindowDecoder(_SlidingWindowPlan(h, range(6), window=3),
                             factory("BpDecoder", "f32", "cuda", chunk_shots=17),
                             channel_probs=np.linspace(.03, .21, 7))
    entered, release = Event(), Event()

    class PausedSyndromes:
        # The window imports its input inside the guarded call.
        def __array__(self, dtype=None, copy=None):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("test input conversion was not released")
            return s

    reads = (lambda: d.resolved_chunk_shots, lambda: d._native.composed_chunk_record)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(d.batch_decode, PausedSyndromes())
        try:
            assert entered.wait(10), "input conversion did not enter the guarded call"
            for read in reads:
                with pytest.raises(RuntimeError, match="CUDA decoder is already in use"):
                    read()
        finally:
            release.set()
        physical = pending.result(timeout=10)
    np.testing.assert_array_equal(physical, d.batch_decode(s))
    assert d.resolved_chunk_shots > 0 and isinstance(reads[1](), dict)


def test_mixed_device_owners_reject():
    h, _ = chain()
    plan = _SlidingWindowPlan(h, range(6), window=3)
    count = 0
    def build(pcm, p):
        nonlocal count
        count += 1
        return factory("BpDecoder", backend="cuda" if count == 1 else "scalar")(pcm, p)
    with pytest.raises(ValueError, match="share"):
        SlidingWindowDecoder(plan, build, channel_probs=[.1] * 7)


@pytest.mark.parametrize("family", ("ensemble_bp_lsd", "ensemble_bp_osd"))
def test_layered_ensemble_window_matches_cpu(family):
    """The CUDA default's cohort family, named on both backends at the deterministic cutoff."""
    h, rows = chain()
    plan = owner_plan(family, precision="f32", window=WindowOptions(4, chunk_shots=7), options={
        "max_iterations": 2, "ensemble_size": 2, "correction_limit": 1, "seed": 69,
        "schedule": "SerialHorizontalCheckwise", "layered": True, "member_cutoff": "complete_round"})

    def compile_with(profile):
        return plan.compile(h, channel_probs=np.linspace(.03, .21, h.shape[1]),
                            detector_rounds=range(len(h)), execution=profile)

    try:
        cpu = compile_with(ExecutionProfile("auto", 1, options={
            "_execution_policy": ensemble_native.SerialEnsembleExecutionPolicy.ShotParallel}))
    except (RuntimeError, ValueError) as error:
        if is_capability_refusal(error):
            pytest.skip(str(error))
        raise
    cuda = compile_with(ExecutionProfile("cuda", options={"chunk_shots": 7}))
    for count in (1, 7, 19):
        expected, satisfied = cpu.batch_decode_correction(rows[:count], details=True)
        satisfied = satisfied.converged
        actual, valid = cuda.batch_decode_correction(rows[:count], details=True)
        valid = valid.converged
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(valid, satisfied)


@pytest.mark.parametrize("family", ("ensemble_bp_lsd", "ensemble_bp_osd"))
@pytest.mark.parametrize("precision,fraction", (("i8", 1), ("i8", 2), ("i16", 6)))
@pytest.mark.parametrize("schedule", ("SerialHorizontalCheckwise", "SerialVerticalBitwise"))
@pytest.mark.parametrize("width", (4, 7))
@pytest.mark.parametrize("stream_chunks", (False, True))
def test_integer_repair_plan_windows_match_cpu_and_replay(family, precision, fraction, schedule, width, stream_chunks):
    h, rows = chain()
    # An impossible final check forces repairs and best-effort output alongside
    # feasible shots; the outer owner must prove the original matrix each time.
    h = np.pad(h, ((0, 1), (0, 1)))
    h[-2, -1] = 1  # Four columns remain in the last window: at least 16 bit orders.
    rows = np.column_stack((rows, (np.arange(len(rows)) % 3 == 1).astype(np.uint8)))
    logical = np.array([[1, 0, 1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0, 1]], np.uint8)
    # A commit region of one round keeps four columns in the last window, which sixteen members need; at width 4 the default commit region,
    # width // 2, leaves the last window three rows and three columns, six orders.
    plan = owner_plan(family, precision=precision, window=WindowOptions(width, 1, chunk_shots=7), options={
        "max_iterations": 1, "ensemble_size": 16, "correction_limit": 1, "seed": 69,
        # Local chains have only two layer orders; random permutations keep
        # M16 valid on CPU and exercise CUDA's member-block route in each window.
        "schedule": schedule, "layered": False, "fractional_bits": fraction,
        # CUDA is held to the CPU windows: the deterministic cutoff, named.
        "member_cutoff": "complete_round"})

    def compile_with(profile):
        return plan.compile(h, channel_probs=np.linspace(.03, .21, h.shape[1]),
                            detector_rounds=range(len(h)), logical_observables=logical,
                            execution=profile)

    try:
        cpu = compile_with(ExecutionProfile("auto", 1, options={
            "_execution_policy": ensemble_native.SerialEnsembleExecutionPolicy.ShotParallel}))
    except (RuntimeError, ValueError) as error:
        if is_capability_refusal(error):
            pytest.skip(str(error))
        raise
    eager, graph = [compile_with(ExecutionProfile("cuda", options={
        "chunk_shots": 7, "use_cuda_graph": enabled, "collect_posteriors": False,
        "stream_chunks": stream_chunks})) for enabled in (False, True)]
    for count in (1, 7, 8, 19, 19, 0, 1):
        target = rows[:count]
        expected, satisfied = cpu.batch_decode_correction(target, details=True)
        satisfied = satisfied.converged
        for owner in (eager, graph):
            actual, valid = owner.batch_decode_correction(target, details=True)
            valid = valid.converged
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(valid, satisfied)
            np.testing.assert_array_equal(valid, np.all(actual @ h.T % 2 == target, axis=1))
            projected, logical_valid = owner.batch_decode(target, details=True)
            logical_valid = logical_valid.converged
            np.testing.assert_array_equal(projected, actual @ logical.T % 2)
            np.testing.assert_array_equal(logical_valid, valid)
    # Host physical delegation can invalidate a borrowed full-window graph.
    # Observe replay in consecutive logical calls without that transition.
    graph.batch_decode(rows[:19])
    graph.batch_decode(rows[:19])
    assert graph.diagnostics["native"]["counters"]["graph_launches"] > 0
    assert eager.diagnostics["native"]["counters"]["graph_launches"] == 0
    assert all(inner.precision == precision for inner in graph._decoder._inners)
    for logical_output in (False, True):
        method = graph.batch_decode if logical_output else graph.batch_decode_correction
        method(rows[:19])
        before = graph.diagnostics
        method(rows[:19])
        after = graph.diagnostics
        assert after["native"]["workspace_bytes"] == before["native"]["workspace_bytes"]
        assert after["native"]["counters"]["graph_captures"] == before["native"]["counters"]["graph_captures"]
        assert [inner["device_workspace_bytes"] for inner in after["inners"]] == [inner["device_workspace_bytes"] for inner in before["inners"]]


@pytest.mark.parametrize("name", ("BpDecoder", "LsdDecoder", "OsdDecoder"))
def test_window_leases_reject_mutation_and_release_after_destruction(name):
    import gc
    from test_batch_dlpack_boundary import Producer

    h = np.eye(2, dtype=np.uint8)
    options = {} if name != "BpDecoder" else dict(max_iterations=2)
    inner = builder_named(name)(h, channel_llrs=[1., 2.], backend="cuda",
                                use_cuda_graph=True, **options)
    plan = _SlidingWindowPlan(h, [0, 1], window=2)

    def window():
        return SlidingWindowDecoder(plan, lambda *_: inner, channel_probs=[.1, .1])

    first, second = window(), window()
    for setter in (inner.update_llrs, inner.update_channel_probs):
        with pytest.raises(RuntimeError, match="borrowed by a window"):
            setter([.1, .2])
    if name != "BpDecoder":
        for method in (inner.decode, inner.decode_correction):
            with pytest.raises(RuntimeError, match="borrowed by a window"):
                method([1, 0], llrs=[1., 2.])

    class Reentrant(Producer):
        def __dlpack__(self, **kwargs):
            for action in (lambda: inner.decode([0, 0]),
                           lambda: rows_and_flags(second.batch_decode_correction([[0, 0]], details=True)),
                           lambda: first.counters,
                           lambda: inner.batch_satisfied):
                with pytest.raises(RuntimeError, match="already in use"):
                    action()
            return super().__dlpack__(**kwargs)

    target = np.array([[1, 0]], np.uint8)
    for owner in (first, second, first):
        np.testing.assert_array_equal(owner.batch_decode_correction(target), target)
        np.testing.assert_array_equal(inner.decode(target[0]), target[0])
    np.testing.assert_array_equal(first.batch_decode_correction(Reentrant(target, poison=0)), target)
    del owner
    first = None
    gc.collect()
    with pytest.raises(RuntimeError, match="borrowed by a window"):
        inner.update_llrs([2., 3.])
    second = None
    gc.collect()
    inner.update_llrs([2., 3.])
    np.testing.assert_array_equal(inner.decode([1, 0]), [1, 0])


def test_failed_window_attachment_rolls_back_leases_and_solver_override():
    h = np.eye(2, dtype=np.uint8)
    inner = ldpc.OsdDecoder(h, channel_llrs=[1., 2.], backend="cuda")
    plan = _SlidingWindowPlan(h, [0, 1], window=1)
    calls = 0

    def mixed(pcm, probabilities):
        nonlocal calls
        calls += 1
        return inner if calls == 1 else ldpc.OsdDecoder(pcm, channel_probs=probabilities)

    with pytest.raises(ValueError, match="share"):
        SlidingWindowDecoder(plan, mixed, channel_probs=[.1, .1])
    inner.update_llrs([2., 3.])  # failed construction owns no lease
    plan = _SlidingWindowPlan(h, [0, 1], window=2)
    inner.decode([1, 0], llrs=[3., 2.])
    with pytest.raises(ValueError, match="configured channel"):
        SlidingWindowDecoder(plan, lambda *_: inner, channel_probs=[.1, .1])
    inner.decode([1, 0])  # restore the configured channel before attachment
    owner = SlidingWindowDecoder(plan, lambda *_: inner, channel_probs=[.1, .1])
    np.testing.assert_array_equal(owner.batch_decode([[1, 0]]), [[1, 0]])


@pytest.mark.parametrize("name", ("LsdDecoder", "OsdDecoder"))
def test_window_refuses_a_standalone_inner_without_a_channel(name):
    # A window decodes with its inner's own channel: a standalone inner built without one is refused at attachment,
    # as its own decode without llrs= is, and holds no lease after the refusal.
    h = np.eye(2, dtype=np.uint8)
    inner = decoder_named(name)(h, backend="cuda")
    plan = _SlidingWindowPlan(h, [0, 1], window=2)
    with pytest.raises(ValueError, match="set channel_probs or channel_llrs before decode"):
        inner.decode([1, 0])
    with pytest.raises(ValueError, match="set channel_probs or channel_llrs before decode"):
        SlidingWindowDecoder(plan, lambda *_: inner, channel_probs=[.1, .1])
    inner.update_llrs([1., 2.])
    owner = SlidingWindowDecoder(plan, lambda *_: inner, channel_probs=[.1, .1])
    np.testing.assert_array_equal(owner.batch_decode_correction([[1, 0]]), [[1, 0]])


def test_window_deduplicates_repeated_inner_leases():
    inner = ldpc.BpDecoder(np.eye(1, dtype=np.uint8), channel_probs=[.1],
                            backend="cuda", max_iterations=2, _use_cuda_graph=True)
    plan = _SlidingWindowPlan(np.eye(2, dtype=np.uint8), [0, 1], window=1)
    owner = SlidingWindowDecoder(plan, lambda *_: inner, channel_probs=[.1, .1])
    assert len(owner._inners) == 2 and owner._inners[0] is owner._inners[1]
    for rows in ([[1, 0], [0, 1]], [[0, 0]], [[1, 1]]):
        physical, valid = owner.batch_decode(rows, details=True)
        valid = valid.converged
        np.testing.assert_array_equal(physical, rows)
        assert valid.all()


@pytest.mark.parametrize("family,name", [("bp", "BpDecoder"),
    ("bp_lsd", "BpLsdDecoder"), ("bp_osd", "BpOsdDecoder")])
@pytest.mark.parametrize("precision,fraction", [("i8", f) for f in range(7)] +
    [("i16", f) for f in range(5, 9)])
@pytest.mark.parametrize("axis", ["HorizontalCheckwise", "VerticalBitwise"])
def test_integer_cuda_plan_and_sinter_keep_physical_output(family, name, precision, fraction, axis):
    import pickle
    stim = pytest.importorskip("stim")
    pytest.importorskip("sinter")
    from ldpc.dem import compile_dem
    from ldpc.sinter_decoder import SinterDecoder

    # Nontrivial affine offsets and different physical/logical widths
    # distinguish physical corrections from an accidental logical-only owner.
    dem = stim.DetectorErrorModel("error(0.8) D0 L0\nerror(0.13) D0 D1 L1\nerror(0.19) D1 L0")
    problem = compile_dem(dem)
    matrix = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    targets = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0, 1]], dtype=np.uint8)
    options = dict(max_iterations=3, layered=True, schedule="Serial" + axis, fractional_bits=fraction)
    plan = owner_plan(family, precision=precision, options=options)
    execution = ExecutionProfile("cuda", 1, options={"chunk_shots": 3})
    native = decoder_named(name)(problem.check_matrix, channel_probs=problem.channel_probs,
        logical_observables=problem.logical_observables,
        backend="cuda", precision=precision, chunk_shots=3, **options)
    compiled = plan.compile(problem.check_matrix, channel_probs=problem.channel_probs,
        logical_observables=problem.logical_observables, execution=execution)
    assert compiled.explain(3, correction=True)["logical"] is False and compiled.explain(3)["logical"] is True
    adapter = SinterDecoder(getattr(ldpc, name), backend="cuda", precision=precision,
                            chunk_shots=3, _max_batch_shots=3, **options)
    restored = pickle.loads(pickle.dumps(adapter))
    assert restored.configuration() == adapter.configuration()
    worker = restored.compile_decoder_for_dem(dem=dem)
    for batch in (targets, targets[1:2], targets[:0]):
        shifted = batch ^ problem.detector_offset
        given = shifted.copy()
        expected = native.batch_decode_correction(shifted)
        actual, proof = compiled.batch_decode_correction(shifted, details=True)
        proof = proof.converged
        assert actual.shape == (len(batch), 3) and actual.dtype == np.uint8
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(proof, np.all(actual @ matrix.T % 2 == shifted, axis=1))
        assert proof.dtype == np.bool_
        if family != "bp":
            assert proof.all()
        expected_logical = native.batch_decode(shifted)
        logical, logical_proof = compiled.batch_decode(shifted, details=True)
        logical_proof = logical_proof.converged
        assert logical.shape == (len(batch), 2) and logical.dtype == np.uint8
        np.testing.assert_array_equal(logical, expected_logical)
        np.testing.assert_array_equal(logical_proof, proof)
        np.testing.assert_array_equal(shifted, given)
        packed = np.packbits(batch, axis=1, bitorder="little")
        packed.flags.writeable = False
        observed = worker.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
        np.testing.assert_array_equal(observed, np.packbits(expected_logical ^ problem.logical_offset,
            axis=1, bitorder="little"))
    shifted = targets[1] ^ problem.detector_offset
    actual, satisfied = row_and_flag(compiled.batch_decode_correction, shifted)
    np.testing.assert_array_equal(actual, native.decode_correction(shifted))
    assert satisfied == bool(np.all(matrix @ actual % 2 == shifted))


def test_cuda_window_publishes_inner_repair_counts_per_call():
    """An inner with priors at the float ceiling (its posterior is bounded)
    decodes; its repair count is published per call."""
    h, s = chain()

    def make(pcm, p):
        llrs = np.full(pcm.bit_count, 3.0e38, np.float32)
        llrs[::2] *= -1
        return ldpc.BpLsdDecoder(pcm, channel_llrs=llrs, backend="cuda", max_iterations=3,
                                  schedule="SerialHorizontalCheckwise", chunk_shots=17)

    d = SlidingWindowDecoder(_SlidingWindowPlan(h, range(6), window=3, commit=1), make,
                             channel_probs=np.linspace(.03, .21, 7))
    batch = np.ascontiguousarray(np.tile(s, (3, 1)))
    counts = []
    for _ in range(2):
        d.batch_decode(batch)
        counts.append([inner.lsd_invocations for inner in d._inners])
    assert counts[0] == counts[1] and sum(counts[0]) > 0


def test_cuda_window_repair_counts_survive_the_downloaded_result_packet():
    """A result packet over the 4096-byte mapped staging is downloaded; its counter tail must come with it."""
    h, s = chain()
    make = factory("BpLsdDecoder", "f32", "cuda", max_iterations=1, chunk_shots=1024)
    d = SlidingWindowDecoder(_SlidingWindowPlan(h, range(6), window=3, commit=1), make,
                             channel_probs=np.linspace(.03, .21, 7))
    d.batch_decode(s)  # 64 shots: a mapped packet of 64 * 8 + 1 bytes and its tail
    small = [inner.lsd_invocations for inner in d._inners]
    d.batch_decode(np.ascontiguousarray(np.tile(s, (12, 1))))  # 768 shots in one chunk: 6,145 bytes, downloaded
    assert [inner.lsd_invocations for inner in d._inners] == [12 * count for count in small]
    assert sum(small) > 0


def test_a_named_memory_budget_bounds_a_cuda_sector_window(require_cuda_device):
    # A named budget includes the outer device buffers and the inners' repair scratch.
    from ldpc.window import detector_rounds_from_coordinates

    circuit = packaged_circuit("superdense_uniform_d5_p1e-3")
    budget, repair = 768 << 20, 256 << 20
    decoder = ldpc.Vibe(circuit, backend="cuda", window=3, commit=1, memory_budget=budget,
                         repair_memory=repair,
                         detector_rounds=detector_rounds_from_coordinates(circuit, time_coordinate=2))
    inners = {id(inner): inner for inner in decoder._runner._inners}.values()
    assert len(inners) > 1
    assert sum(inner.memory_budget for inner in inners) <= budget
    decoder.batch_decode(circuit.compile_detector_sampler(seed=3).sample(4096).astype(np.uint8))
    assert 0 < decoder.diagnostics["native"]["device_bytes_held"] <= budget
