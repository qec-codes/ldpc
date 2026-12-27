"""Finite CUDA round ingestion against ordinary windows and original H/L proofs."""

import gc

import numpy as np
import pytest

from _helpers import DecodingPlan, ExecutionProfile, RepairOptions, WindowOptions, drain
from ldpc.window import SlidingWindowDecoder, _SlidingWindowPlan
from test_sliding_window import FAMILIES, chain, check_push, factory
from test_sliding_window_cuda import require_cuda_device  # noqa: F401  (the device fixture)


def _problem():
    h, syndromes = chain()
    h = np.pad(h, ((0, 1), (0, 2)))
    # A zero check retires first, so an unresolved prefix must stay unresolved.
    syndromes = np.column_stack((syndromes[[0, 1, 11, 37, 63]], [0, 1, 0, 1, 0])).astype(np.uint8)
    labels = np.array([0, 1, 2, 3, 4, 5, 0], dtype=np.int32)
    order = [3, 6, 1, 5, 0, 4, 2]
    h, syndromes, labels = h[order], syndromes[:, order], labels[order]
    logical = np.array([[1, 0, 1, 0, 1, 0, 1, 0, 1],
                        [0, 1, 0, 1, 0, 1, 0, 1, 0]], dtype=np.uint8)
    probabilities = np.linspace(.03, .23, h.shape[1])
    probabilities[-1] = .8  # A detectorless terminal column retains its prior.
    return h, syndromes, labels, logical, probabilities


def _consume(session, plan, labels, syndromes, h, logical):
    """Reassemble each published prefix and prove only rows already retired."""
    count, n = len(syndromes), h.shape[1]
    logical = np.zeros((0, n), dtype=np.uint8) if logical is None else logical
    physical = np.zeros((count, n), dtype=np.uint8)
    observed = np.zeros((count, len(logical)), dtype=np.uint8)
    seen = np.zeros(n, dtype=bool)
    retained = []
    used_rounds = []
    before = session.workspace_bytes
    assert session.shots == count
    assert session.row_capacity == max(len(w["rows"]) for w in plan.windows)
    for index, window in enumerate(plan.windows):
        while not session.decode_ready():
            round_id = session.next_round
            assert round_id is not None and round_id < window["end"]
            rows = session.next_rows
            assert rows.dtype == np.int32 and rows.ndim == 1
            np.testing.assert_array_equal(rows, np.flatnonzero(labels == round_id))
            if used_rounds:
                assert round_id > used_rounds[-1]
            used_rounds.append(round_id)
            values = syndromes[:, rows].copy()
            # Alternate borrowed uint8 and a strided boolean view.
            if len(used_rounds) % 2:
                backing = np.zeros((2 * count, 2 * len(rows)), dtype=bool)
                backing[::2, ::2] = values
                values = backing[::2, ::2]
            original = values.copy()
            session.push_round(round_id, values)
            np.testing.assert_array_equal(values, original)
            assert session.workspace_bytes == before
        block = session.pop_committed()
        assert set(block) == {"window", "columns", "corrections", "logical_delta", "satisfied", "final"}
        columns = np.asarray(window["columns"], dtype=np.int32)[window["commit_local_columns"]]
        assert block["window"] == index
        assert block["final"] == (index + 1 == plan.window_count)
        np.testing.assert_array_equal(block["columns"], columns)
        assert block["columns"].dtype == np.int32
        assert not np.any(seen[columns])
        seen[columns] = True
        correction, delta, satisfied = (block[k] for k in ("corrections", "logical_delta", "satisfied"))
        assert correction.shape == (count, len(columns)) and correction.dtype == np.uint8
        assert delta.shape == (count, len(logical)) and delta.dtype == np.uint8
        assert satisfied.shape == (count,) and satisfied.dtype == np.bool_
        assert np.all(correction <= 1) and np.all(delta <= 1)
        physical[:, columns] = correction
        np.testing.assert_array_equal(delta, correction @ logical[:, columns].T % 2)
        observed ^= delta
        residual = syndromes ^ (physical @ h.T % 2)
        retired = np.asarray(labels) < window["commit_end"]
        np.testing.assert_array_equal(satisfied, np.all(residual[:, retired] == 0, axis=1))
        retained.extend((array, array.copy()) for array in
                        (block["columns"], correction, delta, satisfied))
        assert session.workspace_bytes == before
    assert np.all(seen)
    assert session.next_round is None and session.next_rows.shape == (0,)
    assert session.decode_ready() is False
    result, status = session.finish()
    np.testing.assert_array_equal(result, observed)
    np.testing.assert_array_equal(result, physical @ logical.T % 2)
    np.testing.assert_array_equal(status, np.all(physical @ h.T % 2 == syndromes, axis=1))
    again, again_status = session.finish()
    np.testing.assert_array_equal(again, result)
    np.testing.assert_array_equal(again_status, status)
    assert not np.shares_memory(result, again)
    assert not np.shares_memory(status, again_status)
    retained.extend(((result, result.copy()), (status, status.copy())))
    return physical, result, status, retained


def _unchanged(retained):
    for actual, expected in retained:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("precision", ("f32", "f64", "i8", "i16"))
@pytest.mark.parametrize("schedule", ("SerialHorizontalCheckwise", "SerialVerticalBitwise"))
@pytest.mark.parametrize("graphs", (False, True))
def test_live_rounds_match_batch_with_shuffled_overlap_and_sticky_proof(precision, schedule, graphs):
    h, syndromes, labels, logical, probabilities = _problem()
    options = dict(chunk_shots=5, use_cuda_graph=graphs, collect_posteriors=False,
                   max_iterations=2, ensemble_size=2, correction_limit=1,
                   seed=69, layered=False, schedule=schedule)
    if precision in ("i8", "i16"):
        options["fractional_bits"] = 6 if precision == "i16" else 1
    make = factory("EnsembleBpLsdDecoder", precision, "cuda", **options)
    plan = _SlidingWindowPlan(h, labels, window=3)

    def owner():
        return SlidingWindowDecoder(plan, make, channel_probs=probabilities,
                                    logical_observables=logical, chunk_shots=5)

    control, live = owner(), owner()
    expected, expected_status = control.batch_decode_correction(syndromes, details=True)
    expected_status = expected_status.converged
    assert max(len(w["rows"]) for w in plan.windows) < h.shape[0]
    retained = []
    for count in (1, 5, 3, 5):
        with live.start_stream(count) as session:
            result, observed, status, arrays = _consume(session, plan, labels, syndromes[:count], h, logical)
            np.testing.assert_array_equal(result, expected[:count])
            np.testing.assert_array_equal(observed, expected[:count] @ logical.T % 2)
            np.testing.assert_array_equal(status, expected_status[:count])
            retained.extend(arrays)
        _unchanged(retained)
    # An ordinary call can grow the shared inners between retained live graphs.
    live.batch_decode_correction(syndromes)
    with live.start_stream(5) as session:
        actual, _, valid, _ = _consume(session, plan, labels, syndromes, h, logical)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(valid, expected_status)
    _unchanged(retained)


@pytest.mark.parametrize("name", FAMILIES)
def test_live_full_window_preserves_each_inner_family(name):
    h, syndromes = chain()
    syndromes = syndromes[:3]
    labels = np.arange(len(h), dtype=np.int32)
    plan = _SlidingWindowPlan(h, labels, window=6)
    make = factory(name, backend="cuda", chunk_shots=3, use_cuda_graph=True)
    probabilities = np.linspace(.03, .21, h.shape[1])
    decoder = SlidingWindowDecoder(plan, make, channel_probs=probabilities)
    expected, expected_status = decoder.batch_decode(syndromes, details=True)
    expected_status = expected_status.converged
    with decoder.start_stream(len(syndromes)) as session:
        actual, logical, status, retained = _consume(session, plan, labels, syndromes, h, None)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(status, expected_status)
        assert logical.shape == (len(syndromes), 0)
    _unchanged(retained)


def test_live_validation_backpressure_and_session_lifetime():
    h, syndromes, labels, logical, probabilities = _problem()
    plan = _SlidingWindowPlan(h, labels, window=3)
    make = factory("LsdDecoder", backend="cuda", chunk_shots=5, use_cuda_graph=True)
    decoder = SlidingWindowDecoder(plan, make, channel_probs=probabilities, logical_observables=logical)
    for bad in (0, -1, 6, True, 1.5):
        with pytest.raises((ValueError, RuntimeError)):
            decoder.start_stream(bad)
    session = decoder.start_stream(5)
    with pytest.raises((ValueError, RuntimeError), match="active"):
        decoder.start_stream(1)
    with pytest.raises((ValueError, RuntimeError), match="stream"):
        decoder.batch_decode_correction(syndromes)
    for operation in (session.pop_committed, session.finish):
        with pytest.raises((ValueError, RuntimeError)):
            operation()
    assert session.decode_ready() is False
    first = session.next_round
    rows = session.next_rows
    original_rows = rows.copy()
    rows[:] = -1
    np.testing.assert_array_equal(session.next_rows, original_rows)
    values = syndromes[:, original_rows]
    for round_id, bad in ((first + 1, values), (first, values[:-1]),
                          (first, np.zeros((5, len(original_rows) + 1), dtype=np.uint8)),
                          (first, np.full_like(values, 2)), (first, values.astype(float))):
        with pytest.raises((ValueError, RuntimeError)):
            session.push_round(round_id, bad)
        assert session.next_round == first
        np.testing.assert_array_equal(session.next_rows, original_rows)
    with pytest.raises(ValueError, match="syndrome entries must be binary"):
        session.push_round(first, np.full_like(values, 2))
    # Fill exactly the first window, leaving future detector rounds unread.
    while session.next_round < plan.windows[0]["end"]:
        session.push_round(session.next_round, syndromes[:, session.next_rows])
    assert session.next_round is not None
    with pytest.raises((ValueError, RuntimeError), match="ready|advancing"):
        session.push_round(session.next_round, syndromes[:, session.next_rows])
    assert session.decode_ready()
    for operation in (session.decode_ready, session.finish,
                      lambda: session.push_round(session.next_round, syndromes[:, session.next_rows])):
        with pytest.raises((ValueError, RuntimeError)):
            operation()
    first_commit = session.pop_committed()
    assert not first_commit["final"] and session.next_round is not None
    first_values = first_commit["corrections"].copy()
    session.close()
    session.close()
    for operation in (session.decode_ready, session.pop_committed, session.finish,
                      lambda: session.next_rows, lambda: session.push_round(0, values)):
        with pytest.raises(RuntimeError, match="closed"):
            operation()
    # Closing an old Python object must never close a later cohort on its owner.
    with decoder.start_stream(5) as replacement:
        session.close()
        _consume(replacement, plan, labels, syndromes, h, logical)
    np.testing.assert_array_equal(first_commit["corrections"], first_values)
    with pytest.raises(LookupError, match="caller cancellation"):
        with decoder.start_stream(1):
            raise LookupError("caller cancellation")
    retained_owner = decoder.start_stream(1)
    del decoder
    gc.collect()
    with retained_owner:
        _consume(retained_owner, plan, labels, syndromes[:1], h, logical)


@pytest.mark.parametrize("graphs", (False, True))
def test_a_start_refused_while_a_session_is_live_changes_nothing(graphs):
    # One inner per window, so the windows share the inners' scratch: a larger cohort's start would re-carve it under
    # the live session. The refusal comes first and holds nothing more, and the session commits the rows of an
    # undisturbed one.
    h, syndromes, labels, logical, probabilities = _problem()
    plan = _SlidingWindowPlan(h, labels, window=2)
    make = factory("BpLsdDecoder", backend="cuda", chunk_shots=5, use_cuda_graph=graphs)

    def owner():
        return SlidingWindowDecoder(plan, make, channel_probs=probabilities, logical_observables=logical)

    def walk(session, interrupt=lambda: None):
        physical = np.zeros((2, h.shape[1]), dtype=np.uint8)
        for index, window in enumerate(plan.windows):
            while not session.decode_ready():
                rows = session.next_rows
                session.push_round(session.next_round, syndromes[:2, rows].copy())
            columns = np.asarray(window["columns"], dtype=np.int32)[window["commit_local_columns"]]
            physical[:, columns] = session.pop_committed()["corrections"]
            if index == 0:
                interrupt()
        return (physical, *session.finish())

    with owner().start_stream(2) as session:
        expected = walk(session)
    live = owner()
    held = []

    def refused_start():
        held.append((live.device_bytes_held, live.workspace_bytes, live.counters))
        with pytest.raises(RuntimeError, match="^CUDA window stream is already active$"):
            live.start_stream(5)
        held.append((live.device_bytes_held, live.workspace_bytes, live.counters))

    with live.start_stream(2) as session:
        actual = walk(session, refused_start)
    assert held[1] == held[0]
    for got, want in zip(actual, expected):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("graphs", (False, True))
def test_live_sparse_round_gaps_skip_empty_time_and_commit_detectorless_tail(graphs):
    scipy_sparse = pytest.importorskip("scipy.sparse")
    limit = np.iinfo(np.int32).max
    # Sparse duplicates cancel before the immutable WindowPlan is constructed.
    h = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.uint8)
    sparse = scipy_sparse.coo_matrix((np.ones(5, dtype=np.uint8),
                                     ([0, 1, 2, 0, 0], [2, 0, 1, 1, 1])), shape=h.shape)
    labels = np.array([limit - 2, 0, 4], dtype=np.int32)
    logical = np.array([[1, 1, 1, 1]], dtype=np.uint8)
    syndromes = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 1]], dtype=np.uint8)
    plan = _SlidingWindowPlan(sparse, labels, window=3, rounds=int(limit))
    assert plan.window_count < 10
    decoder = SlidingWindowDecoder(plan, factory("LsdDecoder", backend="cuda", chunk_shots=3,
                                                 use_cuda_graph=graphs),
                                   channel_probs=[.1, .2, .3, .8], logical_observables=logical)
    expected, expected_status = decoder.batch_decode_correction(syndromes, details=True)
    expected_status = expected_status.converged
    with decoder.start_stream(3) as session:
        actual, _, status, _ = _consume(session, plan, labels, syndromes, h, logical)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(status, expected_status)


@pytest.mark.parametrize("shape", ((0, 0), (0, 3), (3, 0)))
@pytest.mark.parametrize("graphs", (False, True))
def test_live_empty_rows_columns_and_observables(shape, graphs):
    h = np.zeros(shape, dtype=np.uint8)
    labels = np.arange(shape[0], dtype=np.int32)
    syndromes = np.zeros((3, shape[0]), dtype=np.uint8)
    if shape[0]:
        syndromes[1, 0] = 1
    logical = np.ones((int(shape[1] != 0), shape[1]), dtype=np.uint8)
    plan = _SlidingWindowPlan(h, labels, window=2, rounds=3)
    decoder = SlidingWindowDecoder(plan, factory("BpDecoder", backend="cuda", chunk_shots=3,
                                                 use_cuda_graph=graphs),
                                   channel_probs=[.8] * shape[1], logical_observables=logical)
    expected, expected_status = decoder.batch_decode_correction(syndromes, details=True)
    expected_status = expected_status.converged
    with decoder.start_stream(3) as session:
        if not shape[0]:
            assert session.next_round is None
            assert session.row_capacity == 0
        actual, _, status, retained = _consume(session, plan, labels, syndromes, h, logical)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(status, expected_status)
    _unchanged(retained)


@pytest.mark.parametrize("graphs", (False, True))
@pytest.mark.parametrize("precision", ("f32", "i8", "i16"))
@pytest.mark.parametrize("history", ("final", "round_minimum"))
def test_live_sector_parent_corrections_and_original_logicals(graphs, precision, history):
    from _helpers import all_syndromes
    from test_sector_cuda import model

    sector = model()
    labels = np.array([0, 0, 1, 1], dtype=np.int32)
    h = np.zeros((sector.detector_count, sector.parent_count), dtype=np.uint8)
    logical = np.zeros((sector.observable_count, sector.parent_count), dtype=np.uint8)
    for col, parent in enumerate(sector.parents):
        h[list(parent.detectors), col] ^= 1
        logical[list(parent.observables), col] ^= 1
    decoder = SlidingWindowDecoder._from_sector(
        sector, labels, window=2, rounds=3, backend="cuda", chunk_shots=5,
        use_cuda_graph=graphs, ensemble_size=3, passes=5, iterations_per_pass=[3, 5, 3, 4, 3],
        interface_rule="minsum", precision=precision, llr_history=history)
    syndromes = all_syndromes()[[0, 1, 7, 12, 15]]
    expected, expected_status = decoder.batch_decode_correction(syndromes, details=True)
    expected_status = expected_status.converged
    with decoder.start_stream(5) as session:
        actual, observed, status, _ = _consume(session, decoder.plan, labels, syndromes, h, logical)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(observed, expected @ logical.T % 2)
        np.testing.assert_array_equal(status, expected_status)


def test_live_compiled_plan_entry():
    h, syndromes = chain()
    labels = np.arange(len(h), dtype=np.int32)
    plan = DecodingPlan("bp", window=WindowOptions(3, chunk_shots=3),
                        options={"max_iterations": 2}, repair=RepairOptions("lsd"))
    compiled = plan.compile(h, channel_probs=[.1] * 7, detector_rounds=labels,
                            execution=ExecutionProfile("cuda", options={"chunk_shots": 3}))
    with compiled.start_stream(3) as session:
        _consume(session, compiled._decoder.plan, labels, syndromes[:3], h, None)


# No test here poisons a live session with an inner's numerical error, after
# which the session requires close: no public input reaches that refusal.
# Priors and minima are bounded and alpha <= 1, so maximal priors leave every
# posterior finite, and a float64 ensemble whose L2 member norm leaves double
# aggregates finitely (tests/ensembles/test_serial_ensemble_norms.py).


def test_live_stream_replays_every_window_of_a_repeated_cohort():
    h, syndromes, labels, logical, probabilities = _problem()
    plan = _SlidingWindowPlan(h, labels, window=2)
    assert plan.window_count > 4
    make = factory("BpLsdDecoder", backend="cuda", chunk_shots=5, use_cuda_graph=True)

    def owner():
        return SlidingWindowDecoder(plan, make, channel_probs=probabilities, logical_observables=logical)

    expected, expected_status = owner().batch_decode_correction(syndromes, details=True)
    expected_status = expected_status.converged
    live = owner()
    captures, launches = [], []
    # Each pair reopens at one size; the second pair grows the workspace and changes the size.
    for count in (3, 3, 5, 5):
        before = live.counters["graph_captures"], live.counters["graph_launches"]
        with live.start_stream(count) as session:
            physical, observed, status, _ = _consume(session, plan, labels, syndromes[:count], h, logical)
        captures.append(live.counters["graph_captures"] - before[0])
        launches.append(live.counters["graph_launches"] - before[1])
        np.testing.assert_array_equal(physical, expected[:count])
        np.testing.assert_array_equal(observed, expected[:count] @ logical.T % 2)
        np.testing.assert_array_equal(status, expected_status[:count])
    # A cold commitment runs eagerly and is captured, a warm one launches: one or the other per window.
    assert [c + n for c, n in zip(captures, launches)] == [plan.window_count] * 4
    assert captures[0] > 0 and captures[0] == captures[2] and captures[1] == captures[3] == 0


@pytest.mark.parametrize("graphs", (False, True))
def test_logical_stream_omits_correction_storage_and_can_publish_later(graphs):
    h, shots, labels, logical, probabilities = _problem()
    plan = _SlidingWindowPlan(h, labels, window=3)
    make = factory("BpLsdDecoder", backend="cuda", chunk_shots=len(shots), use_cuda_graph=graphs)
    owner = SlidingWindowDecoder(plan, make, channel_probs=probabilities, logical_observables=logical)
    with owner.start_stream(len(shots), publish_corrections=False) as session:
        expected, flags, delta = drain(session, shots, plan, labels)
        np.testing.assert_array_equal(delta, expected)
    compact = owner.device_bytes_held
    for publish in (True, False, True):
        with owner.start_stream(len(shots), publish_corrections=publish) as session:
            if publish:
                _, observed, status, _ = _consume(session, plan, labels, shots, h, logical)
            else:
                observed, status, _ = drain(session, shots, plan, labels)
            np.testing.assert_array_equal(observed, expected)
            np.testing.assert_array_equal(status, flags)
        assert owner.device_bytes_held > compact


def test_live_sector_windows_with_a_refinement_match_the_finite_call():
    # sd5 R20 through the window of eight paths on CUDA at refinement=16: a live session commits the finite call's
    # logical rows and flags, so no window's commitment moves once committed.
    from test_stream_window_differential import recipe_windows, sd5_r20_shots
    from ldpc.sector import SectorModel

    circuit, labels, shots = sd5_r20_shots(16)
    direct, _ = recipe_windows(SectorModel.from_circuit(circuit), labels, 8, 3, 1,
                               ExecutionProfile("cuda", options={"chunk_shots": 8}), 8, refinement=16)
    for cohort in (shots[:1], shots[1:2], shots[:8]):
        want, flags = direct.batch_decode(cohort, details=True)
        flags = flags.converged
        with direct.start_stream(len(cohort), publish_corrections=False) as session:
            final, final_flags, live = drain(session, cohort, direct.plan, labels)
        np.testing.assert_array_equal(final, want)
        np.testing.assert_array_equal(live, want)
        np.testing.assert_array_equal(final_flags, flags)


@pytest.mark.parametrize("graphs", (False, True))
@pytest.mark.parametrize("window, commit", ((3, 1), (5, 2), (7, 2)), ids=str)
@pytest.mark.parametrize("regime", (4, 8, "soft_i16"))
def test_live_many_round_sector_windows_match_the_finite_call(regime, window, commit, graphs):
    # sd5 R20 through windows of four and of eight paths on CUDA, on floating messages, and with soft feedback alone on int16
    # (hard reweighting needs floating messages): a direct live session and the compiled plan's publish the finite
    # call's logical rows and flags for cohorts of 1, 7 and 8 shots (a live cohort fits one chunk of eight).
    from test_stream_window_differential import recipe_windows, sd5_r20_shots
    from ldpc.sector import SectorModel

    circuit, labels, shots = sd5_r20_shots(16)
    soft = dict(precision="i16", prior_policy="feedback") if regime == "soft_i16" else {}
    direct, compiled = recipe_windows(
        SectorModel.from_circuit(circuit), labels, 8 if soft else regime, window, commit,
        ExecutionProfile("cuda", options={"chunk_shots": 8, "use_cuda_graph": graphs}), 8, **soft)
    for cohort in (shots[:1], shots[1:2], shots[:7], shots[:8]):
        want, flags = direct.batch_decode(cohort, details=True)
        flags = flags.converged
        for start in (lambda: direct.start_stream(len(cohort), publish_corrections=False),
                      lambda: compiled.start_stream(len(cohort))):
            with start() as session:
                final, final_flags, live = drain(session, cohort, direct.plan, labels)
            np.testing.assert_array_equal(final, want)
            np.testing.assert_array_equal(live, want)
            np.testing.assert_array_equal(final_flags, flags)


@pytest.mark.parametrize("name", ("Vibe", "BpLsdDecoder"))
def test_push_gives_a_round_and_returns_the_windows_it_completes(name, require_cuda_device):  # noqa: F811
    check_push(name, "cuda")
