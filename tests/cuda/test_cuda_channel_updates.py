"""The CUDA classes' public boundary and their channel updates."""
import numpy as np
import pytest
import ldpc
from _helpers import builder_named, decoder_named, ensemble_native, EnsembleBpDecoder

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"],
    reason="optional CUDA build is disabled",
)


@pytest.mark.parametrize("name", ("BpDecoder", "EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder"))
@pytest.mark.parametrize("schedule,fraction", (("SerialHorizontalCheckwise", 1), ("SerialVerticalBitwise", 2)))
def test_i8_omitted_fraction_matches_cpu_and_explicit_graph(name, schedule, fraction):
    h = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], np.uint8)
    options = dict(precision="i8", max_iterations=2, channel_probs=[.1, .2, .05, .3, .15],
                   schedule=schedule, layered=False)
    if name.startswith("Ensemble"):
        # The CPU-identical cutoff, named.
        options.update(ensemble_size=2, seed=69, member_cutoff="complete_round")
    cpu = decoder_named(name)(h, backend="scalar", **options)
    # Repair classes publish no posterior getter; the same bare CPU cohort is an
    # independent oracle for their BP-to-repair posterior at 'final'. Their default,
    # round_minimum, is held to the CPU's rows by `launch-policy history`.
    repair = name in ("EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder")
    cpu_bp = EnsembleBpDecoder(h, backend="scalar", **options) if repair else cpu
    final = (decoder_named(name)(h, backend="cuda", llr_history="final", collect_posteriors=True, **options)
             if repair else None)
    graph = builder_named(name)(h, backend="cuda", use_cuda_graph=True, collect_posteriors=True, **options)
    explicit = decoder_named(name)(h, backend="cuda", fractional_bits=fraction, collect_posteriors=True,
                                   **options)
    assert graph.fractional_bits == fraction
    for index in (1, 3, 7, 0, 1):
        target = np.array([index >> bit & 1 for bit in range(3)], np.uint8)
        expected = cpu.decode(target)
        if cpu_bp is not cpu:
            cpu_bp.decode(target)
        np.testing.assert_array_equal(graph.decode(target), expected)
        np.testing.assert_array_equal(explicit.decode(target), expected)
        posterior = cpu_bp.last_posterior_llrs if name.startswith("Ensemble") else cpu_bp.log_prob_ratios
        if repair:
            final.decode(target)
        np.testing.assert_array_equal((final if repair else graph).log_prob_ratios, posterior)
        np.testing.assert_array_equal(graph.log_prob_ratios, explicit.log_prob_ratios)
    assert graph.graph_launches > 0


@pytest.mark.parametrize("name", ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder", "EnsembleBpDecoder",
                                  "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder"))
@pytest.mark.parametrize("schedule,fraction", (("SerialHorizontalCheckwise", 1), ("SerialVerticalBitwise", 2)))
def test_a_raw_i8_width_without_a_fraction_runs_the_context_rule(name, schedule, fraction):
    """The native ``message_bits=8`` keyword with no fraction resolves by schedule.

    It reads back, and decodes, exactly as the explicit context-rule fraction
    (never a fixed Q1.6, whose ceiling is 1.98 LLR): Q6.1 on the horizontal schedule, Q5.2 on the vertical,
    and Q5.2 on both under a BP+OSD-0 or BP+LSD-0 repair.
    The central classes name the format ``precision=`` and refuse ``message_bits`` by name; the
    format reads back as ``precision``, and ``message_bits`` does not answer.
    """
    if name in ("BpLsdDecoder", "BpOsdDecoder"):
        fraction = 2
    h = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], np.uint8)
    options = dict(max_iterations=3, channel_probs=[.1, .2, .05, .3, .15],
                   schedule=schedule, layered=False, collect_posteriors=True)
    if name.startswith("Ensemble"):
        # Two constructions decode alike under the deterministic cutoff, named.
        options.update(ensemble_size=2, seed=69, member_cutoff="complete_round")
    with pytest.raises(ValueError, match=f"^{name}: message_bits is a second spelling"):
        decoder_named(name)(h, backend="cuda", message_bits=8, **options)
    explicit = decoder_named(name)(h, backend="cuda", precision="i8",
                                   fractional_bits=fraction, **options)
    # The native class resolves no omitted history; the central class's reads back.
    repair_classes = ("BpLsdDecoder", "BpOsdDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder")
    history = {"llr_history": explicit.llr_history} if name in repair_classes else {}
    raw = type(explicit)(h, message_bits=8, **history, **dict(options, schedule=getattr(ldpc.BpSchedule, schedule)))
    assert raw.fractional_bits == explicit.fractional_bits == fraction
    assert raw.precision == explicit.precision == "i8"
    with pytest.raises(AttributeError):
        raw.message_bits
    for index in range(8):
        target = np.array([index >> bit & 1 for bit in range(3)], np.uint8)
        np.testing.assert_array_equal(raw.decode(target), explicit.decode(target))
        if hasattr(raw, "log_prob_ratios"):
            np.testing.assert_array_equal(raw.log_prob_ratios, explicit.log_prob_ratios)


def test_the_device_fraction_reads_back_resolved_at_every_width():
    """An omitted fraction reads back as the count the owner runs.

    Floating messages have no fixed-point grid (None); int16 is Q10.5 on every
    schedule (an in-place posterior); an int8 cohort fills the byte, and the native owner takes no
    integer count.
    """
    h = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], np.uint8)
    options = dict(max_iterations=3, channel_probs=[.1, .2, .05, .3, .15],
                   schedule="SerialHorizontalCheckwise", layered=False)
    assert ldpc.BpDecoder(h, backend="cuda", **options).fractional_bits is None
    assert ldpc.BpDecoder(h, backend="cuda", precision="f64", **options).fractional_bits is None
    for kind in ("BpDecoder", "EnsembleBpDecoder"):
        assert decoder_named(kind)(h, backend="cuda", precision="i16", **options).fractional_bits == 5
    native = type(EnsembleBpDecoder(h, backend="cuda", ensemble_size=2, **options))
    cohort = dict(options, ensemble_size=2, seed=69, message_bits=8,
                  schedule=ldpc.BpSchedule.SerialHorizontalCheckwise)
    filled = native(h, **cohort)
    assert (filled.fractional_bits, filled.integer_bits) == (1, 6)
    # -1 is the omitted spelling at the native keyword, as in GpuOptions itself.
    assert native(h, fractional_bits=-1, **cohort).fractional_bits == 1
    for keyword in ("integer_bits", "posterior_integer_bits"):
        with pytest.raises(ValueError, match="unsupported CUDA option"):
            native(h, fractional_bits=1, **{keyword: 6}, **cohort)


@pytest.mark.parametrize("name", ("BpDecoder", "BpOsdDecoder", "BpLsdDecoder"))
@pytest.mark.parametrize("precision", ("f32", "f64"))
@pytest.mark.parametrize("schedule", ("Flooding", "SingleScanFlooding"))
@pytest.mark.parametrize("budget", (0, 1, 5))
def test_probability_ratio_original_channel_and_setter(name, precision, schedule, budget):
    h = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    targets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.uint8)
    options = dict(channel_probs=[.6, .9, .05], precision=precision,
                   schedule=schedule, max_iterations=budget, layered=False,
                   check_update=ldpc.BpCheckUpdate.ProductSumProbabilityRatios)
    cpu = decoder_named(name)(h, backend="scalar", **options)
    gpu = builder_named(name)(h, backend="cuda", use_cuda_graph=True, collect_posteriors=True, **options)
    for probabilities in (None, [.9, .6, .01], [.01, .2, .49], [.6, .9, .05]):
        if probabilities is not None:
            if name == "BpDecoder":
                cpu.update_channel_probs(probabilities)
            else:
                options["channel_probs"] = probabilities
                cpu = decoder_named(name)(h, backend="scalar", **options)
            gpu.update_channel_probs(probabilities)
            np.testing.assert_allclose(gpu.explain()["channel_probs"], probabilities,
                                       rtol=1e-7 if precision == "f32" else 1e-15)
        for _ in range(2):
            expected, details = cpu.batch_decode(targets, details=True)
            actual, actual_details = gpu.batch_decode(targets, details=True)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(actual_details.iterations, details.iterations)
        for target in targets:
            np.testing.assert_array_equal(gpu.decode(target), cpu.decode(target))
            if name == "BpDecoder":
                np.testing.assert_allclose(gpu.log_prob_ratios, cpu.log_prob_ratios,
                                           rtol=3e-5 if precision == "f32" else 1e-12,
                                           atol=3e-5 if precision == "f32" else 1e-12)


@pytest.mark.parametrize("name", ("BpDecoder", "OsdDecoder", "LsdDecoder",
                                 "BpOsdDecoder", "BpLsdDecoder",
                                 "EnsembleBpDecoder", "EnsembleBpOsdDecoder",
                                 "EnsembleBpLsdDecoder"))
def test_array_properties_own_storage_and_channel_snapshot_is_independent(name):
    h = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    options = dict(channel_llrs=[.25, 1.25, .5], backend="cuda", collect_posteriors=True)
    if name not in ("OsdDecoder", "LsdDecoder"):
        options["max_iterations"] = 3
    if name.startswith("Ensemble"):
        options["ensemble_size"] = 2
    decoder = decoder_named(name)(h, **options)
    decoder.batch_decode(np.array([[1, 0], [0, 1]], dtype=np.uint8))
    properties = ("log_prob_ratios", "batch_posteriors", "batch_converged",
                  "batch_satisfied", "batch_selected_members")
    retained = {key: getattr(decoder, key) for key in properties}
    original = {key: value.copy() for key, value in retained.items()}
    assert retained["log_prob_ratios"].shape == (3,)
    decoder.decode(np.array([0, 0], dtype=np.uint8))
    for key in properties:
        np.testing.assert_array_equal(retained[key], original[key])
    snapshot = decoder.explain()
    snapshot["channel_llrs"][0] = -1000.
    assert decoder.explain()["channel_llrs"] == [.25, 1.25, .5]
    decoder.update_llrs([1., 2., 3.])
    assert decoder.explain()["channel_llrs"] == [1., 2., 3.]


@pytest.mark.parametrize("name", ("BpOsdDecoder", "BpLsdDecoder"))
@pytest.mark.parametrize("channel_key,values", (
    ("channel_llrs", [.2, .2000000001]),
    ("channel_probs", [.4, .4000000001]),
    ("channel_probs", [.6, .6000000001]),
))
@pytest.mark.parametrize("budget", (0, 1))
def test_i8_pipeline_preserves_direct_double_master(name, channel_key, values, budget):
    # Compose the CPU's i8 BP and its f32 repair explicitly, with the direct
    # i8 BP's original-double channel boundary.
    h = np.array([[1, 1], [1, 1]], dtype=np.uint8)
    target = np.array([1, 1], dtype=np.uint8)
    options = dict(precision="i8", fractional_bits=1, max_iterations=budget,
                   schedule="SerialHorizontalCheckwise", layered=False)
    gpu = builder_named(name)(h, backend="cuda", use_cuda_graph=True,
                              collect_posteriors=True,
                              **options, **{channel_key: values})
    for setter in (None, "update_llrs", "update_channel_probs"):
        key = channel_key if setter is None else (
            "channel_llrs" if "llrs" in setter else "channel_probs")
        current = values if setter is None else (
            [.2, .2000000001] if key == "channel_llrs" else [.4, .4000000001])
        if setter is not None:
            getattr(gpu, setter)(current)
        bp = ldpc.BpDecoder(h, backend="scalar", **options, **{key: current})
        hard = np.asarray(bp.decode(target), dtype=np.uint8)
        posterior = np.asarray(bp.log_prob_ratios, dtype=np.float32)
        converged = np.array_equal((h @ hard) % 2, target) and budget > 0
        expected = hard.copy()
        if not converged:
            # The repair reads the posterior plus each column's prior
            # quantisation remainder (master - code * step), in float32.
            native = getattr(bp, "_native", getattr(bp, "decoder", bp))
            master = np.asarray(current, dtype=np.float64)
            if key == "channel_probs":
                master = np.log((1 - master) / master)
            remainder = master - np.asarray(native._quantised_priors, np.float64) * 2.0 ** -int(native.fractional_bits)
            restored = (np.asarray(bp.log_prob_ratios, np.float64) + remainder).astype(np.float32)
            repair_name = "OsdDecoder" if name == "BpOsdDecoder" else "LsdDecoder"
            repair = decoder_named(repair_name)(h, backend="scalar", precision="f32")
            expected = np.asarray(repair.decode(target, llrs=restored), dtype=np.uint8)
        for _ in range(2):
            np.testing.assert_array_equal(gpu.decode(target), expected)
            np.testing.assert_array_equal(gpu.log_prob_ratios, posterior)


@pytest.mark.parametrize("name", ("EnsembleBpDecoder", "EnsembleBpOsdDecoder",
                                 "EnsembleBpLsdDecoder"))
@pytest.mark.parametrize("values", ([.4, .4000000001], [.6, .6000000001]))
def test_i8_ensemble_keeps_native_float_channel_boundary(name, values):
    # Unlike direct i8 BP, ensemble i8 is a member store on the f32 lane.
    # Promoting its channel to double would change ties and repair outcomes.
    h = np.array([[1, 1], [1, 1]], dtype=np.uint8)
    target = np.array([1, 1], dtype=np.uint8)
    options = dict(precision="i8", fractional_bits=1, max_iterations=1, ensemble_size=2, layered=False,
                   member_cutoff="complete_round")
    near_tie = [1, 1] if name == "EnsembleBpDecoder" else [1, 0]
    gpu = decoder_named(name)(h, backend="cuda", channel_probs=values, **options)
    for updated, channel, want in ((False, values, near_tie), (True, [.02, .4], [0, 1]), (True, values, near_tie)):
        if updated:
            gpu.update_channel_probs(channel)
        cpu = decoder_named(name)(h, backend="scalar", channel_probs=channel, **options)
        np.testing.assert_array_equal(cpu.decode(target), want)
        np.testing.assert_array_equal(gpu.decode(target), want)


@pytest.mark.parametrize("name", ("BpDecoder", "OsdDecoder", "LsdDecoder",
                                 "BpOsdDecoder", "BpLsdDecoder",
                                 "EnsembleBpDecoder", "EnsembleBpOsdDecoder",
                                 "EnsembleBpLsdDecoder"))
@pytest.mark.parametrize("precision", ("f32", "f64"))
def test_graph_transfers_refresh_across_shapes_modes_and_channels(name, precision):
    h = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], np.uint8)
    logical = np.array([[1, 0, 1, 1, 0], [0, 1, 0, 1, 1]], np.uint8)
    targets = np.array([[int(c) for c in f"{i:03b}"] for i in range(8)], np.uint8)
    standalone = name in ("OsdDecoder", "LsdDecoder")
    repair = "Osd" in name or "Lsd" in name
    options = dict(precision=precision, logical_observables=logical)
    if not standalone:
        options.update(max_iterations=1, schedule="SerialHorizontalCheckwise", layered=False)
    if name.startswith("Ensemble"):
        options.update(ensemble_size=2, correction_limit=2, seed=69)
    channels = ([.1, .2, .05, .3, .15], [.4, .01, .2, .15, .45], [.1, .2, .05, .3, .15])
    gpu = builder_named(name)(h, backend="cuda", channel_probs=channels[0],
                              chunk_shots=3, use_cuda_graph=True, collect_posteriors=True, **options)
    retained = []
    for phase, probabilities in enumerate(channels):
        if phase:
            gpu.update_channel_probs(probabilities)
        cpu = decoder_named(name)(h, backend="scalar", channel_probs=probabilities, **options)
        for turn, count in enumerate((1, 4, 11, 11, 7, 2, 0, 8)):
            rows = targets[(np.arange(count) + 3 * turn + phase) % 8].copy()
            expected_bits, details = cpu.batch_decode_correction(rows, details=True)
            for want_logical in (False, True, False):
                method = gpu.batch_decode if want_logical else gpu.batch_decode_correction
                expected_output = (expected_bits @ logical.T) % 2 if want_logical else expected_bits
                recorded, call_details = method(rows, details=True)
                np.testing.assert_array_equal(recorded, expected_output)
                if not standalone:
                    np.testing.assert_array_equal(call_details.iterations, details.iterations)
                actual = method(rows)
                assert isinstance(actual, np.ndarray)
                np.testing.assert_array_equal(actual, expected_output)
                assert gpu.batch_posteriors.size == count * h.shape[1]
                assert gpu.batch_satisfied.shape == (count,)
                if repair:
                    failed = count if standalone else np.count_nonzero(gpu.batch_converged == 0)
                    assert gpu.osd_invocations + gpu.lsd_invocations == failed
                retained.append((actual, actual.copy()))
            rows.fill(0)  # Completed transfers must not borrow caller storage.
    for actual, snapshot in retained:
        np.testing.assert_array_equal(actual, snapshot)
    assert gpu.graph_launches > 0


@pytest.mark.parametrize("name", ("OsdDecoder", "LsdDecoder"))
def test_graph_cache_invalidates_on_growth_and_channel_rebuild(name):
    h = np.array([[1, 1]], np.uint8)
    logical = np.array([[1, 0]], np.uint8)
    gpu = builder_named(name)(h, backend="cuda", channel_llrs=[1., 2.],
                              logical_observables=logical, chunk_shots=8,
                              use_cuda_graph=True)
    cpu = decoder_named(name)(h, backend="scalar", channel_llrs=[1., 2.])

    def decode(count, want_logical=False):
        rows = np.ones((count, 1), np.uint8)
        actual = (gpu.batch_decode if want_logical else gpu.batch_decode_correction)(rows)
        expected = np.asarray(cpu.decode([1], llrs=[1., 2.]), np.uint8)
        if want_logical:
            expected = (logical @ expected) % 2
        np.testing.assert_array_equal(actual, np.tile(expected, (count, 1)))
        assert gpu.osd_invocations + gpu.lsd_invocations == count

    # Graphs are captured for one-shot calls only; larger calls run eagerly.
    assert gpu.graph_captures == gpu.cached_graph_count == 0
    decode(3)
    assert gpu.graph_captures == gpu.cached_graph_count == 0
    pinned = gpu.pinned_workspace_bytes
    assert pinned > 0
    decode(1)
    assert gpu.graph_captures == gpu.cached_graph_count == 1
    launches = gpu.graph_launches
    decode(1)
    assert gpu.graph_captures == 1 and gpu.graph_launches == launches + 1
    for count, want_logical in ((2, False), (2, True), (1, True), (1, False)):
        decode(count, want_logical)
        assert gpu.pinned_workspace_bytes == pinned
    assert gpu.graph_captures == 2 and gpu.cached_graph_count == 2
    decode(8)  # growth invalidates the cached graphs
    assert gpu.graph_captures == 2 and gpu.cached_graph_count == 0
    assert gpu.pinned_workspace_bytes >= pinned
    decode(1)
    assert gpu.graph_captures == 3 and gpu.cached_graph_count == 1
    gpu.update_llrs([2., 1.])
    assert gpu.graph_captures == gpu.cached_graph_count == 0
    np.testing.assert_array_equal(gpu.decode_correction([1]), [0, 1])
    assert gpu.graph_captures == 1


@pytest.mark.parametrize("details", (False, True))
@pytest.mark.parametrize("name", ("OsdDecoder", "LsdDecoder"))
def test_a_batch_with_ratios_of_each_shot_publishes_the_whole_call(name, details):
    """Every read-back is that of the batch with the same ratios stored, also where shots have no solution or none are given."""
    h = np.array([[1, 1], [1, 1]], np.uint8)
    llrs, rows = np.array([1., 2.]), np.array([[0, 1], [1, 1], [0, 0], [1, 0]], np.uint8)
    gpu, stored = (builder_named(name)(h, backend="cuda", channel_llrs=llrs, collect_posteriors=True) for _ in "ab")
    for targets in (rows, rows[:0], rows[1:3]):
        actual = gpu.batch_decode(targets, llrs=np.tile(llrs, (len(targets), 1)), details=details)
        if details:
            actual, record = actual
            np.testing.assert_array_equal(record.converged, targets[:, 0] == targets[:, 1])
        np.testing.assert_array_equal(actual, stored.batch_decode(targets))
        for field in ("batch_satisfied", "batch_converged", "batch_posteriors", "batch_selected_members", "converged",
                      "log_prob_ratios", "osd_invocations", "lsd_invocations"):
            np.testing.assert_array_equal(getattr(gpu, field), getattr(stored, field), err_msg=field)


@pytest.mark.parametrize("name", ("EnsembleBpDecoder", "EnsembleBpOsdDecoder",
                                 "EnsembleBpLsdDecoder"))
@pytest.mark.parametrize("fraction", (0, 1, 3, 6))
def test_i8_ensemble_explicit_q_format_preserves_full_store(name, fraction):
    h = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], np.uint8)
    rows = np.array([[int(c) for c in f"{i:03b}"] for i in range(8)], np.uint8)
    options = dict(channel_probs=[.01, .2, .05, .3, .15], precision="i8",
                   fractional_bits=fraction, max_iterations=3, ensemble_size=2,
                   correction_limit=2, layered=True, seed=69)
    cpu = decoder_named(name)(h, backend="scalar", **options)
    plain = decoder_named(name)(h, backend="cuda", use_cuda_graph=True, collect_posteriors=True, **options)
    assert (plain.integer_bits, plain.posterior_integer_bits) == (7 - fraction, 7 - fraction)
    for target in rows:
        np.testing.assert_array_equal(plain.decode(target), cpu.decode(target))


@pytest.mark.parametrize("name,precision,schedule", [
    (name, precision, schedule)
    for name in ("BpDecoder", "OsdDecoder", "LsdDecoder", "BpOsdDecoder",
                 "BpLsdDecoder", "EnsembleBpDecoder", "EnsembleBpOsdDecoder",
                 "EnsembleBpLsdDecoder")
    for precision in (("f32", "f64") if name in ("OsdDecoder", "LsdDecoder")
                      else ("f32", "f64", "i16", "i8"))
    for schedule in (("SerialHorizontalCheckwise",) if name in ("OsdDecoder", "LsdDecoder")
                     else ("SerialHorizontalCheckwise", "SerialVerticalBitwise"))
])
def test_posteriors_are_opt_in_and_preserve_logical_replay_and_metadata(name, precision, schedule):
    h = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], np.uint8)
    logical = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], np.uint8)
    standalone = name in ("OsdDecoder", "LsdDecoder")
    repair = name not in ("BpDecoder", "EnsembleBpDecoder")
    options = dict(backend="cuda", precision=precision, channel_probs=[.1, .2, .3, .4],
                   logical_observables=logical, chunk_shots=3, use_cuda_graph=True)
    if not standalone:
        options.update(max_iterations=1, schedule=schedule, layered=False)
    if name.startswith("Ensemble"):
        # first_two: the replay counts one solve a failed shot.
        options.update(ensemble_size=4, correction_limit=4, seed=69, failure_aggregate="first_two")
    if precision in ("i16", "i8"):
        options["fractional_bits"] = 6 if precision == "i16" else 1
    # A default owner publishes no posterior (CPU owners always do); True opts in.
    full = builder_named(name)(h, collect_posteriors=True, **options)
    lean = builder_named(name)(h, **options)
    assert full.collect_posteriors is True
    assert lean.collect_posteriors is False
    retained = []
    for turn, count in enumerate((1, 3, 2, 7, 7, 0, 4, 1)):
        if turn == 4:
            before = np.array(full.decode_correction([0, 1, 0]))
            fresh = builder_named(name)(h, **dict(options, channel_probs=[.4, .3, .2, .1]))
            for decoder in (full, lean):
                decoder.update_channel_probs([.4, .3, .2, .1])
                row = np.array(decoder.decode_correction([0, 1, 0]))
                np.testing.assert_array_equal(row, fresh.decode_correction([0, 1, 0]))
                assert not np.array_equal(row, before)
        rows = np.array([[(i + turn) >> b & 1 for b in range(3)]
                         for i in range(count)], np.uint8).reshape(count, 3)
        for want_logical in (True, False, True):
            method = "batch_decode" if want_logical else "batch_decode_correction"
            if not standalone:
                np.testing.assert_array_equal(getattr(lean, method)(rows, details=True)[1].iterations,
                                              getattr(full, method)(rows, details=True)[1].iterations)
            expected = getattr(full, method)(rows)
            actual = getattr(lean, method)(rows)
            assert isinstance(expected, np.ndarray) and isinstance(actual, np.ndarray)
            np.testing.assert_array_equal(actual, expected)
            for key in ("batch_converged", "batch_satisfied", "batch_selected_members"):
                np.testing.assert_array_equal(getattr(lean, key), getattr(full, key))
            assert lean.log_prob_ratios.size == lean.batch_posteriors.size == 0
            assert full.batch_posteriors.size == count * h.shape[1]
            assert full.log_prob_ratios.size == (h.shape[1] if count else 0)
            if repair:
                failed = count if standalone else np.count_nonzero(full.batch_converged == 0)
                assert lean.osd_invocations + lean.lsd_invocations == failed
            retained.append((actual, actual.copy()))
    for actual, saved in retained:
        np.testing.assert_array_equal(actual, saved)
    assert lean.graph_launches > 0
    assert lean.pinned_workspace_bytes < full.pinned_workspace_bytes


@pytest.mark.parametrize("members", (1, 2, 4, 16))
@pytest.mark.parametrize("fraction", (0, 1, 3, 6))
@pytest.mark.parametrize("sticky", (False, True))
def test_vertical_i8_ensemble_logical_cutoff_matches_cpu(members, fraction, sticky):
    h = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1],
                  [1, 0, 1, 0, 0]], np.uint8)
    logical = np.array([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], np.uint8)
    options = dict(channel_probs=[.1, .2, .3, .4, .15], precision="i8",
                   fractional_bits=fraction, _sticky_posterior=sticky,
                   schedule="SerialVerticalBitwise", layered=False,
                   max_iterations=3, ensemble_size=members,
                   correction_limit=members, seed=69, logical_observables=logical)
    cpu = EnsembleBpDecoder(h, backend="scalar", **options)
    gpu = EnsembleBpDecoder(h, backend="cuda", use_cuda_graph=True,
                                 chunk_shots=3, collect_posteriors=False, **options)
    for turn in range(2):
        rows = np.array([[(i + turn) >> b & 1 for b in range(3)]
                         for i in range(8)], np.uint8)
        expected = np.asarray([cpu.decode_correction(row) for row in rows])
        actual, details = gpu.batch_decode_correction(rows, details=True)
        iterations = details.iterations
        np.testing.assert_array_equal(actual, expected)
        for i, row in enumerate(rows):
            cpu.decode_correction(row)
            assert iterations[i] == cpu.iter
            assert bool(gpu.batch_converged[i]) == cpu.converged
            assert gpu.batch_selected_members[i] == cpu.last_selected_member
        logical_actual, logical_details = gpu.batch_decode(rows, details=True)
        np.testing.assert_array_equal(logical_actual, (expected @ logical.T) % 2)
        np.testing.assert_array_equal(logical_details.iterations, iterations)
        assert gpu.batch_posteriors.size == 0


@pytest.mark.parametrize("vertical_first", [False, True])
@pytest.mark.parametrize("fraction", [None, 0, 6])
def test_i8_ensemble_mixed_axes_preserve_members_and_fraction(vertical_first, fraction):
    h = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)
    members = [ensemble_native.SerialEnsembleMember(ensemble_native.SerialEnsembleAxis.HorizontalChecks, [0, 1]),
               ensemble_native.SerialEnsembleMember(ensemble_native.SerialEnsembleAxis.VerticalBits, [0, 1, 2])]
    if vertical_first:
        members.reverse()
    # The deterministic cutoff, named: under arrival either member wins a shot
    # both prove, so two decoders could publish different valid corrections.
    options = dict(channel_probs=[.1, .2, .3], precision="i8",
                   max_iterations=2, members=members, member_cutoff="complete_round")
    # CPU int8 ensembles refuse mixed-axis member sets.
    with pytest.raises((ValueError, RuntimeError)):
        EnsembleBpDecoder(h, backend="scalar", fractional_bits=1, **options)
    expected_fraction = fraction if fraction is not None else 2 if vertical_first else 1
    # A named fraction applies to every member; an omitted one resolves each member at its own
    # axis (i8: 1 horizontal, 2 vertical), and that per-member list reads back.
    per_member = [2, 1] if vertical_first else [1, 2]
    named = dict(fractional_bits=fraction) if fraction is not None else {}
    automatic = EnsembleBpDecoder(h, backend="cuda", fractional_bits=fraction,
                                      use_cuda_graph=True, collect_posteriors=True, **options)
    explicit = EnsembleBpDecoder(h, backend="cuda", collect_posteriors=True, **named, **options)
    assert automatic.fractional_bits == explicit.fractional_bits == expected_fraction
    assert automatic.member_fractional_bits == explicit.member_fractional_bits == (
        per_member if fraction is None else [])
    for decoder in (automatic, explicit):
        assert [(m.axis, list(m.order)) for m in decoder.members] == [
            (m.axis, list(m.order)) for m in members]
    for target in ([1, 0], [0, 1], [1, 1], [0, 0], [1, 0]):
        np.testing.assert_array_equal(automatic.decode(target), explicit.decode(target))
        np.testing.assert_array_equal(automatic.log_prob_ratios, explicit.log_prob_ratios)
    assert automatic.graph_launches > 0


@pytest.mark.parametrize("precision,fraction", (("i16", 6), ("i8", 1)))
@pytest.mark.parametrize("schedule", ("SerialHorizontalCheckwise", "SerialVerticalBitwise"))
def test_integer_m1_publishes_the_direct_raw_posterior(precision, fraction, schedule):
    # CUDA M1 is the direct owner in every format; the CPU twin's integer M1
    # runs the ensemble, so on a failed shot its raw posterior is the
    # L2-normalised aggregate in the store's grid: the direct posterior's
    # direction.
    h = np.array([[1, 1], [0, 0]], np.uint8)
    options = dict(channel_llrs=[.25, 1.], precision=precision,
                   fractional_bits=fraction, max_iterations=1, ensemble_size=1,
                   layered=False, schedule=schedule)
    cpu = EnsembleBpDecoder(h, backend="auto", **options)
    gpu = EnsembleBpDecoder(h, backend="cuda", use_cuda_graph=True, collect_posteriors=True, **options)
    for target in ([1, 1], [0, 0], [1, 1]):
        np.testing.assert_array_equal(gpu.decode(target), cpu.decode(target))
        assert gpu.converged == cpu.converged
        if cpu.converged:
            np.testing.assert_array_equal(gpu.log_prob_ratios, cpu.last_posterior_llrs)
        else:
            direct = np.asarray(gpu.log_prob_ratios, np.float64)
            aggregate = np.asarray(cpu.last_posterior_llrs, np.float64)
            np.testing.assert_allclose(aggregate / np.linalg.norm(aggregate),
                                       direct / np.linalg.norm(direct), rtol=1e-6)


@pytest.mark.parametrize("name", ("BpDecoder", "OsdDecoder", "LsdDecoder", "BpOsdDecoder",
                                 "BpLsdDecoder", "EnsembleBpDecoder", "EnsembleBpOsdDecoder",
                                 "EnsembleBpLsdDecoder"))
@pytest.mark.parametrize("precision", ("f32", "f64"))
def test_single_array_boundary_owns_results_and_preserves_validation(name, precision):
    h = np.eye(2, dtype=np.uint8)
    options = dict(channel_llrs=[1., 2.], backend="cuda", precision=precision,
                   logical_observables=np.array([[1, 1]], np.uint8),
                   use_cuda_graph=True)
    if name not in ("OsdDecoder", "LsdDecoder"):
        options["max_iterations"] = 2
    if name.startswith("Ensemble"):
        options["ensemble_size"] = 2
        options.update(layered=False, member_cutoff="complete_round")
    decoder = builder_named(name)(h, **options)
    source = np.array([1, 99, 0, 99], np.uint8)
    readonly = source[::2].copy()
    readonly.flags.writeable = False
    retained = []
    for row in (readonly, source[::2], source[2::-2], np.array([True, False]),
                np.array([255, 0], np.uint8).view(bool), np.array([1, 0], np.int64), [1, 0], (1, 0)):
        expected = np.asarray(row, dtype=np.uint8)
        actual = decoder.decode_correction(row)
        logical = decoder.decode(row)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(logical, [expected.sum() % 2])
        assert actual.dtype == logical.dtype == np.uint8
        retained.extend(((actual, actual.copy()), (logical, logical.copy())))
    for bad in (np.array([2, 0], np.uint8), np.array([256, 0]), [-1, 0],
                [0.5, 0], np.array([[1, 0]], np.uint8), [1], [1, 0, 1]):
        with pytest.raises((RuntimeError, ValueError, TypeError)):
            decoder.decode_correction(bad)
    decoder.decode_correction([0, 0])
    for actual, expected in retained:
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(source, [1, 99, 0, 99])


def test_single_dlpack_import_lifetime_and_reentrant_access():
    from test_batch_dlpack_boundary import Producer, KDLCUDA

    decoder = ldpc.BpDecoder(np.eye(2, dtype=np.uint8), channel_llrs=[1., 2.],
                              backend="cuda", max_iterations=2, _use_cuda_graph=True)
    attempts = []

    class RowProducer(Producer):
        def __init__(self, *, boolean=False, device_type=1, callback=None):
            super().__init__([[1, 0]], device_type=device_type, poison=0)
            self._mt.dl_tensor.ndim = 1
            self._shape[0], self._strides[0] = 2, 1
            self._mt.dl_tensor.dtype.code = 6 if boolean else 1
            self.callback = callback

        def __dlpack__(self, **kwargs):
            if self.callback:
                self.callback()
            return super().__dlpack__(**kwargs)

    def reenter():
        for action in (lambda: decoder.decode([0, 0]),
                       lambda: decoder.batch_decode([[0, 0]]),
                       lambda: decoder.update_llrs([3., 4.]),
                       lambda: decoder.batch_satisfied):
            with pytest.raises(RuntimeError, match="already in use"):
                action()
            attempts.append(True)
        assert decoder.bit_count == 2  # immutable readback stays available

    for boolean in (False, True):
        row = RowProducer(boolean=boolean, callback=reenter)
        np.testing.assert_array_equal(decoder.decode(row), [1, 0])
        assert row.exports == row.released == 1
        assert list(row.storage) == [0, 0]
    assert len(attempts) == 8
    with pytest.raises(ValueError, match="CPU memory"):
        decoder.decode(RowProducer(device_type=KDLCUDA))
    decoder.update_llrs([3., 4.])  # failed import released the guard
    np.testing.assert_array_equal(decoder.decode([1, 0]), [1, 0])


@pytest.mark.parametrize("name", ("BpDecoder", "OsdDecoder", "LsdDecoder"))
def test_single_empty_outputs_and_standalone_override(name):
    standalone = name != "BpDecoder"
    options = {} if standalone else dict(max_iterations=1)
    with pytest.raises(ValueError, match="at least one row"):
        decoder_named(name)(np.eye(2, dtype=np.uint8), channel_llrs=[1., 2.],
                            logical_observables=np.empty((0, 2), np.uint8),
                            backend="cuda", **options)
    decoder = builder_named(name)(np.eye(2, dtype=np.uint8), channel_llrs=[1., 2.],
                                  logical_observables=np.array([[1, 0]], np.uint8),
                                  backend="cuda", use_cuda_graph=True, **options)
    for _ in range(2):
        result = decoder.decode(np.array([1, 0], np.uint8))
        np.testing.assert_array_equal(result, [1])
        assert result.dtype == np.uint8
        if standalone:
            np.testing.assert_array_equal(decoder.decode_correction(np.array([1, 0], np.uint8), llrs=[2., 1.]), [1, 0])
            np.testing.assert_array_equal(decoder.decode(np.array([0, 1], bool), llrs=[2., 1.]), [0])
        np.testing.assert_array_equal(decoder.decode_correction([0, 1]), [0, 1])
    empty = builder_named(name)(np.empty((0, 0), np.uint8), channel_llrs=[], backend="cuda",
                                logical_observables=np.empty((1, 0), np.uint8),
                                use_cuda_graph=True, **options)
    for _ in range(2):
        assert empty.decode_correction(np.array([], np.uint8)).shape == (0,)
        np.testing.assert_array_equal(empty.decode(np.array([], np.uint8)), [0])
        if standalone:
            assert empty.decode_correction([], llrs=[]).shape == (0,)
            np.testing.assert_array_equal(empty.decode([], llrs=[]), [0])


@pytest.mark.parametrize("name", ("OsdDecoder", "LsdDecoder"))
@pytest.mark.parametrize("precision,dtype", (("f32", np.float32), ("f64", np.float64)))
def test_solve_borrows_exact_llrs_and_keeps_finite_fallback_validation(name, precision, dtype):
    import weakref

    decoder = builder_named(name)(np.array([[1, 1]], np.uint8), backend="cuda", precision=precision,
                                  channel_llrs=[1., 2.], logical_observables=np.array([[1, 0]], np.uint8),
                                  use_cuda_graph=True)
    source = np.array([1., 99., 2., 99.], dtype)
    readonly = source[::2].copy()
    readonly.flags.writeable = False
    unaligned = np.ndarray((2,), dtype=dtype, buffer=bytearray(2 * np.dtype(dtype).itemsize + 1), offset=1)
    unaligned[:] = [1., 2.]
    assert unaligned.flags.c_contiguous and not unaligned.flags.aligned
    for values in (readonly, unaligned, source[::2], source[2::-2], [1., 2.], np.array([1, 2], np.int64)):
        expected = [1, 0] if values[0] < values[1] else [0, 1]
        np.testing.assert_array_equal(decoder.decode_correction(np.array([1], np.uint8), llrs=values), expected)
        np.testing.assert_array_equal(decoder.decode([1], llrs=values), expected[:1])
    np.testing.assert_array_equal(source, [1., 99., 2., 99.])

    class TemporaryLlrs:
        exports = []

        def __dlpack_device__(self):
            return (1, 0)

        def __dlpack__(self, **kwargs):
            del kwargs
            with pytest.raises(RuntimeError, match="already in use"):
                decoder.update_llrs([3., 4.])
            values = np.array([2., 1.], dtype)
            self.exports.append(weakref.ref(values))
            return values.__dlpack__()

    values = TemporaryLlrs()
    np.testing.assert_array_equal(decoder.decode_correction([1], llrs=values), [0, 1])
    assert len(values.exports) == 1 and values.exports[0]() is None
    for bad in (np.array([np.nan, 1.], dtype), np.array([np.inf, 1.], dtype), [1., -np.inf]):
        with pytest.raises(ValueError, match="finite"):
            decoder.decode_correction([1], llrs=bad)
    for bad in (np.array([1.], dtype), np.ones((1, 2), dtype)):
        with pytest.raises(ValueError, match="length|dimensional"):
            decoder.decode_correction([1], llrs=bad)
    np.testing.assert_array_equal(decoder.decode_correction([1]), [1, 0])
