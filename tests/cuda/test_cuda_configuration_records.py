"""What a CUDA decoder reports of its configuration: the options, the route, the repair's kernels and its memory."""

import numpy as np
import pytest
import ldpc
from _circuits import circuit as packaged_circuit
from _helpers import builder_named, decoder_named, ensemble_native, EnsembleBpLsdDecoder

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="CUDA build required")


def make(**options):
    options.setdefault("layered", False)
    return EnsembleBpLsdDecoder(
        [[1, 1, 0], [0, 1, 1]], channel_llrs=[1., 2., 3.],
        backend="cuda", max_iterations=3, ensemble_size=2, member_cutoff="complete_round", **options)


def test_native_recipe_survives_return_value_mutation():
    a = make(chunk_shots=3)
    copied = a.inference_record
    assert copied["fields"]["ensemble_size"] == "2"
    assert "member_count" not in copied["fields"]
    copied["fields"]["message_bits"] = "8"
    assert a.inference_record["fields"]["message_bits"] == "0"


@pytest.mark.parametrize("change", [dict(layered=True)])
def test_numerical_policies_change_native_recipe(change):
    assert make().inference_record["fingerprint"] != make(**change).inference_record["fingerprint"]


def test_fraction_changes_integer_recipe():
    a = make(precision="i16", fractional_bits=5)
    b = make(precision="i16", fractional_bits=6)
    assert a.inference_record["fingerprint"] != b.inference_record["fingerprint"]


def test_prepared_route_names_distinguish_empty_head_and_tail():
    decoder = make(chunk_shots=33)
    assert decoder.execution_record(0)["fields"]["head.route"] == "empty"
    fields = decoder.execution_record(34)["fields"]
    assert fields["head.shots"] == "33" and fields["tail.shots"] == "1"
    assert fields["head.route"] == "independent-members"
    assert fields["scope"] == "prepared-dispatch;not-measured-work"
    # The launch and the construction-time plan it runs under.
    assert int(fields["head.launch_shots"]) >= 1
    assert int(fields["ensemble_plan.budget_bytes"]) > 0
    assert int(fields["ensemble_plan.whole_shots"]) >= 1


def test_the_ensemble_plan_record_reproduces_whole_shots():
    fields = make(chunk_shots=33).execution_record(34)["fields"]
    budget, state, io = (int(fields["ensemble_plan." + key])
                         for key in ("budget_bytes", "shot_state_bytes", "shot_io_bytes"))
    assert io > 0
    assert int(fields["ensemble_plan.whole_shots"]) == min(33, max(budget - 33 * io, 0) // state)


def test_repair_headroom_is_execution_only_and_round_trips():
    a = make(repair_device_headroom_bytes=0)
    b = make(repair_device_headroom_bytes=64 * 1024 * 1024)
    assert a.inference_record == b.inference_record
    assert b.repair_device_headroom_bytes == 64 * 1024 * 1024
    assert b.execution_record(3)["fields"]["repair_device_headroom_bytes"] == str(64 * 1024 * 1024)
    rows = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.uint8)
    (left, left_details), (right, right_details) = a.batch_decode(rows, details=True), b.batch_decode(rows, details=True)
    np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(left_details.iterations, right_details.iterations)
    with pytest.raises(TypeError, match="repair_device_headroom_bytes"):
        make(repair_device_headroom_bytes=-1)


def test_an_omitted_repair_budget_reads_back_the_device_resolution():
    omitted = make()
    explicit = make(repair_workspace_budget_bytes=64 * 1024 * 1024)
    assert explicit.repair_workspace_budget_bytes == 64 * 1024 * 1024
    # A quarter of the card, at least 512 MiB.
    assert omitted.repair_workspace_budget_bytes >= 512 * 1024 * 1024
    assert omitted.inference_record == explicit.inference_record
    for decoder in (omitted, explicit):
        fields = decoder.execution_record(3)["fields"]
        assert fields["repair_workspace_budget_bytes"] == str(decoder.repair_workspace_budget_bytes)
        assert int(fields["repair_one_shot_threads"]) >= 128
    rows = np.array([[0, 0], [1, 0], [1, 1]], dtype=np.uint8)
    (left, left_details), (right, right_details) = (omitted.batch_decode(rows, details=True),
                                                    explicit.batch_decode(rows, details=True))
    np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(left_details.iterations, right_details.iterations)
    for row in rows:
        np.testing.assert_array_equal(omitted.decode(row), explicit.decode(row))


@pytest.mark.parametrize("family", ["BpLsdDecoder", "BpOsdDecoder", "EnsembleBpLsdDecoder", "BpDecoder"])
def test_a_multi_chunk_batch_repairs_its_gathered_failures_with_per_chunk_answers(family):
    h = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], np.uint8)
    options = dict(channel_probs=[.1, .2, .05, .3, .15], backend="cuda", max_iterations=1,
                   chunk_shots=7, layered=False)
    if family.startswith("Ensemble"):
        options.update(ensemble_size=2, seed=5, member_cutoff="complete_round")
    else:
        options.update(schedule="SerialHorizontalCheckwise")
    decoder = decoder_named(family)(h, **options)
    repairs = family != "BpDecoder"
    fields = decoder.execution_record(37)["fields"]
    # Two chunks and never fewer than 4,096 failed shots a shared repair.
    assert fields["repair_batch_shots"] == ("4096" if repairs else "0")
    assert fields["host_repair_accumulation"] == ("1" if repairs else "0")
    assert decoder.execution_record(7)["fields"]["host_repair_accumulation"] == "0"
    rows = np.array([[int(c) for c in f"{i % 8:03b}"] for i in range(37)], np.uint8)
    gathered = decoder.batch_decode(rows)
    # Calls of one chunk or less repair each chunk as it completes.
    chunks = [decoder.batch_decode(rows[start:start + 7]) for start in range(0, 37, 7)]
    np.testing.assert_array_equal(gathered, np.concatenate(chunks))


def test_both_keeps_its_four_rows_on_the_repair_queue():
    # 'both' above two members is four rows on every repair route and queue: the policy reads the four-row
    # hand-off on a call that gathers a planned queue, and the policy's docstring names no queue among the
    # configurations that run 'first_two'. An explicit queue size has no Python keyword; tests/cpp/gpu/repair_batch.cpp
    # (explicit_pairs) and tests/cpp/gpu/secs.inc hold it to per-chunk repair.
    h = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], np.uint8)
    decoder = EnsembleBpLsdDecoder(h, channel_probs=[.1, .2, .05, .3, .15], backend="cuda", max_iterations=1,
                                   chunk_shots=7, layered=False, ensemble_size=3, seed=5, failure_aggregate="both")
    assert decoder.explain()["failure_aggregation_policy"] == "best_of_four"
    fields = decoder.execution_record(37)["fields"]
    assert fields["host_repair_accumulation"] == "1" and fields["repair_batch_planned"] == "1"
    assert "repair_batch_shots" not in type(decoder)._failure_aggregation_policy.__doc__
    named = EnsembleBpLsdDecoder(h, channel_probs=[.1, .2, .05, .3, .15], backend="cuda", max_iterations=1,
                                 chunk_shots=7, layered=False, ensemble_size=3, seed=5, failure_aggregate="first_two")
    assert named.explain()["failure_aggregation_policy"] == "first_two_normalised"


@pytest.mark.parametrize("name", ["repair_device_headroom_bytes", "repair_workspace_budget_bytes"])
@pytest.mark.parametrize("value", [-1, 2**200, 0.5, "invalid", "1.5", "-1", str(2**200)])
def test_cuda_byte_options_reject_invalid_values_with_option_name(name, value):
    with pytest.raises(TypeError, match=name):
        make(**{name: value})


@pytest.mark.parametrize("name", ["repair_device_headroom_bytes", "repair_workspace_budget_bytes"])
@pytest.mark.parametrize("value", [np.int64(64 * 1024 * 1024), str(64 * 1024 * 1024)])
def test_cuda_byte_options_preserve_existing_integer_conversions(name, value):
    assert getattr(make(**{name: value}), name) == 64 * 1024 * 1024


@pytest.mark.parametrize("schedule,fraction", [("SerialHorizontalCheckwise", 1), ("SerialVerticalBitwise", 2)])
def test_an_omitted_fraction_is_recorded_as_the_count_that_runs(schedule, fraction):
    omitted = make(precision="i8", schedule=schedule)
    explicit = make(precision="i8", schedule=schedule, fractional_bits=fraction)
    assert omitted.inference_record == explicit.inference_record
    assert omitted.inference_record["fields"]["fractional_bits"] == str(fraction)


def test_members_an_omitted_fraction_sets_apart_are_recorded_one_by_one():
    members = [ensemble_native.SerialEnsembleMember(ensemble_native.SerialEnsembleAxis.HorizontalChecks, [1, 0]),
               ensemble_native.SerialEnsembleMember(ensemble_native.SerialEnsembleAxis.VerticalBits, [2, 1, 0])]
    omitted = EnsembleBpLsdDecoder([[1, 1, 0], [0, 1, 1]], channel_llrs=[1., 2., 3.], backend="cuda",
                                   max_iterations=3, precision="i8", members=members)
    assert omitted.member_fractional_bits == [1, 2]
    fields = omitted.inference_record["fields"]
    assert (fields["member.0.fractional_bits"], fields["member.1.fractional_bits"]) == ("1", "2")


def _superdense(distance):
    from ldpc.sector import SectorModel
    model = SectorModel.from_circuit(packaged_circuit(f"superdense_uniform_d{distance}_p1e-3"))
    h = np.zeros((model.detector_count, model.parent_count), np.uint8)
    for j, parent in enumerate(model.parents):
        h[list(parent.detectors), j] = 1
    return h, [parent.probability for parent in model.parents]


def _banded(m, n):
    """A banded matrix of one column a bit: the record reads only the shape and the options."""
    rows = [range(r, n, m) for r in range(m)]
    h = ldpc.PCM(m, n, np.cumsum([0] + [len(row) for row in rows]).tolist(), [b for row in rows for b in row])
    return h, [0.01] * n


_TWO_BITS_ONE_WARP = dict(bits_per_step=2, cooperative_threads=32)


@pytest.mark.parametrize("family,wide_shape,options,expected", [
    # Superdense d5 (90 checks) runs lsd0; a shape past 4,096 checks
    # the wide kernel. Both certify: float32, one bit a step, LLR order.
    ("BpLsdDecoder", False, {}, {1: "lsd0+certified", "wide+1": "lsd0+certified"}),
    ("BpLsdDecoder", True, {}, {1: "lsd0-wide+certified", "wide+1": "lsd0-wide+certified"}),
    # Two bits a step: the 128-thread tile sort, and a 32-thread batch launch.
    ("BpLsdDecoder", False, dict(bits_per_step=2, cooperative_threads=128), {1: "radix", "wide+1": "radix"}),
    ("BpLsdDecoder", False, _TWO_BITS_ONE_WARP, {1: "lsd0", "wide+1": "one-warp"}),
    # A gathered batch: its full flush runs one-warp, a terminal flush of at
    # most the wide bound at the one-shot width.
    ("BpLsdDecoder", False, dict(_TWO_BITS_ONE_WARP, chunk_shots=256), {1500: "one-warp|lsd0"}),
    # The further-row hand-off hands its owner four rows a shot.
    ("EnsembleBpLsdDecoder", False, dict(_TWO_BITS_ONE_WARP, ensemble_size=3, chunk_shots=1024),
     {"wide/4": "lsd0", "wide/4+1": "one-warp"}),
    # A compact owner solves one row on its dense pool and launches that pool
    # for its overflow after every larger call.
    ("BpLsdDecoder", False, dict(lsd_local_columns=64, lsd_overflow_slots=4),
     {1: "lsd0+certified", 5: "lsd0|lsd0+certified"}),
])
def test_the_execution_record_names_the_lsd_kernels_the_repair_launches(family, wide_shape, options,
                                                                        expected):
    h, probabilities = _banded(5732, 28000) if wide_shape else _superdense(5)
    decoder = builder_named(family)(h, channel_probs=probabilities, backend="cuda", max_iterations=2, **options)
    # A launch of at most the wide bound runs at the one-shot width, a larger
    # one (or any where there is none) at the batch width.
    wide = int(decoder.execution_record(1)["fields"]["repair_wide_launch_shots"])
    shots = {1: 1, 5: 5, 1500: 1500, "wide+1": wide + 1, "wide/4": wide // 4, "wide/4+1": wide // 4 + 1}
    for key, names in expected.items():
        fields = decoder.execution_record(shots[key])["fields"]
        assert fields["host_repair_accumulation"] == ("1" if key == 1500 else "0")
        assert fields["head.repair_kernel"] == names, key
    assert "head.repair_kernel" not in ldpc.BpOsdDecoder(
        h, channel_probs=probabilities, backend="cuda", max_iterations=2).execution_record(1)["fields"]


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_a_one_warp_compact_batch_in_one_resident_wave_matches_the_dense_owner(precision):
    # Superdense d7's LSD state outgrows the 48 KiB shared stage, so the 32-thread
    # compact-rows kernel keeps more resident workers than the wide bound: a batch
    # one shot past that bound launches it in one wave, without the refill cursor.
    h, probabilities = _superdense(7)
    options = dict(channel_probs=probabilities, backend="cuda", precision=precision, bits_per_step=2)
    compact = ldpc.LsdDecoder(h, _cooperative_threads=32, _lsd_local_columns=128, _lsd_local_rows=64, **options)
    shots = int(compact.execution_record(1)["fields"]["repair_wide_launch_shots"]) + 1
    fields = compact.execution_record(shots)["fields"]
    assert (fields["head.repair_kernel"], fields["repair_threads"]) == ("one-warp", "32")
    errors = np.random.default_rng(7).random((shots, h.shape[1])) < np.asarray(probabilities)
    syndromes = ((errors.astype(np.float32) @ h.T.astype(np.float32)) % 2).astype(np.uint8)
    dense = ldpc.LsdDecoder(h, **options)
    np.testing.assert_array_equal(compact.batch_decode(syndromes), dense.batch_decode(syndromes))


def test_a_matrix_past_8192_checks_names_the_wider_lsd_kernel():
    # 10,920 checks (171 words a row half) are past the wide kernel's 8,192.
    # Its one-shot width is the batch width: no wide window.
    h, probabilities = _banded(10920, 53228)
    decoder = ldpc.BpLsdDecoder(h, channel_probs=probabilities, backend="cuda", max_iterations=2)
    for shots in (1, 64):
        assert decoder.execution_record(shots)["fields"]["head.repair_kernel"] == "lsd0-wider+certified", shots
    assert decoder.execution_record(1)["fields"]["repair_wide_launch_shots"] == "0"


def test_a_mixed_axis_plan_reads_back_every_format_its_members_run():
    """The horizontal and vertical members run fractions 1 and 2: one readback entry each, on the compiled problem."""
    from _helpers import DecodingPlan, ExecutionProfile
    members = [ensemble_native.SerialEnsembleMember(ensemble_native.SerialEnsembleAxis.HorizontalChecks, [1, 0]),
               ensemble_native.SerialEnsembleMember(ensemble_native.SerialEnsembleAxis.VerticalBits, [2, 1, 0])]
    compiled = DecodingPlan("vibe", precision="i8", options=dict(members=members, max_iterations=3)).compile(
        np.array([[1, 1, 0], [0, 1, 1]], np.uint8), channel_llrs=[1., 2., 3.],
        execution=ExecutionProfile(backend="cuda"))
    readback = compiled.explain()["quantization"]
    assert readback["counts"] == (1, 2)
    assert [owner.get("members") for owner in readback["owners"]] == [(0,), (1,)]
    assert all(owner["record"] is not None for owner in readback["owners"])
