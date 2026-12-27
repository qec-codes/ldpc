"""CUDA ensembles on one axis or both: member refill, member_cutoff, windows, Sinter, and the rows their repair takes."""

import numpy as np
import pytest
import ldpc
import ldpc._decoders.plan_options
from test_cuda_device_input import DeviceArray, cuda  # noqa: F401  (the CUDA runtime fixture)
from test_cuda_profiles import H, L, make
from _circuits import circuit as packaged_circuit, temporal_dem
from _helpers import (
    all_syndromes, decoder_named, ensemble_native, EnsembleBpDecoder, EnsembleBpLsdDecoder, is_unavailable_isa_refusal, owner_plan,
    row_and_flag, rows_and_flags, rows_and_iterations, syndrome_for)

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="CUDA build required")


def _axis_options(axis):
    if axis == "mixed":
        return dict(axes=[ensemble_native.SerialEnsembleAxis.HorizontalChecks,
                          ensemble_native.SerialEnsembleAxis.VerticalBits,
                          ensemble_native.SerialEnsembleAxis.HorizontalChecks])
    return dict(schedule=axis)


def _explicit_layered_hvv(matrix):
    # Independent expected descriptors: only the public single-axis generators.
    h, _ = ensemble_native.generate_layered_members(matrix, ensemble_size=1, seed=69,
                                         axis=ensemble_native.SerialEnsembleAxis.HorizontalChecks)
    v, _ = ensemble_native.generate_layered_members(matrix, ensemble_size=2, seed=69,
                                         axis=ensemble_native.SerialEnsembleAxis.VerticalBits)
    return [h[0], v[0], v[1]]


def _assert_layered_descriptors(owner, expected):
    assert [(m.axis, list(m.order)) for m in owner.members] == [
        (m.axis, list(m.order)) for m in expected]


@pytest.mark.parametrize("precision", ["f32", "f64", "i8", "i16"])
@pytest.mark.parametrize("repair", ["lsd", "osd"])
def test_generated_mixed_layered_matches_explicit(precision, repair):
    from ldpc import _core
    from _helpers import DecodingPlan, ExecutionProfile, RepairOptions

    # One H layer and four V layers admit H/V/V; equal positive priors and
    # low alpha keep every nonzero target failed after one BP iteration.
    matrix = np.zeros((4, 16), np.uint8)
    for row in range(4):
        matrix[row, 4 * row:4 * row + 4] = 1
    logical = np.array([[bit % 3 == 0 for bit in range(16)]], np.uint8)
    members = _explicit_layered_hvv(matrix)
    axes = [m.axis for m in members]
    inference = dict(max_iterations=1, min_sum_normalization=.125, correction_limit=1, member_cutoff="complete_round")
    fraction = 2 if precision == "i8" else 5 if precision == "i16" else None
    if fraction is not None:
        inference["fractional_bits"] = fraction
    generated = dict(inference, layered=True, ensemble_size=3, seed=69, axes=axes)
    explicit = dict(inference, members=members)
    execution = dict(chunk_shots=3, use_cuda_graph=True, collect_posteriors=True)
    central_name = "EnsembleBpLsdDecoder" if repair == "lsd" else "EnsembleBpOsdDecoder"
    native_row = next(row for row in _core._decoder_specs()
                      if row["central_name"] == central_name and row["dtype"] == (
                          "f64" if precision == "f64" else "f32"))
    native = getattr(_core, native_row["cuda_bound_name"])
    rows = np.array([[1, 1, 1, 1], [1, 0, 1, 0], [0, 0, 0, 0],
                     [0, 1, 0, 1], [1, 1, 0, 0]], np.uint8)
    for route in ("native", "central", "plan"):
        pair = []
        for options in (explicit, generated):
            if route == "native":
                options = dict(options)
                if fraction is not None:
                    options["message_bits"] = int(precision[1:])
                decoder = native(matrix, channel_llrs=[1.] * 16,
                                 logical_observables=logical,
                                 **execution, **options)
            elif route == "central":
                decoder = decoder_named(central_name)(matrix, channel_llrs=[1.] * 16,
                    logical_observables=logical,
                    backend="cuda", precision=precision,
                    **execution, **options)
            else:
                decoder = DecodingPlan("vibe", precision=precision, options=options,
                    repair=RepairOptions(repair)).compile(matrix, channel_llrs=[1.] * 16,
                        logical_observables=logical,
                        execution=ExecutionProfile("cuda", options=execution))
            _assert_layered_descriptors(decoder._decoder if route == "plan" else decoder, members)
            pair.append(decoder)
        expected, actual = pair
        owners = [d._decoder if route == "plan" else d for d in pair]
        if route == "plan":  # a plan's record carries its proof flags; a CUDA lane's, the iterations
            physical = lambda d, t: rows_and_flags(d.batch_decode_correction(t, details=True))  # noqa: E731
            logical_rows = lambda d, t: rows_and_flags(d.batch_decode(t, details=True))  # noqa: E731
        else:
            physical = lambda d, t: rows_and_iterations(d.batch_decode_correction(t, details=True))  # noqa: E731
            logical_rows = lambda d, t: rows_and_iterations(d.batch_decode(t, details=True))  # noqa: E731
        for targets in (rows, rows[::-1].copy(), rows[:1]):
            expected_result = physical(expected, targets)
            for observed, wanted in zip(physical(actual, targets), expected_result, strict=True):
                np.testing.assert_array_equal(observed, wanted)
            corrections = expected_result[0]
            valid = expected_result[1] if route == "plan" else owners[0].batch_satisfied
            assert np.all(valid)
            np.testing.assert_array_equal(corrections @ matrix.T % 2, targets)
            for field in ("batch_converged", "batch_satisfied", "batch_selected_members", "batch_posteriors"):
                np.testing.assert_array_equal(getattr(owners[0], field), getattr(owners[1], field))
            assert not np.any(owners[1].batch_converged[np.any(targets, axis=1)])
            assert getattr(owners[1], repair + "_invocations") > 0
            expected_logical = corrections @ logical.T % 2
            expected_result = logical_rows(expected, targets)
            actual_result = logical_rows(actual, targets)
            for observed, wanted in zip(actual_result, expected_result, strict=True):
                np.testing.assert_array_equal(observed, wanted)
            for result, owner in zip((expected_result, actual_result), owners, strict=True):
                projected = result[0]
                proof = result[1] if route == "plan" else owner.batch_satisfied
                np.testing.assert_array_equal(projected, expected_logical)
                np.testing.assert_array_equal(proof, valid)


def test_generated_mixed_layered_sinter_reconstruction():
    import json
    import pickle
    pytest.importorskip("sinter")
    pytest.importorskip("stim")
    from _helpers import DecodingPlan, ExecutionProfile, vibe_order
    from ldpc.dem import compile_dem
    from ldpc.sinter_decoder import SinterDecoder

    dem = temporal_dem()  # Nontrivial detector/logical affine offsets retained.
    matrices = compile_dem(dem)
    members = _explicit_layered_hvv(matrices.check_matrix)
    options = dict(max_iterations=3, min_sum_normalization=.5, correction_limit=1)
    explicit = DecodingPlan("vibe", precision="i8", repair=ldpc._decoders.plan_options.RepairOptions("osd"),
                            options=dict(options, members=members, member_cutoff="complete_round"))
    profile = ExecutionProfile("cuda", options=dict(chunk_shots=3, use_cuda_graph=True))
    adapter = SinterDecoder(ldpc.Vibe, method="full", backend="cuda", precision="i8", repair="osd", layered=True,
                            ensemble_size=3, seed=69, chunk_shots=3, _use_cuda_graph=True, _max_batch_shots=3,
                            **vibe_order(dict(options, axes=[m.axis for m in members])))
    restored = pickle.loads(pickle.dumps(adapter))
    assert restored.configuration() == adapter.configuration()
    json.dumps(restored.configuration(), allow_nan=False)
    worker = restored.compile_decoder_for_dem(dem=dem)
    _assert_layered_descriptors(worker._decoder, members)
    reference = explicit.compile(matrices.check_matrix, channel_probs=matrices.channel_probs,
        logical_observables=matrices.logical_observables, execution=profile)
    targets = np.array([[value >> bit & 1 for bit in range(3)] for value in range(8)], np.uint8)
    for rows in (targets, targets[::-1].copy(), targets[:1]):
        expected, proof = reference.batch_decode(rows ^ matrices.detector_offset, details=True)
        proof = proof.converged
        assert np.all(proof)
        expected ^= matrices.logical_offset
        packed = np.packbits(rows, axis=1, bitorder="little")
        before = packed.copy()
        actual = worker.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
        np.testing.assert_array_equal(actual, np.packbits(expected, axis=1, bitorder="little"))
        np.testing.assert_array_equal(packed, before)


def _mixed_plan_options(axis):
    # Tiny chain graphs have only two colour layers. Regenerate ordinary local
    # permutations so all three members fit without sharing orders. The
    # fraction is omitted: a mixed-axis integer cohort's members resolve apart.
    return dict(max_iterations=4, ensemble_size=3, correction_limit=2,
                seed=69, layered=False, member_cutoff="complete_round", **_axis_options(axis))


def _assert_member_numerics(compiled, options):
    plan = getattr(compiled, "_plan", None)  # a compiled plan, or the native owner a class call returns
    owners = (compiled,) if plan is None else compiled._decoder._inners if plan.window else (compiled._decoder,)
    for owner in owners:
        if "axes" in options:
            assert [member.axis for member in owner.members] == options["axes"]
        fields = owner.inference_record["fields"]
        fractions = owner.member_fractional_bits
        bits = {"i16": 16, "i8": 8}.get(owner.precision, 0)
        # Members read back one by one exactly where their fractions resolve
        # apart: an int8 cohort of both axes (int16 resolves 5 on either).
        assert bool(fractions) == ("axes" in options and bits == 8)
        assert not fractions or len(set(fractions)) > 1
        for member, fraction in enumerate(fractions):
            prefix = f"member.{member}."
            assert fields[prefix + "message_bits"] == str(bits)
            assert fields[prefix + "fractional_bits"] == str(fraction)
            assert fields[prefix + "integer_bits"] == str(bits - 1 - fraction)
        if not fractions:
            assert "member.0.fractional_bits" not in fields
    return owners


@pytest.mark.parametrize("family", ["ensemble_bp", "ensemble_bp_lsd", "ensemble_bp_osd"])
@pytest.mark.parametrize("axis", ["SerialHorizontalCheckwise", "SerialVerticalBitwise", "mixed"])
@pytest.mark.parametrize("precision", ["i8", "i16"])
def test_mixed_members_preserve_plan_windows_and_finite_streams(family, axis, precision):
    from _helpers import ExecutionProfile, WindowOptions
    from _helpers import chain_problem
    from test_cuda_window_stream import _consume, _unchanged

    matrix, probabilities, rows = chain_problem()
    logical = np.array([[1, 0, 1, 0, 1]], np.uint8)
    labels = np.arange(len(matrix), dtype=np.int32)
    options = _mixed_plan_options(axis)
    profiles = [ExecutionProfile("cuda", options=dict(
        chunk_shots=3, use_cuda_graph=optimized, stream_chunks=optimized)) for optimized in (False, True)]
    full = None
    retained = []
    for width in (None, 3, 4):
        plan = owner_plan(family, precision=precision, options=options,
                            window=None if width is None else WindowOptions(width, chunk_shots=3))
        reference, candidate = [plan.compile(matrix, channel_probs=probabilities,
            logical_observables=logical, detector_rounds=None if width is None else labels,
            execution=profile) for profile in profiles]
        for a, b in zip(_assert_member_numerics(reference, options),
                        _assert_member_numerics(candidate, options), strict=True):
            assert a.inference_record == b.inference_record
        expected, valid = reference.batch_decode_correction(rows, details=True)
        valid = valid.converged
        actual, actual_valid = candidate.batch_decode_correction(rows, details=True)
        actual_valid = actual_valid.converged
        assert actual.dtype == np.uint8 and actual_valid.dtype == np.bool_
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual_valid, valid)
        np.testing.assert_array_equal(valid, np.all(expected @ matrix.T % 2 == rows, axis=1))
        if width is None:
            full = expected.copy()
        elif width == len(matrix):
            np.testing.assert_array_equal(actual, full)
        observed, observed_valid = candidate.batch_decode(rows, details=True)
        observed_valid = observed_valid.converged
        np.testing.assert_array_equal(observed, expected @ logical.T % 2)
        np.testing.assert_array_equal(observed_valid, valid)
        for method, expected_row in ((candidate.batch_decode_correction, expected[7]),
                                     (candidate.batch_decode, observed[7])):
            value, satisfied = row_and_flag(method, rows[7])
            assert value.dtype == np.uint8
            np.testing.assert_array_equal(value, expected_row)
            assert satisfied == valid[7]

        # Successive empty/single/tail batches retain their own output after reuse.
        for count in (0, 1, 5, 16, 2):
            values = rows_and_flags(candidate.batch_decode_correction(rows[:count], details=True))
            for value, wanted in zip(values, (expected[:count], valid[:count]), strict=True):
                np.testing.assert_array_equal(value, wanted)
                retained.append((value, value.copy()))
        if width is not None:
            with candidate.start_stream(3) as stream:
                physical, projected, status, arrays = _consume(
                    stream, candidate._decoder.plan, labels, rows[:3], matrix, logical)
            np.testing.assert_array_equal(physical, expected[:3])
            np.testing.assert_array_equal(projected, observed[:3])
            np.testing.assert_array_equal(status, valid[:3])
            retained.extend(arrays)
        # Different syndromes expose output reuse that identical prefixes hide.
        for value, wanted in zip(rows_and_flags(candidate.batch_decode_correction(rows[::-1].copy(), details=True)),
                                 (expected[::-1], valid[::-1]), strict=True):
            np.testing.assert_array_equal(value, wanted)
            assert all(not np.shares_memory(value, prior) for prior, _ in retained)
        _assert_member_numerics(candidate, options)
    del reference, candidate
    _unchanged(retained)


@pytest.mark.parametrize("repair", ["lsd", "osd"])
@pytest.mark.parametrize("axis", ["SerialHorizontalCheckwise", "SerialVerticalBitwise", "mixed"])
@pytest.mark.parametrize("precision", ["i8", "i16"])
def test_mixed_failure_aggregate_reaches_window_repair(repair, axis, precision):
    from _helpers import DecodingPlan, ExecutionProfile, RepairOptions, WindowOptions

    # Degree-one bits keep identical extrinsic priors on each disjoint check.
    # Its four equal hard decisions have even parity, so BP cannot satisfy a
    # nonzero target; exact repair can select one bit, on either schedule.
    matrix = np.zeros((4, 16), np.uint8)
    for check in range(4):
        matrix[check, 4 * check:4 * check + 4] = 1
    rows = np.array([[1, 1, 1, 1], [1, 1, 0, 0],
                     [0, 0, 1, 1], [0, 0, 0, 0]], np.uint8)
    options = _mixed_plan_options(axis)
    profile = ExecutionProfile("cuda", options=dict(chunk_shots=3, use_cuda_graph=True))
    # Each partial window retains three checks and twelve degree-one bits.
    for width in (None, 3, 4):
        window = None if width is None else WindowOptions(width, chunk_shots=3)
        owners = [DecodingPlan("vibe", precision=precision, options=options, window=window,
                               repair=method).compile(
            matrix, channel_probs=[.1] * 16, detector_rounds=None if width is None else range(4),
            execution=profile) for method in (None, RepairOptions(repair))]
        bare, repaired = owners
        for owner in owners:
            _assert_member_numerics(owner, options)
        bare_valid = bare.batch_decode(rows, details=True)[1].converged
        assert not np.any(bare_valid[:3])
        correction, valid = rows_and_flags(repaired.batch_decode(rows, details=True))
        assert np.all(valid)
        np.testing.assert_array_equal(correction @ matrix.T % 2, rows)
        if width is None:
            assert getattr(repaired._decoder, repair + "_invocations") > 0
        # Borrowed device calls do not publish inner host invocation counters;
        # the failed bare control and satisfying repaired output witness this path.


@pytest.mark.parametrize("family", ["ensemble_bp", "ensemble_bp_lsd", "ensemble_bp_osd"])
@pytest.mark.parametrize("axis,precision", [
    ("SerialHorizontalCheckwise", "i8"), ("SerialVerticalBitwise", "i16"), ("mixed", "i8"), ("mixed", "i16")])
@pytest.mark.parametrize("width", [None, 3, 4])
def test_member_numerics_survive_sinter_reconstruction(family, axis, precision, width):
    import json
    import pickle
    pytest.importorskip("sinter")
    stim = pytest.importorskip("stim")
    from _helpers import ExecutionProfile, WindowOptions, vibe_order
    from ldpc.dem import compile_dem
    from ldpc.sinter_decoder import SinterDecoder

    options = _mixed_plan_options(axis)
    plan = owner_plan(family, precision=precision, options=options,
                        window=None if width is None else WindowOptions(width, chunk_shots=3))
    profile = ExecutionProfile("cuda", options=dict(chunk_shots=3, use_cuda_graph=True))
    rounds = None if width is None else [0, 1, 2, 3]
    repair = {"ensemble_bp": None, "ensemble_bp_lsd": "lsd", "ensemble_bp_osd": "osd"}[family]
    window = {} if width is None else dict(window=width, detector_rounds=rounds, _window_chunk_shots=3)
    # Leave Sinter to supply its own complete-round default.
    sinter_options = vibe_order({k: v for k, v in options.items() if k != "member_cutoff"})
    adapter = SinterDecoder(ldpc.Vibe, method="full", backend="cuda", precision=precision, repair=repair,
                            chunk_shots=3, _use_cuda_graph=True, _max_batch_shots=3, **window, **sinter_options)
    restored = pickle.loads(pickle.dumps(adapter))
    assert restored.configuration() == adapter.configuration()
    configuration = restored.configuration()
    json.dumps(configuration, allow_nan=False)
    configuration["max_iterations"] = 16
    assert restored.configuration() == adapter.configuration()
    dem = temporal_dem()  # Includes probability>1/2 and a deterministic affine offset.
    # Extend only this fixture: partial windows need at least three checks to
    # regenerate three distinct horizontal members. Keep the original offsets.
    dem += stim.DetectorErrorModel("error(0.12) D2 D3\ndetector(0, 0, 3) D3")
    matrices = compile_dem(dem)
    direct = plan.compile(matrices.check_matrix, channel_probs=matrices.channel_probs,
        logical_observables=matrices.logical_observables, detector_rounds=rounds, execution=profile)
    _assert_member_numerics(direct, options)
    worker = restored.compile_decoder_for_dem(dem=dem)
    _assert_member_numerics(worker._decoder, options)
    targets = np.array([[value >> bit & 1 for bit in range(4)] for value in range(16)], np.uint8)
    for rows in (targets, targets[[7, 1]], targets[:0], targets[:1]):
        expected, proof = direct.batch_decode(rows ^ matrices.detector_offset, details=True)
        proof = proof.converged
        assert proof.dtype == np.bool_
        expected ^= matrices.logical_offset
        padded = np.full((len(rows), 3), 255, np.uint8)
        padded[:, :1] = np.packbits(rows, axis=1, bitorder="little")
        packed = padded[:, :1]
        packed.flags.writeable = False
        original = padded.copy()
        actual = worker.decode_shots_bit_packed(bit_packed_detection_event_data=packed)
        assert actual.dtype == np.uint8
        np.testing.assert_array_equal(actual, np.packbits(expected, axis=1, bitorder="little"))
        np.testing.assert_array_equal(padded, original)


@pytest.mark.parametrize('family', ['EnsembleBpDecoder','EnsembleBpLsdDecoder','EnsembleBpOsdDecoder'])
def test_native_vertical_window_publication_and_replay(family):
    matrix=np.zeros((4,16),np.uint8)
    for row in range(4): matrix[row,4*row:4*row+4]=1
    common=dict(precision='f32',channel_probs=[.2]*16,schedule='SerialVerticalBitwise',
                max_iterations=3,ensemble_size=4,correction_limit=2,layered=True,seed=69,
                member_cutoff='complete_round')
    ctor=decoder_named(family)
    reference=ctor(matrix,backend='scalar',**common)
    candidate=ctor(matrix,backend='cuda',chunk_shots=3,use_cuda_graph=True,stream_chunks=True,**common)
    fields=candidate.execution_record(7)['fields']
    for chunk in ('head','tail'):
        assert fields[chunk+'.member_kernel']=='native-f32-vertical-window'
    rows=np.array([[1,1,1,1],[0,0,0,0],[1,0,1,0],[0,1,0,1],
                   [1,1,0,0],[0,0,1,1],[1,1,1,1]],np.uint8)
    for targets in (rows,rows[:1],rows[:0],rows,rows[1:2]):
        expected, details = reference.batch_decode(targets, details=True)
        actual,actual_details=candidate.batch_decode(targets,details=True)
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(actual_details.iterations, details.iterations)
        if family!='EnsembleBpDecoder':
            np.testing.assert_array_equal(actual@matrix.T%2,targets)
    np.testing.assert_array_equal(candidate.decode(rows[0]),reference.decode(rows[0]))
    assert candidate.graph_launches > 0


def _device_attribute(attribute):
    """cudaDeviceGetAttribute on device 0 through the runtime the extension loaded."""
    import ctypes
    runtime = ctypes.CDLL("libcudart.so.13")
    value = ctypes.c_int(0)
    assert runtime.cudaDeviceGetAttribute(ctypes.byref(value), attribute, 0) == 0
    return value.value


@pytest.mark.parametrize("distance", [5, 7, 9])
def test_secs_vertical_window_refill_register_cap(distance):
    """A SECS-row vertical-window K = 1 refill runs its 128-register entry
    exactly where the uncapped twin, at the launch width, holds at most half
    the launch's refill groups: 2 x resident x multiprocessors <= groups. The
    record carries the twin's residency the launch priced
    (secs_uncapped_resident) and the groups (blocks, the batch holding more
    member tasks than groups); the multiprocessors come from the device. The
    test checks the rule on every listed shape, whichever side of the threshold
    a GPU lands on. ('combined', Secs) keeps the SECS state and the same rule; first_two
    prices nothing and records no cap."""
    from ldpc.dem import compile_dem
    m = compile_dem(packaged_circuit(f"superdense_uniform_d{distance}_p1e-3").detector_error_model())
    shots, members = 1024, 16
    for aggregate in ("both", "combined", "first_two"):
        decoder = EnsembleBpLsdDecoder(
            m.check_matrix, backend="cuda", channel_probs=m.channel_probs, ensemble_size=members, seed=69,
            axes=[ensemble_native.SerialEnsembleAxis.VerticalBits], correction_limit=1, max_iterations=5,
            chunk_shots=2048, failure_aggregate=aggregate, member_cutoff="complete_round")
        fields = decoder.execution_record(shots, True)["fields"]
        assert (fields["head.route"], fields["head.member_kernel"]) == (
            "member-refill", "native-f32-vertical-window"), fields
        cap = fields.get("head.member_register_cap")
        if aggregate == "first_two":
            assert cap is None and "head.secs_uncapped_resident" not in fields, fields
            continue
        resident, groups = int(fields["head.secs_uncapped_resident"]), int(fields["head.blocks"])
        assert resident >= 1 and groups < shots * members, fields
        rule = 2 * resident * _device_attribute(16) <= groups  # cudaDevAttrMultiProcessorCount
        assert cap == ("128" if rule else None), (distance, resident, groups, fields)


def test_failure_aggregate_reads_back_and_follows_the_cpu_twin():
    from _helpers import layered_pcm
    pcm = layered_pcm()
    llrs = [2.9] * pcm.shape[1]
    common = dict(channel_llrs=llrs, correction_limit=8, max_iterations=1, failure_aggregate="combined")
    cpu = EnsembleBpDecoder(pcm, ensemble_size=8, seed=24301, **common)
    device = EnsembleBpDecoder(pcm, backend="cuda", members=list(cpu.members),
                               chunk_shots=64, collect_posteriors=True, **common)
    assert device.failure_aggregate == "combined"
    fields = device.inference_record["fields"]
    assert fields["failure_aggregate"] == "combined_secs"
    assert fields["failure_members"] == "configured:secs"
    default = EnsembleBpDecoder(pcm, backend="cuda", members=list(cpu.members),
                                channel_llrs=llrs, max_iterations=1)
    # The default is 'both'; a bare ensemble runs first_two, so its record is unchanged.
    assert default.failure_aggregate == "both"
    assert "failure_aggregate" not in default.inference_record["fields"]
    rows = all_syndromes(6)[1:]
    device.batch_decode(rows)
    posteriors = np.asarray(device.batch_posteriors).reshape(len(rows), -1)
    failed = 0
    for shot, row in enumerate(rows):
        cpu.decode(row.tolist())
        if cpu.converged:
            continue
        np.testing.assert_allclose(posteriors[shot], np.asarray(cpu.last_aggregate_llrs),
                                   rtol=1e-5, atol=1e-6)
        failed += 1
    assert failed > 0


_CODE_MEMBERS = 8


def _code_problem(shots=96, uniform=True):
    """A code of column weight four, its priors, and syndromes that none of eight members proves in one round."""
    rng = np.random.default_rng(5)
    checks, bits, rate = 16, 32, 0.08
    pcm = np.zeros((checks, bits), dtype=np.uint8)
    for bit in range(bits):
        pcm[rng.choice(checks, size=4, replace=False), bit] = 1
    probabilities = (np.full(bits, rate) if uniform else rng.uniform(0.01, 0.15, bits)).astype(np.float32)
    bare = EnsembleBpDecoder(pcm, channel_probs=probabilities, ensemble_size=_CODE_MEMBERS,
                             correction_limit=_CODE_MEMBERS, max_iterations=1, seed=24301)
    syndromes = []
    while len(syndromes) < shots:
        syndrome = syndrome_for((rng.random(bits) < 2 * rate).astype(np.uint8), pcm).tolist()
        if any(syndrome):
            bare.decode(syndrome)
            if bare.last_selected_member == -1:
                syndromes.append(syndrome)
    return pcm, probabilities, syndromes


@pytest.mark.parametrize("arithmetic", ["Integer", "Double"])
def test_both_on_cuda_ranks_by_prior_cost(arithmetic):
    """At a non-uniform prior the CUDA pick among the four rows follows the
    prior cost under either score arithmetic: it publishes the scalar CPU
    oracle's corrections on the same members, and the pick moves shots off the
    first-two solve."""
    pcm, probabilities, syndromes = _code_problem(uniform=False)
    batch = np.asarray(syndromes, dtype=np.uint8)
    members = list(EnsembleBpDecoder(pcm, channel_probs=probabilities, ensemble_size=_CODE_MEMBERS, seed=24301,
                                     max_iterations=1).members)
    common = dict(channel_probs=probabilities, members=members, correction_limit=_CODE_MEMBERS,
                  max_iterations=1, llr_history="round_minimum",
                  _score_arithmetic=getattr(ensemble_native.SerialEnsembleScoreArithmetic, arithmetic))
    cpu = np.asarray(EnsembleBpLsdDecoder(pcm, backend="scalar", **common).batch_decode(batch), dtype=np.uint8)
    gpu = np.asarray(EnsembleBpLsdDecoder(pcm, backend="cuda", **common).batch_decode(batch), dtype=np.uint8)
    np.testing.assert_array_equal(gpu, cpu)
    first_two = np.asarray(EnsembleBpLsdDecoder(pcm, backend="cuda", failure_aggregate="first_two", **common)
                           .batch_decode(batch), dtype=np.uint8)
    assert (gpu != first_two).any(axis=1).any(), "the corpus never moves a shot off the first-two solve"


@pytest.mark.parametrize("members", [4, 16])
def test_secs_on_the_cuda_routes(members, cuda):  # noqa: F811 (imported fixture)
    """'both' solves a failed shot's distinct rows (up to four) and publishes
    the same rows and solve counts on graphs, streamed multi-chunk calls, warm
    calls, the logical projection and the device-resident entry, as the plain
    route does; a multi-chunk call queues each failed shot's four rows on the
    planned gathered queue."""
    pcm, probabilities, syndromes = _code_problem(shots=48)
    observables = np.random.default_rng(9).integers(0, 2, size=(3, pcm.shape[1]), dtype=np.uint8)
    common = dict(backend="cuda", channel_probs=probabilities, ensemble_size=members,
                  correction_limit=members, max_iterations=4, failure_aggregate="both",
                  logical_observables=observables)
    plain = EnsembleBpLsdDecoder(pcm, chunk_shots=64, use_cuda_graph=False, **common)
    routed = EnsembleBpLsdDecoder(pcm, chunk_shots=16, use_cuda_graph=True,
                                  stream_chunks=True, **common)
    assert plain.failure_aggregate == "both" and plain.explain()["failure_aggregation_policy"] == "best_of_four"
    fields = routed.inference_record["fields"]
    assert fields["failure_aggregate"] == "best_of_four"
    assert fields["failure_members"] == "configured:0,1|secs|0,1-final|all-final"
    assert routed.execution_record(48)["fields"]["host_repair_accumulation"] == "1"
    batch = np.asarray(syndromes, dtype=np.uint8)
    routed.warm(3)
    for shots in (3, 48):
        rows = batch[:shots]
        expected = plain.batch_decode_correction(rows)
        failed = int((np.asarray(plain.batch_converged) == 0).sum())
        solves = plain.lsd_invocations
        assert failed > 0 and failed < solves <= 4 * failed
        np.testing.assert_array_equal(routed.batch_decode_correction(rows), expected)
        assert routed.lsd_invocations == solves
        satisfied = np.asarray(routed.batch_satisfied).astype(bool)
        np.testing.assert_array_equal(
            (expected[satisfied].astype(np.int64) @ pcm.T.astype(np.int64)) % 2, rows[satisfied])
        np.testing.assert_array_equal(
            routed.batch_decode(rows),
            (expected.astype(np.int64) @ observables.T.astype(np.int64)) % 2)
    source = DeviceArray(cuda, batch[:16])
    out = DeviceArray(cuda, np.zeros((16, pcm.shape[1]), dtype=np.uint8))
    routed.batch_decode_device_into(source, out)
    np.testing.assert_array_equal(out.get(), plain.batch_decode_correction(batch[:16]))


@pytest.mark.parametrize("history", ["final", "round_minimum"])
@pytest.mark.parametrize("aggregate,rows", [("both", 4), ("combined", 1)])
def test_secs_on_cuda_equals_the_cpu_twin(aggregate, rows, history):
    """On the code fixture the CUDA pipeline publishes the scalar CPU oracle's
    corrections (the four rows and the pick agree under 'both', the final
    first-two and all-member rows over final posteriors under either history;
    the SECS row alone under 'combined') and counts the same solves: a row equal
    to an earlier one is not solved again, so 'final' solves at most three."""
    if aggregate == "combined" and history == "round_minimum":
        pytest.skip("'combined' builds no first-two row for round-minimum planes")
    pcm, probabilities, syndromes = _code_problem(shots=64)
    members = list(EnsembleBpDecoder(pcm, channel_probs=probabilities, ensemble_size=_CODE_MEMBERS, seed=3,
                                     max_iterations=4).members)
    common = dict(channel_probs=probabilities, members=members, correction_limit=_CODE_MEMBERS, max_iterations=4,
                  failure_aggregate=aggregate, llr_history=history)
    batch = np.asarray(syndromes, dtype=np.uint8)
    cpu_decoder = EnsembleBpLsdDecoder(pcm, backend="scalar", **common)
    gpu_decoder = EnsembleBpLsdDecoder(pcm, backend="cuda", **common)
    assert cpu_decoder.llr_history == gpu_decoder.llr_history
    cpu = np.asarray(cpu_decoder.batch_decode(batch))
    np.testing.assert_array_equal(np.asarray(gpu_decoder.batch_decode(batch)), cpu)
    failed = int((np.asarray(gpu_decoder.batch_converged) == 0).sum())
    solves = gpu_decoder.lsd_invocations
    assert failed > 0 and solves == cpu_decoder.lsd_invocations
    most = 1 if rows == 1 else 3 if history == "final" else 4
    assert (solves == failed) if rows == 1 else (failed < solves <= most * failed)
    assert gpu_decoder.explain()["failure_aggregation_policy"] == cpu_decoder.explain()["failure_aggregation_policy"]


@pytest.mark.parametrize("precision", ["i16", "i8"])
@pytest.mark.parametrize("axis", ["SerialHorizontalCheckwise", "SerialVerticalBitwise"])
def test_secs_integer_formats_satisfy_and_project(precision, axis):
    """Integer members take their terms from their codes: the repaired rows
    satisfy the syndrome, logical output is their projection, and a batch
    equals its shots decoded one at a time."""
    pcm, probabilities, syndromes = _code_problem(shots=48)
    observables = np.random.default_rng(4).integers(0, 2, size=(2, pcm.shape[1]), dtype=np.uint8)
    common = dict(backend="cuda", precision=precision, channel_probs=probabilities, ensemble_size=8,
                  correction_limit=8, max_iterations=4, failure_aggregate="both", schedule=axis)
    decoder = EnsembleBpLsdDecoder(pcm, **common)
    batch = np.asarray(syndromes, dtype=np.uint8)
    rows = np.asarray(decoder.batch_decode(batch))
    failed = int((np.asarray(decoder.batch_converged) == 0).sum())
    assert failed > 0 and failed < decoder.lsd_invocations <= 4 * failed
    satisfied = np.asarray(decoder.batch_satisfied).astype(bool)
    assert satisfied.any()
    np.testing.assert_array_equal((rows[satisfied].astype(np.int64) @ pcm.T) % 2, batch[satisfied])
    for shot in range(6):
        np.testing.assert_array_equal(np.asarray(decoder.decode(batch[shot])), rows[shot])
    logical = EnsembleBpLsdDecoder(pcm, logical_observables=observables, **common)
    np.testing.assert_array_equal(np.asarray(logical.batch_decode(batch)),
                                  (rows.astype(np.int64) @ observables.T.astype(np.int64)) % 2)


@pytest.mark.parametrize("precision,fraction", [("i16", 6), ("i8", 2)])
def test_secs_integer_stores_cpu_equals_cuda(precision, fraction):
    """An integer store's SECS row takes its terms from its codes at its own scale
    on both backends: the CPU and CUDA corrections agree shot for shot."""
    pcm, probabilities, syndromes = _code_problem(shots=64)
    members = list(EnsembleBpDecoder(pcm, channel_probs=probabilities, ensemble_size=_CODE_MEMBERS, seed=3,
                                     max_iterations=4).members)
    common = dict(channel_probs=probabilities, members=members, correction_limit=_CODE_MEMBERS, max_iterations=4,
                  failure_aggregate="both", precision=precision, fractional_bits=fraction)
    batch = np.asarray(syndromes, dtype=np.uint8)
    cpu_kw = dict(_simd_mode=ensemble_native.SerialEnsembleSimdMode.Force) if precision == "i16" else {}
    try:
        cpu_decoder = EnsembleBpLsdDecoder(pcm, **common, **cpu_kw)
    except RuntimeError as error:
        if not is_unavailable_isa_refusal(str(error)):
            raise
        pytest.skip(f"no forced int16 cross-shot route on this host: {error}")
    cpu = np.asarray(cpu_decoder.batch_decode(batch))
    gpu = EnsembleBpLsdDecoder(pcm, backend="cuda", **common)
    assert cpu_decoder.llr_history == gpu.llr_history == "round_minimum"
    assert cpu_decoder.explain()["failure_aggregation_policy"] == gpu.explain()["failure_aggregation_policy"] == "best_of_four"
    np.testing.assert_array_equal(np.asarray(gpu.batch_decode(batch)), cpu)


def test_secs_reduces_to_first_two_on_cuda():
    """Without a multi-row repair (no repair, or two members) ('both', Secs) is 'first_two' byte for byte, with one solve, and reads
    back the resolved policy (the explicit gathered queue: the native suite)."""
    pcm, probabilities, syndromes = _code_problem(shots=32)
    batch = np.asarray(syndromes, dtype=np.uint8)
    common = dict(backend="cuda", channel_probs=probabilities, max_iterations=1, seed=24301)
    for family, members, options in (("EnsembleBpDecoder", _CODE_MEMBERS, dict(collect_posteriors=True)),
                                     ("EnsembleBpLsdDecoder", 2, {})):
        ctor = decoder_named(family)
        reference = ctor(pcm, ensemble_size=members, correction_limit=members, failure_aggregate="first_two",
                         **common, **options)
        secs = ctor(pcm, ensemble_size=members, correction_limit=members, failure_aggregate="both",
                    **common, **options)
        assert secs.failure_aggregate == "both"
        assert secs.explain()["failure_aggregation_policy"] == "first_two_normalised"
        assert "failure_aggregate" not in secs.inference_record["fields"]
        np.testing.assert_array_equal(secs.batch_decode(batch), reference.batch_decode(batch))
        if family == "EnsembleBpDecoder":
            np.testing.assert_array_equal(np.asarray(secs.batch_posteriors),
                                          np.asarray(reference.batch_posteriors))
        else:
            counter = "lsd_invocations" if "Lsd" in family else "osd_invocations"
            assert getattr(secs, counter) == getattr(reference, counter)


EVERY_LAYER = ensemble_native.SerialEnsembleConvergenceCheck.EveryLayer


def test_ensemble_policies_read_back_and_refuse_by_name():
    default = make("EnsembleBpDecoder")
    assert default.convergence_check == ensemble_native.SerialEnsembleConvergenceCheck.RoundBoundary
    layer = make("EnsembleBpOsdDecoder", convergence_check=EVERY_LAYER)
    assert layer.convergence_check == layer.explain()["convergence_check"] == EVERY_LAYER
    for options, message in (
            (dict(convergence_check=EVERY_LAYER, precision="i16"), "EveryLayer runs on the parallel member loop"),):
        with pytest.raises(ValueError, match=message):
            make("EnsembleBpDecoder", **options)


@pytest.mark.parametrize("key", ("member_growth", "first_stage_iterations"))
@pytest.mark.parametrize("name", ("BpDecoder", "EnsembleBpDecoder", "EnsembleBpLsdDecoder"))
def test_the_growth_keys_are_unknown_keywords(key, name):
    for value in ("all", "cascade", "doubling", 0, 2):
        with pytest.raises(ValueError, match=f"^unsupported CUDA option: \\{{'{key}': "):
            make(name, **{key: value})


@pytest.mark.parametrize("family", ("EnsembleBpDecoder", "EnsembleBpLsdDecoder"))
def test_ensemble_policies_decode_deterministically_and_consistently(family):
    # Accuracy-equivalent routes: the same input gives the same output, every
    # correction a repair publishes (and every converged one) satisfies its
    # syndrome, and the logical output is the projection of the physical one.
    rng = np.random.default_rng(9127)
    rows = rng.integers(0, 2, (2048, 3), dtype=np.uint8)
    axis = ensemble_native.SerialEnsembleAxis.HorizontalChecks
    members = [ensemble_native.SerialEnsembleMember(axis, rng.permutation(3).tolist()) for _ in range(8)]
    # Determinism is the complete-round cutoff's, named.
    decoder = make(family, members=members, chunk_shots=2048, convergence_check=EVERY_LAYER,
                   member_cutoff="complete_round")
    first, first_details = decoder.batch_decode_correction(rows, details=True)
    fields = {name: np.array(getattr(decoder, name), copy=True)
              for name in ("iter", "batch_converged", "batch_selected_members")}
    second, second_details = decoder.batch_decode_correction(rows, details=True)
    np.testing.assert_array_equal(second, first)
    np.testing.assert_array_equal(second_details.iterations, first_details.iterations)
    for name, expected in fields.items():
        np.testing.assert_array_equal(getattr(decoder, name), expected)
    corrections = first
    satisfied = ((corrections.astype(np.int64) @ H.T) % 2 == rows).all(axis=1)
    if family == "EnsembleBpLsdDecoder":
        assert satisfied.all()
    else:
        assert satisfied[fields["batch_converged"].astype(bool)].all()
    np.testing.assert_array_equal(decoder.batch_decode(rows), corrections.astype(np.int64) @ L.T % 2)


HORIZONTAL, VERTICAL = ensemble_native.SerialEnsembleAxis.HorizontalChecks, ensemble_native.SerialEnsembleAxis.VerticalBits


def test_complete_round_payload_of_a_mixed_cohort_is_deterministic_and_consistent():
    # The canonical rule on one mixed-axis cell: the same call publishes the same
    # bytes, every repaired correction satisfies its syndrome, and the logical
    # output is the projection of the physical one.
    rows = np.random.default_rng(4127).integers(0, 2, (64, 3), dtype=np.uint8)
    orders = {HORIZONTAL: [0, 1, 2], VERTICAL: [0, 1, 2, 3, 4]}
    members = [ensemble_native.SerialEnsembleMember(axis, orders[axis][::-1] if i % 2 else orders[axis])
               for i, axis in enumerate((HORIZONTAL, VERTICAL, HORIZONTAL, VERTICAL))]
    decoder = make("EnsembleBpLsdDecoder", members=members, correction_limit=1,
                   member_cutoff="complete_round", collect_posteriors=True)
    first = decoder.batch_decode_correction(rows)
    posteriors = np.array(decoder.batch_posteriors, copy=True)
    np.testing.assert_array_equal(decoder.batch_decode_correction(rows), first)
    np.testing.assert_array_equal(decoder.batch_posteriors, posteriors)
    assert ((first.astype(np.int64) @ H.T) % 2 == rows).all()
    np.testing.assert_array_equal(decoder.batch_decode(rows), first.astype(np.int64) @ L.T % 2)


# ----------------------------------------------------------------------------
# ``member_cutoff`` on the CUDA ensembles
# ----------------------------------------------------------------------------


FAMILIES = ("EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder")


@pytest.mark.parametrize("family", FAMILIES)
def test_member_cutoff_defaults_to_complete_round_and_names_arrival(family):
    default = make(family)
    assert default.member_cutoff == default.explain()['member_cutoff'] == "complete_round"
    named = make(family, member_cutoff="complete_round")
    assert named.member_cutoff == named.explain()['member_cutoff'] == "complete_round"
    arrival = make(family, member_cutoff="arrival")
    assert arrival.member_cutoff == arrival.explain()['member_cutoff'] == "arrival"
    # One member runs the direct owner and ignores it.
    member = ensemble_native.SerialEnsembleMember(ensemble_native.SerialEnsembleAxis.HorizontalChecks, [0, 1, 2])
    one = make(family, members=[member], correction_limit=1, member_cutoff="arrival")
    assert one.member_cutoff == "arrival"


def test_equal_calls_give_equal_rows_at_the_default():
    """26,000 different shots of one matrix, decoded three times by one decoder and once by a second one: corrections,
    predictions and flags agree at the defaults of ``Vibe``."""
    rng = np.random.default_rng(20261222)
    columns = np.array([rng.choice(24, 3, replace=False) for _ in range(60)])
    matrix, observables = np.zeros((24, 60), np.uint8), (rng.random((2, 60)) < .3).astype(np.uint8)
    matrix[columns, np.arange(60)[:, None]] = 1
    errors = np.unique((rng.random((40_000, 60)) < .06).astype(np.uint8), axis=0)
    shots = np.unique(errors @ matrix.T % 2, axis=0)
    shots = shots[rng.permutation(len(shots))[:26_000]]
    assert len(shots) == 26_000
    owners = [ldpc.Vibe(matrix, channel_probs=.06, logical_observables=observables, backend="cuda") for _ in range(2)]
    assert all(owner.member_cutoff == "complete_round" and owner.ensemble_size == 2 for owner in owners)
    calls = [(*owner.batch_decode_correction(shots, details=True), owner.batch_decode(shots))
             for owner in (owners[0], owners[0], owners[0], owners[1])]
    for rows, details, predicted in calls:
        np.testing.assert_array_equal(rows, calls[0][0])
        np.testing.assert_array_equal(details.converged, calls[0][1].converged)
        np.testing.assert_array_equal(predicted, calls[0][2])


def test_member_cutoff_refuses_by_name():
    with pytest.raises(ValueError, match="member_cutoff must be complete_round or arrival"):
        make("EnsembleBpDecoder", member_cutoff="first")
    with pytest.raises((TypeError, ValueError), match="member_cutoff"):
        make("BpDecoder", member_cutoff="arrival")
    for family in FAMILIES:
        # The CPU admits arrival on every executor; ShotParallel admits by (round, member id).
        serial = decoder_named(family)(H, backend="scalar", channel_probs=[.1, .2, .05, .3, .15],
                                       max_iterations=3, member_cutoff="arrival",
                                       _execution_policy=ensemble_native.SerialEnsembleExecutionPolicy.ShotParallel)
        assert serial.member_cutoff == "arrival"
