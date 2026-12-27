"""Opt-in colour balancing retains valid plans and CPU/CUDA schedule parity."""
import numpy as np
import pytest

import ldpc
from ldpc import _core
from ldpc.utils import colouring
from _helpers import builder_named, decoder_named, ensemble_native, EnsembleBpDecoder, owner_plan

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"],
    reason="optional CUDA build disabled")


def layer_groups(pcm, *, axis="horizontal", balance="none"):
    """The shared colouring as lists, from any matrix the decoders accept."""
    return [list(group) for group in colouring(pcm, axis=axis, balance=balance)]


@pytest.mark.parametrize("name", (
    "BpDecoder", "BpOsdDecoder", "BpLsdDecoder",
    "EnsembleBpDecoder", "EnsembleBpOsdDecoder", "EnsembleBpLsdDecoder",
))
@pytest.mark.parametrize("precision", ("f32", "f64", "i8", "i16"))
def test_cuda_default_layering_matches_explicit_true(name, precision):
    from _helpers import ExecutionProfile

    matrix = np.ones((3, 4), np.uint8)
    logical = np.array([[1, 0, 1, 0]], np.uint8)
    rows = np.array([[0, 0, 0], [1, 1, 1], [1, 1, 1], [0, 0, 0], [1, 1, 1]], np.uint8)
    ensemble = name.startswith("Ensemble")
    repair = "osd" if "Osd" in name else "lsd" if "Lsd" in name else None
    kind = {
        "BpDecoder": "bp", "BpOsdDecoder": "bp_osd", "BpLsdDecoder": "bp_lsd",
        "EnsembleBpDecoder": "ensemble_bp", "EnsembleBpOsdDecoder": "ensemble_bp_osd",
        "EnsembleBpLsdDecoder": "ensemble_bp_lsd",
    }[name]
    h, v = ensemble_native.SerialEnsembleAxis.HorizontalChecks, ensemble_native.SerialEnsembleAxis.VerticalBits
    row = next(row for row in _core._decoder_specs() if row["central_name"] == name
               and row["dtype"] == ("f64" if precision == "f64" else "f32"))
    for vertical in (False, True):
        options = dict(channel_llrs=[1., 2., 3., 4.], max_iterations=3,
                       logical_observables=logical,
                       chunk_shots=3, use_cuda_graph=True, collect_posteriors=True)
        if repair:
            # A positive target remains BP-unsatisfied after this small update;
            # compare the actual repair handoff under inferred/explicit layers.
            options.update(channel_llrs=[1.] * 4, max_iterations=1, min_sum_normalization=.125)
        if ensemble:
            # first_two: the comparison counts one solve a failed shot.
            options.update(ensemble_size=4, seed=69, axes=[v, h, h, v] if vertical else [h, v, v, h],
                           channel_llrs=[1.] * 4, max_iterations=1, min_sum_normalization=.125,
                           failure_aggregate="first_two")
        elif vertical:
            options["schedule"] = ldpc.BpSchedule.SerialVerticalBitwise
        if precision in ("i8", "i16"):
            options["fractional_bits"] = 2 if precision == "i8" else 6
        for native in (False, True):
            if native:
                constructor = getattr(_core, row["cuda_bound_name"])
                resolved = dict(options)
                if precision in ("i8", "i16"):
                    resolved["message_bits"] = int(precision[1:])
            else:
                constructor = builder_named(name)
                resolved = dict(options, backend="cuda", precision=precision)
            read = (lambda owner: owner._resolved_configuration) if native else (lambda owner: owner.explain())
            inferred = constructor(matrix, **resolved)
            explicit = constructor(matrix, layered=True, **resolved)
            off_options = dict(resolved)
            if not ensemble and not vertical and precision in ("i8", "i16"):
                flooding = constructor(matrix, layered=False,
                    schedule=ldpc.BpSchedule.SingleScanFlooding, **resolved)
                assert read(flooding)["schedule"] == ldpc.BpSchedule.SingleScanFlooding
                assert read(flooding)["sticky_posterior"] is False
            off = constructor(matrix, layered=False, **off_options)
            assert read(inferred)["layered"] is True
            assert read(explicit)["layered"] is True
            assert read(off)["layered"] is False
            if not ensemble and not vertical:
                assert read(off)["schedule"] == ldpc.BpSchedule.SerialHorizontalCheckwise
            assert read(inferred)["schedule"] == (
                ldpc.BpSchedule.SerialHorizontalCheckwise if ensemble or not vertical
                else ldpc.BpSchedule.SerialVerticalBitwise)
            if ensemble:
                assert [(m.axis, list(m.order)) for m in inferred.members] == [
                    (m.axis, list(m.order)) for m in explicit.members]
            frozen_options = {key: value for key, value in off_options.items()
                              if key in ("max_iterations", "min_sum_normalization", "schedule",
                                         "ensemble_size", "seed", "axes", "fractional_bits")}
            profile = ExecutionProfile("cuda",
                                       options=dict(chunk_shots=3, use_cuda_graph=True, collect_posteriors=True))
            saved, omitted = (owner_plan(kind, precision=precision, options=named).compile(
                matrix, channel_llrs=options["channel_llrs"], logical_observables=logical, execution=profile)
                for named in ({**frozen_options, "layered": False}, frozen_options))
            # A plan's omitted order is the class's.
            assert omitted._plan.options["layered"] is True
            np.testing.assert_array_equal(omitted.batch_decode_correction(rows), inferred.batch_decode_correction(rows))
            off_corrections = off.batch_decode_correction(rows)
            saved_corrections, saved_proof = saved.batch_decode_correction(rows, details=True)
            saved_proof = saved_proof.converged
            np.testing.assert_array_equal(off_corrections, saved_corrections)
            np.testing.assert_array_equal(off.batch_satisfied, saved_proof)
            for targets in (rows, rows[::-1].copy(), rows[:1]):
                for method in ("batch_decode_correction", "batch_decode"):
                    actual, actual_details = getattr(inferred, method)(targets, details=True)
                    other, other_details = getattr(explicit, method)(targets, details=True)
                    np.testing.assert_array_equal(actual, other)
                    np.testing.assert_array_equal(actual_details.iterations, other_details.iterations)
                    if method == "batch_decode_correction":
                        np.testing.assert_array_equal(inferred.batch_satisfied,
                            np.all(actual @ matrix.T % 2 == targets, axis=1))
                        if repair and np.any(targets):
                            failed = np.count_nonzero(inferred.batch_converged == 0)
                            assert failed > 0
                            assert getattr(inferred, f"{repair}_invocations") == failed
                            assert getattr(explicit, f"{repair}_invocations") == failed
                            assert np.all(inferred.batch_satisfied)
                            assert np.all(explicit.batch_satisfied)
                    for field in ("batch_posteriors", "batch_converged", "batch_satisfied", "batch_selected_members"):
                        np.testing.assert_array_equal(getattr(inferred, field), getattr(explicit, field))


@pytest.mark.parametrize("axis", ("horizontal", "vertical"))
@pytest.mark.parametrize("balance", ("nodes", "degree"))
@pytest.mark.parametrize("precision", ("f32", "f64", "i16", "i8"))
@pytest.mark.parametrize("graphs", (False, True))
def test_balanced_member_payload_matches_cpu_across_graph_shapes(axis, balance, precision, graphs):
    rng = np.random.default_rng(947)
    h = (rng.random((9, 23)) < .28).astype(np.uint8)
    logical = (rng.random((3, 23)) < .3).astype(np.uint8)
    targets = rng.integers(0, 2, (11, 9), dtype=np.uint8)
    groups = layer_groups(h, axis=axis, balance=balance)
    native_axis = (ensemble_native.SerialEnsembleAxis.HorizontalChecks if axis == "horizontal"
                   else ensemble_native.SerialEnsembleAxis.VerticalBits)
    members, _ = ensemble_native.generate_layered_members(h, ensemble_size=4, seed=69,
                                               axis=native_axis, layers=groups)
    options = dict(channel_probs=rng.uniform(.03, .4, 23), members=members,
                   max_iterations=4, correction_limit=1, member_cutoff="complete_round", precision=precision,
                   logical_observables=logical)
    if precision in ("i8", "i16"):
        options["fractional_bits"] = 1 if precision == "i8" else 6
    # The maintained int16 message-store oracle has a vector CPU form only.
    cpu = EnsembleBpDecoder(h, backend="auto" if precision == "i16" else "scalar", **options)
    gpu = EnsembleBpDecoder(h, backend="cuda", use_cuda_graph=graphs,
        chunk_shots=3, collect_posteriors=False, **options)
    for shots in (targets, targets[:1], targets[:0], targets[3:8], targets):
        expected, details = cpu.batch_decode_correction(shots, details=True)
        actual, gpu_details = gpu.batch_decode_correction(shots, details=True)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(gpu_details.iterations, details.iterations)
        predicted, logical_details = gpu.batch_decode(shots, details=True)
        np.testing.assert_array_equal(predicted, (expected @ logical.T) % 2)
        np.testing.assert_array_equal(logical_details.iterations, details.iterations)


@pytest.mark.parametrize("name", ("EnsembleBpDecoder", "EnsembleBpLsdDecoder"))
def test_inferred_layered_cohort_resolves_to_random_past_the_layer_orders(name):
    """A code with too few layer orders for the members keeps a decodable default.

    The repetition code below colours into L = 2 horizontal layers, so a layered
    cohort holds at most 2! = 2 members. An inferred layered default draws the
    random family past that (and reads it back); an explicit layered=True refuses
    by name; two members stay layered.
    """
    matrix = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], np.uint8)
    assert ensemble_native.layered_layer_count(
        matrix, axis=ensemble_native.SerialEnsembleAxis.HorizontalChecks) == 2
    cls = decoder_named(name)
    options = dict(channel_probs=[0.1] * 4, max_iterations=3, backend="cuda")
    pair = cls(matrix, ensemble_size=2, **options)
    assert pair.layered is True
    inferred = cls(matrix, ensemble_size=3, seed=5, **options)
    assert inferred.layered is False
    drawn = cls(matrix, ensemble_size=3, seed=5, layered=False, **options)
    assert [(m.axis, list(m.order)) for m in inferred.members] == [
        (m.axis, list(m.order)) for m in drawn.members]
    rows = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 0]], np.uint8)
    (inferred_rows, inferred_details), (drawn_rows, drawn_details) = (
        inferred.batch_decode(rows, details=True), drawn.batch_decode(rows, details=True))
    np.testing.assert_array_equal(inferred_rows, drawn_rows)
    np.testing.assert_array_equal(inferred_details.iterations, drawn_details.iterations)
    with pytest.raises(ValueError, match=r"L = 2 layers \(L! = 2\).*layered=False"):
        cls(matrix, ensemble_size=3, layered=True, **options)
    explicit = cls(matrix, members=drawn.members, **options)
    assert explicit.layered is False
    native = getattr(_core, next(row["cuda_bound_name"] for row in _core._decoder_specs()
                                 if row["central_name"] == name and row["dtype"] == "f32"))
    direct = native(matrix, channel_probs=[0.1] * 4, max_iterations=3, ensemble_size=3, seed=5)
    assert direct.layered is False


def test_a_large_cuda_cohort_decodes_through_the_member_loop():
    """Above 32 members the member loop is the one route."""
    rng = np.random.default_rng(128)
    matrix = (rng.random((12, 30)) < .25).astype(np.uint8)
    matrix[np.arange(12), rng.integers(0, 30, 12)] = 1
    rows = rng.integers(0, 2, (7, 12), dtype=np.uint8)
    for members in (33, 64, 128):
        decoder = EnsembleBpDecoder(matrix, backend="cuda", channel_probs=[0.05] * 30,
                                    max_iterations=4, ensemble_size=members, layered=False)
        assert decoder.ensemble_size == members
        corrections = decoder.batch_decode(rows)
        satisfied = np.all(corrections @ matrix.T % 2 == rows, axis=1)
        np.testing.assert_array_equal(decoder.batch_satisfied, satisfied)
        assert decoder.execution_record(7)["fields"]["head.route"] in {"independent-members", "member-refill"}
    with pytest.raises(ValueError, match=r"ensemble_size must be in \[1, 128\]"):
        EnsembleBpDecoder(matrix, backend="cuda", channel_probs=[0.05] * 30, max_iterations=4,
                          ensemble_size=129, layered=False)


# ----------------------------------------------------------------------------
# CUDA serial order construction preserves the CPU orders and layered policy
# ----------------------------------------------------------------------------


H = np.array([[1, 1, 0, 1, 0], [0, 1, 1, 0, 1], [1, 0, 1, 0, 0]], np.uint8)
S = np.array([[int(c) for c in f'{i:03b}'] for i in range(8)], np.uint8)
#: A permutation of each serial schedule's own units (checks, bits).
EXPLICIT = {'SerialHorizontalCheckwise': [2, 0, 1], 'SerialVerticalBitwise': [4, 2, 0, 3, 1]}
ORDERS = ['explicit', 'layered']


def order_options(order, schedule):
    return {'explicit': dict(layers=[[i] for i in EXPLICIT[schedule]]),
            'layered': dict(layered=True)}[order]


@pytest.mark.parametrize('schedule', ['SerialHorizontalCheckwise', 'SerialVerticalBitwise'])
@pytest.mark.parametrize('precision', ['f32', 'f64'])
@pytest.mark.parametrize('budget', [0, 1, 5])
@pytest.mark.parametrize('order', ORDERS)
def test_order_properties_and_decode_parity(schedule, precision, budget, order):
    options = dict(channel_llrs=[-.25, 1.5, .75, -.5, 2.], schedule=schedule,
                   precision=precision, max_iterations=budget, **order_options(order, schedule))
    cpu = ldpc.BpDecoder(H, backend='scalar', **options)
    gpu = ldpc.BpDecoder(H, backend='cuda', chunk_shots=3, collect_posteriors=True, **options)
    np.testing.assert_array_equal(gpu.serial_schedule_order, cpu.serial_schedule_order)
    a, details = cpu.batch_decode(S, details=True)
    b, gpu_details = gpu.batch_decode(S, details=True)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(details.iterations, gpu_details.iterations)
    for syndrome in S:
        np.testing.assert_array_equal(cpu.decode(syndrome), gpu.decode(syndrome))
        np.testing.assert_array_equal(cpu.log_prob_ratios, gpu.log_prob_ratios)
    # Configuration properties return copies, so edits cannot mutate the plan.
    saved = list(gpu.serial_schedule_order)
    exposed = gpu.serial_schedule_order
    exposed[0] = -1
    assert list(gpu.serial_schedule_order) == saved


@pytest.mark.parametrize('order', [[], [0, 0, 2], [0, 1, 2, 3, 5]])
def test_flooding_refuses_any_order(order):
    for backend in ('scalar', 'cuda'):
        decoder = ldpc.BpDecoder(H, backend=backend, channel_probs=[.1] * 5,
                                  schedule='SingleScanFlooding', max_iterations=1)
        assert decoder.serial_schedule_order is None
        with pytest.raises(ValueError, match='serial schedule|has none|layer'):
            ldpc.BpDecoder(H, backend=backend, channel_probs=[.1] * 5,
                           schedule='SingleScanFlooding', max_iterations=1, layers=[[i] for i in order])


VERTICAL = ensemble_native.SerialEnsembleAxis.VerticalBits


def test_cuda_single_vertical_path_iterations_the_cpu_single_path_order():
    options = dict(channel_llrs=[-.25, 1.5, .75, -.5, 2.], max_iterations=5)
    cpu = ldpc.BpDecoder(H, backend='scalar', schedule='SerialVerticalBitwise', layered=True, **options)
    gpu = ldpc.BpDecoder(H, backend='cuda', schedule='SerialVerticalBitwise', layered=True,
                          collect_posteriors=True, **options)
    member = EnsembleBpDecoder(H, backend='cuda', ensemble_size=1, axes=[VERTICAL], layered=True, **options)
    dsatur = ensemble_native.generate_layered_members(H, ensemble_size=1, axis=VERTICAL,
                                            colouring=ensemble_native.SerialEnsembleColouring.Dsatur)[0][0].order
    assert list(gpu.serial_schedule_order) == member.members[0].order == list(cpu.serial_schedule_order) != dsatur
    np.testing.assert_array_equal(member.batch_decode(S), cpu.batch_decode(S))
    for syndrome in S:  # the posteriors show which order the CUDA owner executes
        np.testing.assert_array_equal(gpu.decode(syndrome), cpu.decode(syndrome))
        np.testing.assert_array_equal(gpu.log_prob_ratios, cpu.log_prob_ratios)
