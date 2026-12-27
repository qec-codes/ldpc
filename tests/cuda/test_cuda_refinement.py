"""``refinement`` on every device owner: the refinement after LSD-0 and OSD-0, CPU-identical on identical inputs.

Each owner of the device repair (the standalone classes, the pipelines, the ensembles and the sector decoder) publishes
the CPU's corrections with the keyword on, satisfies every syndrome it satisfied at order 0, and refines some shots; the
integer direct lanes refine, bit for bit, the row that each backend hands to the repair. Shapes off the ordinary, wide
and wider kernels refuse the keyword by name.
"""
import math
import warnings

import numpy as np
import pytest
stim = pytest.importorskip("stim")

import ldpc  # noqa: E402
from _circuits import (
    bb144_problem, circuit as packaged_circuit, circuit_syndromes, noisy_surface_problem, raw_matrices, surface_circuit)
from _helpers import (  # noqa: E402
    decoder_named, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder, rows_and_routes, sector_cuda_owner as cuda_owner,
    SectorDecoder)
from ldpc.sector import SectorModel  # noqa: E402
from test_cuda_lsd_large_clusters import corrections, satisfied_rows  # noqa: E402

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="CUDA build required")


@pytest.mark.parametrize("cls, witnesses", [("BpLsdDecoder", 16), ("BpOsdDecoder", 1), ("BpOsdDecoder", 16),
                                            ("BpOsdDecoder", 512)])
def test_a_pipeline_refines_with_the_cpu_answer(cls, witnesses):
    h, priors, syndromes = noisy_surface_problem()
    options = dict(channel_probs=priors, max_iterations=5, schedule="SerialHorizontalCheckwise", layered=False,
                   llr_history="final", refinement=witnesses)
    cuda = getattr(ldpc, cls)(h, backend="cuda", chunk_shots=64, **options)
    cpu = getattr(ldpc, cls)(h, **options)
    assert cuda.refinement == witnesses
    device = corrections(cuda, syndromes)
    np.testing.assert_array_equal(device, corrections(cpu, syndromes))
    assert satisfied_rows(h, device, syndromes).all()
    if witnesses > 1:
        order0 = corrections(getattr(ldpc, cls)(h, backend="cuda", chunk_shots=64, **{**options, "refinement": 0}),
                             syndromes)
        assert (device != order0).any(axis=1).sum() > 0  # the refinement moves some shot
    for shot in range(0, len(syndromes), 41):
        np.testing.assert_array_equal(np.asarray(cuda.decode(syndromes[shot])), device[shot])


@pytest.mark.parametrize("cls", ["BpLsdDecoder", "BpOsdDecoder"])
@pytest.mark.parametrize("precision", ["i16", "i8"])
def test_an_integer_lane_refines_its_own_posterior_row(cls, precision):
    # A failed shot's repair reads the posterior plus what the integer format took from the prior, a sum in double that
    # CUDA rounds to float. Columns that lie 1e-16 apart in double are equal in float and go by their index, so each
    # backend is held to the repair of its own row; the refinement moves some of the shots.
    h, priors, syndromes = noisy_surface_problem()
    options = dict(channel_probs=priors, max_iterations=5, schedule="SerialHorizontalCheckwise", layered=False,
                   llr_history="final", precision=precision, refinement=16)
    cuda = getattr(ldpc, cls)(h, backend="cuda", chunk_shots=64, collect_posteriors=True, **options)
    cpu = getattr(ldpc, cls)(h, **options)
    order0 = getattr(ldpc, cls)(h, **{**options, "refinement": 0})
    repair = getattr(ldpc, cls[2:])(h, channel_probs=priors, refinement=16, precision="f64")
    assert cuda.refinement == cpu.refinement == 16 and order0.refinement == 0
    step = cpu.quantization["step"]
    llrs = np.array([math.log((1 - p) / p) for p in priors])
    residual = llrs - np.rint(llrs / step) * step
    agree, moved = 0, 0
    for syndrome in syndromes:
        device = np.asarray(cuda.decode(syndrome)).copy()
        host = np.asarray(cpu.decode(syndrome)).copy()
        if not np.array_equal(np.asarray(cuda.log_prob_ratios), np.asarray(cpu.log_prob_ratios)):
            continue
        agree += 1
        if cpu.bp_converged:
            np.testing.assert_array_equal(device, host)
            continue
        row = np.asarray(cpu.log_prob_ratios, dtype=np.float64) + residual
        np.testing.assert_array_equal(host, np.asarray(repair.decode(syndrome, row)))
        np.testing.assert_array_equal(device, np.asarray(repair.decode(syndrome, row.astype(np.float32).astype(float))))
        moved += not np.array_equal(host, np.asarray(order0.decode(syndrome)))
    assert agree >= len(syndromes) // 2 and moved > 0, (agree, moved)


# H = [[1,1,0],[1,0,1]] with syndrome 11: column 0 alone, or columns 1 and 2. A pair probability of 1 / (1 + e^500)
# weighs 500 apiece, far past the BP lane's clamp.
_TWO_ROUTES = np.asarray([[1, 1, 0], [1, 0, 1]], dtype=np.uint8)
_PAIR = 1.0 / (1.0 + float(np.exp(500.0)))


@pytest.mark.parametrize("precision", ["i16", "i8"])
@pytest.mark.parametrize("cls", ["BpLsdDecoder", "BpOsdDecoder"])
def test_an_integer_lane_weighs_the_callers_probabilities_on_both_backends(cls, precision):
    # The refinement weighs the caller's probabilities as given on both backends, outside the BP lane's clamp too
    # (p = 0, p = 1e-13 below it, p = 0.5 at it), through the constructor and through update_channel_probs: the CUDA
    # rows are the CPU's. On the 3-column case the prior route (max_iterations=0) hands the shot to the repair.
    owner = getattr(ldpc, cls)
    syndrome = np.asarray([1, 1], dtype=np.uint8)
    for p in (0.0, 1e-13, 0.5):
        for q in (_PAIR, 0.001):
            options = dict(max_iterations=0, precision=precision, refinement=8)
            cpu = np.asarray(owner(_TWO_ROUTES, channel_probs=[p, q, q], **options).decode(syndrome))
            cuda = owner(_TWO_ROUTES, channel_probs=[p, q, q], backend="cuda", **options)
            np.testing.assert_array_equal(np.asarray(cuda.decode(syndrome)), cpu, err_msg=f"p={p} q={q}")
            for channel, row in (([0.01, 0.01, 0.01], [1, 0, 0]), ([1e-4, 0.2, 0.2], [0, 1, 1])):
                cuda.update_channel_probs(channel)
                assert np.asarray(cuda.decode(syndrome)).tolist() == row, f"updated to {channel}"
                np.testing.assert_array_equal(owner(_TWO_ROUTES, channel_probs=channel, **options).decode(syndrome), row)
            cuda.update_channel_probs([p, q, q])
            np.testing.assert_array_equal(np.asarray(cuda.decode(syndrome)), cpu, err_msg=f"updated p={p} q={q}")
    # A packaged circuit whose priors hold all three: every fiftieth column at p = 0, the next at 1e-13 and the next
    # at 0.5; on every shot whose BP posterior row and order-0 row the two backends share, the refined row is the
    # CPU's, and the refinement moves some of them. (The order-0 rows themselves may part on a shot: the device's
    # float32 repair row drops a 0.5 column's prior residual of about 4e-12 that the CPU's double row keeps.)
    circuit = packaged_circuit("superdense_uniform_d5_p3e-3")
    raw = raw_matrices(circuit.detector_error_model(decompose_errors=False))
    h, priors = raw.check_matrix, np.array(raw.channel_probs, dtype=np.float64)
    priors[0::50], priors[1::50], priors[2::50] = 0.0, 1e-13, 0.5
    options = dict(channel_probs=priors, max_iterations=5, schedule="SerialHorizontalCheckwise", layered=False,
                   llr_history="final", precision=precision, refinement=16)
    cuda = owner(h, backend="cuda", chunk_shots=64, collect_posteriors=True, **options)
    cpu = owner(h, **options)
    cuda0 = owner(h, backend="cuda", chunk_shots=64, **{**options, "refinement": 0})
    cpu0 = owner(h, **{**options, "refinement": 0})
    agree = moved = 0
    for row in circuit_syndromes(circuit, 256, 1153):
        device, host = np.asarray(cuda.decode(row)).copy(), np.asarray(cpu.decode(row)).copy()
        start = np.asarray(cpu0.decode(row)).copy()
        if (np.array_equal(np.asarray(cuda.log_prob_ratios), np.asarray(cpu.log_prob_ratios))
                and np.array_equal(np.asarray(cuda0.decode(row)), start)):
            agree += 1
            np.testing.assert_array_equal(device, host)
            moved += not np.array_equal(host, start)
    assert agree >= 128 and moved > 0, (agree, moved)


@pytest.mark.parametrize("cls", ["BpLsdDecoder", "BpOsdDecoder"])
def test_the_inference_record_names_the_refinement(cls):
    # Owners that differ in their refinement alone differ in their inference identity;
    # the records of order 0 keep their fields.
    h, priors, _ = noisy_surface_problem(shots=1)
    options = dict(channel_probs=priors, max_iterations=5, schedule="SerialHorizontalCheckwise", layered=False,
                   llr_history="final", backend="cuda", chunk_shots=64)
    plain = getattr(ldpc, cls)(h, **options)
    refined = getattr(ldpc, cls)(h, refinement=16, **options)
    wider = getattr(ldpc, cls)(h, refinement=32, **options)
    assert "refinement" not in plain.inference_record["fields"]
    assert refined.inference_record["fields"]["refinement"] == "16"
    assert not [key for key in refined.inference_record["fields"] if "sd_refine" in key]
    assert plain.inference_record != refined.inference_record
    assert refined.inference_record != wider.inference_record


@pytest.mark.parametrize("cls, witnesses", [("BpLsdDecoder", 16), ("BpOsdDecoder", 64)])
def test_a_pipeline_refines_bb144_with_the_cpu_answer(cls, witnesses):
    # The BB144 circuit at p = 0.003 (1,728 checks): the device refines with the CPU's bytes.
    h, priors, syndromes = bb144_problem(12, 64, 1144)
    options = dict(channel_probs=priors, max_iterations=30,
                   schedule="SerialHorizontalCheckwise", layered=False, llr_history="final", refinement=witnesses)
    cuda = getattr(ldpc, cls)(h, backend="cuda", chunk_shots=64, **options)
    device = corrections(cuda, syndromes)
    np.testing.assert_array_equal(device, corrections(getattr(ldpc, cls)(h, **options), syndromes))
    order0 = getattr(ldpc, cls)(h, backend="cuda", chunk_shots=64, **{**options, "refinement": 0})
    assert (device != corrections(order0, syndromes)).any(axis=1).sum() > 0


def test_bp_lsd_refine_above_2048_checks_is_the_cpu_answer():
    # The BB144 circuit at p = 0.003 over eighteen rounds (2,592 checks, 41 check words): the wide LSD kernel
    # refines with the CPU's bytes.
    h, priors, syndromes = bb144_problem(18, 32, 1288)
    options = dict(channel_probs=priors, max_iterations=30,
                   schedule="SerialHorizontalCheckwise", layered=False, llr_history="final", refinement=16)
    cuda = ldpc.BpLsdDecoder(h, backend="cuda", chunk_shots=32, **options)
    for shots in (1, 32):
        assert cuda.execution_record(shots)["fields"]["head.repair_kernel"] == "lsd0-wide+certified+refine", shots
    device = corrections(cuda, syndromes)
    np.testing.assert_array_equal(device, corrections(ldpc.BpLsdDecoder(h, **options), syndromes))
    order0 = ldpc.BpLsdDecoder(h, backend="cuda", chunk_shots=32, **{**options, "refinement": 0})
    assert (device != corrections(order0, syndromes)).any(axis=1).sum() > 0


def test_bp_lsd_refine_above_8192_checks_is_the_cpu_answer():
    # The BB144 circuit at p = 0.003 over sixty-four rounds (9,216 checks, 144 check words), ten BP rounds: the wider
    # LSD kernel refines with the CPU's bytes, a single row and a batch alike, and moves some shot (two of these 16).
    h, priors, syndromes = bb144_problem(64, 16, 1290)
    options = dict(channel_probs=priors, max_iterations=10,
                   schedule="SerialHorizontalCheckwise", layered=False, llr_history="final", refinement=16)
    cuda = ldpc.BpLsdDecoder(h, backend="cuda", chunk_shots=16, **options)
    for shots in (1, 16):
        assert cuda.execution_record(shots)["fields"]["head.repair_kernel"] == "lsd0-wider+certified+refine", shots
    device = corrections(cuda, syndromes)
    np.testing.assert_array_equal(device, corrections(ldpc.BpLsdDecoder(h, **options), syndromes))
    for shot in (0, 7):
        np.testing.assert_array_equal(np.asarray(cuda.decode(syndromes[shot])), device[shot])
    order0 = ldpc.BpLsdDecoder(h, backend="cuda", chunk_shots=16, **{**options, "refinement": 0})
    assert (device != corrections(order0, syndromes)).any(axis=1).sum() > 0


@pytest.mark.parametrize("cls", ["BpLsdDecoder", "BpOsdDecoder"])
def test_a_channel_update_refines_on_the_new_priors(cls):
    # update_channel_probs and update_llrs rebuild the device owner: it publishes what a decoder freshly
    # constructed with that channel publishes, and what the CPU decoder publishes after the same update.
    h, priors, syndromes = noisy_surface_problem()
    options = dict(max_iterations=5, schedule="SerialHorizontalCheckwise", layered=False, llr_history="final",
                   refinement=16)
    other = np.clip(priors * np.linspace(0.5, 2.0, priors.size), 1e-6, 0.4)
    for update, key, value in (("update_channel_probs", "channel_probs", other),
                               ("update_llrs", "channel_llrs", np.log((1 - other) / other))):
        cuda, cpu = (getattr(ldpc, cls)(h, channel_probs=priors, **backend, **options)
                     for backend in (dict(backend="cuda", chunk_shots=64), {}))
        getattr(cuda, update)(value)
        getattr(cpu, update)(value)
        device = corrections(cuda, syndromes)
        fresh = getattr(ldpc, cls)(h, backend="cuda", chunk_shots=64, **{key: value}, **options)
        np.testing.assert_array_equal(device, corrections(fresh, syndromes))
        np.testing.assert_array_equal(device, corrections(cpu, syndromes))
        order0 = getattr(ldpc, cls)(h, backend="cuda", chunk_shots=64, **{key: value}, **{**options, "refinement": 0})
        assert (device != corrections(order0, syndromes)).any(axis=1).sum() > 0


def test_ensemble_lsd_refine_is_the_cpu_answer():
    h, priors, syndromes = noisy_surface_problem(shots=128)
    options = dict(channel_probs=priors, max_iterations=4, ensemble_size=2, layered=False, seed=5, refinement=16,
                   member_cutoff="complete_round")
    cuda = EnsembleBpLsdDecoder(h, backend="cuda", chunk_shots=32, **options)
    assert cuda.refinement == cuda.explain()["refinement"] == 16
    assert cuda.inference_record["fields"]["refinement"] == "16"
    cpu = EnsembleBpLsdDecoder(h, **options)
    device = corrections(cuda, syndromes)
    np.testing.assert_array_equal(device, corrections(cpu, syndromes))
    assert satisfied_rows(h, device, syndromes).all()
    assert cuda.lsd_refine_counters is None  # statistics off
    counted = EnsembleBpLsdDecoder(h, backend="cuda", chunk_shots=32, collect_statistics=True, **options)
    reference = EnsembleBpLsdDecoder(h, collect_statistics=True, **options)
    np.testing.assert_array_equal(corrections(counted, syndromes), device)
    corrections(reference, syndromes)
    assert counted.lsd_refine_counters == reference.lsd_refine_counters
    assert counted.lsd_refine_counters["lsd_refine_solves"] > 0


@pytest.mark.parametrize("members", [3, 4])
@pytest.mark.parametrize("witnesses", [16, 64])
def test_ensemble_lsd_refine_above_two_members_is_the_cpu_answer(members, witnesses):
    # Above two members the default hand-off solves up to four distinct repair rows on a failed shot, refines
    # each and keeps the cheapest; the device publishes the CPU's rows.
    h, priors, syndromes = noisy_surface_problem(shots=128)
    options = dict(channel_probs=priors, max_iterations=4, ensemble_size=members, layered=False, seed=5,
                   refinement=witnesses, member_cutoff="complete_round")
    cuda = EnsembleBpLsdDecoder(h, backend="cuda", chunk_shots=32, **options)
    assert cuda.failure_aggregate == "both"
    device = corrections(cuda, syndromes)
    np.testing.assert_array_equal(device, corrections(EnsembleBpLsdDecoder(h, **options), syndromes))
    assert satisfied_rows(h, device, syndromes).all()


def test_ensemble_lsd_refine_counts_above_two_members():
    """The refinement counts above two members, CUDA against the CPU, with statistics on.

    Both backends skip a repair row equal to an earlier one, so their refinement counts are the same.
    """
    h, priors, syndromes = noisy_surface_problem(shots=128)
    common = dict(channel_probs=priors, max_iterations=4, refinement=16, member_cutoff="complete_round",
                  collect_statistics=True)
    cuda = EnsembleBpLsdDecoder(h, backend="cuda", chunk_shots=32, ensemble_size=3, layered=False, seed=5, **common)
    cpu = EnsembleBpLsdDecoder(h, ensemble_size=3, layered=False, seed=5, **common)
    np.testing.assert_array_equal(corrections(cuda, syndromes), corrections(cpu, syndromes))
    device, host = cuda.lsd_refine_counters, cpu.lsd_refine_counters
    assert device == host and host["lsd_refine_solves"] > 0


def test_standalone_lsd_refine_is_the_cpu_answer():
    h, priors, syndromes = noisy_surface_problem(p=0.01, shots=64)
    cuda = ldpc.LsdDecoder(h, channel_probs=priors, backend="cuda", chunk_shots=16, refinement=4)
    cpu = ldpc.LsdDecoder(h, channel_probs=priors, refinement=4)
    np.testing.assert_array_equal(corrections(cuda, syndromes), corrections(cpu, syndromes))


def test_standalone_lsd_refine_without_a_channel_refuses_at_decode():
    # Per-call LLRs order the growth; the priors are the owner's channel, so a decode before one is set refuses,
    # as on the CPU, and a channel set afterwards refines as one given at construction.
    h, priors, syndromes = noisy_surface_problem(p=0.01, shots=8)
    llrs = np.log((1 - priors) / priors)
    for backend in (dict(backend="cuda"), {}):
        decoder = ldpc.LsdDecoder(h, refinement=4, **backend)
        with pytest.raises((RuntimeError, ValueError), match="needs the owner's prior weights"):
            decoder.decode(syndromes[0], llrs=llrs)
    cuda = ldpc.LsdDecoder(h, refinement=4, backend="cuda", chunk_shots=16)
    cuda.update_channel_probs(priors)
    np.testing.assert_array_equal(corrections(cuda, syndromes),
                                  corrections(ldpc.LsdDecoder(h, channel_probs=priors, refinement=4), syndromes))


@pytest.mark.parametrize("witnesses", [16, 1])
def test_sector_lsd_refine_is_the_cpu_twin_answer(witnesses):
    circuit = surface_circuit(5, p=0.03)
    model = SectorModel.from_circuit(circuit)
    shots = circuit.compile_detector_sampler(seed=11).sample(200).astype(np.uint8)
    shots = shots[shots.any(axis=1)]
    options = dict(passes=3, ensemble_size=8, layered=True, stop_at_first_valid_path=False, iterations_per_pass=[1, 2, 1],
                   proof="logical_sector", refinement=witnesses)
    gpu = cuda_owner(model, chunk_shots=64, **options)
    twin = SectorDecoder(model, precision="f32", _cuda_twin=True, **options)
    want = rows_and_routes(twin.batch_decode(shots, num_threads=1, details=True))
    for a, b in zip(rows_and_routes(gpu.batch_decode(shots, details=True)), want):
        np.testing.assert_array_equal(a, b)
    # The CPU twin also splits its counts by sector (``*_by_sector``); the device publishes the seven totals only.
    keys = [key for key in twin.counters if key.startswith("lsd_refine_") and not key.endswith("_by_sector")]
    assert len(keys) == 7 and {key: gpu.counters[key] for key in keys} == {key: twin.counters[key] for key in keys}
    assert gpu.counters["lsd_refine_solves"] > 0
    full = {key: twin.counters[key] for key in keys}
    # A one-chunk call resets its counts in its launch, a longer call before its first chunk: on one owner, calls
    # of both shapes at one chunk size each read their own counts.
    twin.batch_decode(shots[:64], num_threads=1)
    part = {key: twin.counters[key] for key in keys}
    assert len(shots) > 64
    for _ in range(2):
        gpu.batch_decode(shots[:64])
        assert {key: gpu.counters[key] for key in keys} == part
        gpu.batch_decode(shots)
        assert {key: gpu.counters[key] for key in keys} == full
    # An empty call counts nothing (the device entry's case: sector_parity refine-empty-call).
    gpu.batch_decode(np.empty((0, model.detector_count), dtype=np.uint8))
    assert {key: gpu.counters[key] for key in keys} == dict.fromkeys(keys, 0)
    off = cuda_owner(model, chunk_shots=64, **{**options, "refinement": 0})
    off.batch_decode(shots)
    assert not [key for key in off.counters if key.startswith("lsd_refine_")]


def _long_surface(rounds):
    # The rotated surface code at distance 21 over `rounds` rounds, noisy enough that paths leave shots to repair.
    return surface_circuit(21, rounds, p=0.004)


def test_sector_lsd_refine_runs_on_sectors_past_the_wide_kernel():
    # Distance 21 over 40 rounds: each sector's compact matrix holds more than 8,192 checks, past the wide kernel. The
    # wider kernel refines there: the owner reports no unrefined sector and no warning, the CPU twin's rows and refine
    # counts are the device's, and the refinement collects on some shot.
    circuit = _long_surface(40)
    model = SectorModel.from_circuit(circuit)
    assert min(len(model.sector_detectors(s)) for s in (0, 1)) > 8192
    shots = circuit.compile_detector_sampler(seed=13).sample(12).astype(np.uint8)
    options = dict(passes=3, ensemble_size=8, layered=True, stop_at_first_valid_path=False, iterations_per_pass=[1, 2, 1],
                   proof="logical_sector", refinement=16)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ldpc.recommended.RefinementWarning)
        gpu = cuda_owner(model, chunk_shots=12, **options)
    assert gpu._native._unrefined_sectors == () and "refinement_note" not in gpu.explain()
    twin = SectorDecoder(model, precision="f32", _cuda_twin=True, **options)
    want = rows_and_routes(twin.batch_decode(shots, num_threads=1, details=True))
    for a, b in zip(rows_and_routes(gpu.batch_decode(shots, details=True)), want):
        np.testing.assert_array_equal(a, b)
    keys = [key for key in twin.counters if key.startswith("lsd_refine_") and not key.endswith("_by_sector")]
    assert {key: gpu.counters[key] for key in keys} == {key: twin.counters[key] for key in keys}
    assert gpu.counters["lsd_refine_solves"] > 0 and "lsd_refine_unrefined" not in gpu.counters


def test_vibe_keeps_its_default_refinement_on_sectors_past_the_wide_kernel():
    # Vibe(circuit, backend='cuda') builds the sector route at refinement=32: on sectors past 8,192 checks it runs,
    # with no note and no warning.
    circuit = _long_surface(40)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ldpc.recommended.RefinementWarning)
        decoder = ldpc.Vibe(circuit, backend="cuda", chunk_shots=8)
    assert decoder.explain()["options"]["refinement"] == 32 and "note" not in decoder.explain()
    decoder.batch_decode(circuit.compile_detector_sampler(seed=17).sample(8).astype(np.uint8))
    assert "lsd_refine_solves" in decoder.counters and "lsd_refine_unrefined" not in decoder.counters


def test_a_sector_past_the_wider_kernel_runs_order_0_counted_and_warned():
    # Distance 21 over 102 rounds: one sector's compact matrix holds more than 22,528 checks (220 a round), past every
    # refine instance, and the other fewer. The owner refines the smaller and runs the larger at order 0, counting its
    # solves with the reason, and warns RefinementWarning once a process; it refuses nothing.
    from ldpc._sector import decoder as sector_module
    circuit = _long_surface(102)
    model = SectorModel.from_circuit(circuit)
    rows = [len(model.sector_detectors(s)) for s in (0, 1)]
    over = [s for s in (0, 1) if rows[s] > 22528]
    assert len(over) == 1, rows
    options = dict(passes=3, ensemble_size=8, layered=True, stop_at_first_valid_path=False, iterations_per_pass=[1, 2, 1],
                   proof="logical_sector", refinement=16, repair_workspace_budget_bytes=2**31)   # by itself a quarter of the card
    sector_module._UNREFINED_WARNED.clear()
    with pytest.warns(ldpc.recommended.RefinementWarning, match=f"order 0 on sector {over[0]}") as caught:
        gpu = cuda_owner(model, chunk_shots=8, **options)
        second = cuda_owner(model, chunk_shots=8, **options)
    warned = [w for w in caught if issubclass(w.category, ldpc.recommended.RefinementWarning)]
    assert len(warned) == 1
    assert gpu._native._unrefined_sectors == tuple(over)
    # The warning is once a process; every such owner, the unwarned second one too, states it in explain().
    assert gpu.explain()["refinement_note"] == second.explain()["refinement_note"] == str(warned[0].message)
    gpu.batch_decode(circuit.compile_detector_sampler(seed=19).sample(8).astype(np.uint8))
    unrefined = gpu.counters["lsd_refine_unrefined"]
    assert unrefined["sectors"] == over and unrefined["solves"] > 0, unrefined
    assert unrefined["reason"].startswith("CUDA LSD: refinement runs on the ordinary, wide and wider kernels only")


def test_a_one_member_ensemble_counts_as_the_cpu_bypass():
    # ensemble_size=1 is the direct bypass on both backends: under collect_statistics its counts read 0, as the CPU's.
    h, priors, syndromes = noisy_surface_problem(shots=64)
    options = dict(channel_probs=priors, max_iterations=4, ensemble_size=1, collect_statistics=True, refinement=16)
    cuda = EnsembleBpLsdDecoder(h, backend="cuda", chunk_shots=32, **options)
    cpu = EnsembleBpLsdDecoder(h, **options)
    corrections(cuda, syndromes)
    corrections(cpu, syndromes)
    assert cuda.lsd_refine_counters == cpu.lsd_refine_counters
    assert set(cuda.lsd_refine_counters.values()) == {0}


@pytest.mark.parametrize("changes", [dict(bits_per_step=2), dict(_lsd_local_columns=64)])
def test_lsd_refine_refuses_off_the_ordinary_wide_and_wider_kernels(changes):
    h, priors, _ = noisy_surface_problem(shots=1)
    with pytest.raises(ValueError, match="wider kernels only"):
        ldpc.BpLsdDecoder(h, channel_probs=priors, max_iterations=5, backend="cuda", refinement=8, **changes)


def _identity(m):
    return ldpc.PCM(m, m, list(range(m + 1)), list(range(m)))


def test_lsd_refine_refuses_a_matrix_past_the_wider_kernel():
    # An identity of 22,529 checks is past the wider kernel, and one of 8,193 past the wide one at a 1,024-thread
    # repair width (the wider kernel's blocks hold 512). One of 8,193 checks runs on the wider kernel, and one of 2,049
    # on the wide one, at any configured width to 512: the one-bit repair owner launches at no fewer than 512 threads.
    with pytest.raises(ValueError, match="^CUDA LSD: refinement runs on the ordinary, wide and wider kernels only: "):
        ldpc.LsdDecoder(_identity(22529), channel_probs=[0.01] * 22529, backend="cuda", refinement=4)
    with pytest.raises(ValueError, match="wider kernels only"):
        ldpc.LsdDecoder(_identity(8193), channel_probs=[0.01] * 8193, backend="cuda", refinement=4,
                         _cooperative_threads=1024)
    for m, kernel in ((8193, "lsd0-wider+certified+refine"), (2049, "lsd0-wide+certified+refine")):
        decoder = ldpc.LsdDecoder(_identity(m), channel_probs=[0.01] * m, backend="cuda", refinement=4,
                                   _cooperative_threads=32)
        assert decoder.execution_record(1)["fields"]["head.repair_kernel"] == kernel


# ----------------------------------------------------------------------------
# ``refinement`` on every device owner
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("precision", ["i16", "i8"])
def test_the_inference_record_holds_an_integer_lanes_double_refinement_probabilities(precision):
    # p0 = 0 and 1e-60 narrow to one float32 and clamp to one master, but the refinement weighs the caller's doubles
    # apart: the two records differ. A float lane, whose refinement weighs its own probabilities, records none.
    pcm = np.asarray([[1, 1, 0], [1, 0, 1]], dtype=np.uint8)

    def record(p0, lane=precision):
        return ldpc.BpOsdDecoder(pcm, channel_probs=[p0, .01, .01], max_iterations=0, precision=lane,
                                  refinement=8, backend="cuda").inference_record

    zero, tiny = record(0.0), record(1e-60)
    assert "refinement_probs.fnv1a64" in zero["fields"] and zero != tiny
    assert record(0.0) == zero
    assert not [key for key in record(0.0, "f32")["fields"] if key.startswith("refinement_probs")]


@pytest.mark.parametrize("precision", ["f32", "f64", "i16", "i8"])
@pytest.mark.parametrize("owner", ["BpOsdDecoder", "BpLsdDecoder"])
def test_a_refining_owner_refuses_a_non_finite_probability_by_name_on_every_lane(owner, precision):
    # Before any conversion of the priors, at construction and on update, as the CPU float lanes refuse it.
    pcm = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    options = dict(max_iterations=1, backend="cuda", precision=precision, refinement=8)
    with pytest.raises(ValueError, match="must be probabilities from 0 to 1; got nan"):
        decoder_named(owner)(pcm, channel_probs=[float("nan"), .01, .01], **options)
    decoder = decoder_named(owner)(pcm, channel_probs=[.01] * 3, **options)
    with pytest.raises(ValueError, match="update_channel_probs: channel_probs must be probabilities from 0 to 1; got nan"):
        decoder.update_channel_probs([float("nan"), .01, .01])


def test_bp_osd_refine_with_the_round_minimum_history_is_the_cpu_answer():
    h, priors, syndromes = noisy_surface_problem()
    options = dict(channel_probs=priors, max_iterations=5, schedule="SerialHorizontalCheckwise", layered=False,
                   llr_history="round_minimum", refinement=64)
    device = corrections(ldpc.BpOsdDecoder(h, backend="cuda", chunk_shots=64, **options), syndromes)
    np.testing.assert_array_equal(device, corrections(ldpc.BpOsdDecoder(h, **options), syndromes))
    assert satisfied_rows(h, device, syndromes).all()


@pytest.mark.parametrize("members", [2, 3])
def test_ensemble_osd_refine_is_the_cpu_answer(members):
    # Above two members the default hand-off solves up to four distinct repair rows on a failed shot, refines
    # each and keeps the cheapest; the device publishes the CPU's rows.
    h, priors, syndromes = noisy_surface_problem(shots=128)
    options = dict(channel_probs=priors, max_iterations=4, ensemble_size=members, layered=False, seed=5,
                   refinement=16, member_cutoff="complete_round")
    cuda = EnsembleBpOsdDecoder(h, backend="cuda", chunk_shots=32, **options)
    assert cuda.refinement == cuda.explain()["refinement"] == 16
    device = corrections(cuda, syndromes)
    np.testing.assert_array_equal(device, corrections(EnsembleBpOsdDecoder(h, **options), syndromes))
    assert satisfied_rows(h, device, syndromes).all()


def test_standalone_osd_refine_is_the_cpu_answer():
    # The standalone class refines by its own channel; per-call LLRs order the elimination and the reservoir.
    h, priors, syndromes = noisy_surface_problem(shots=48)
    rng = np.random.default_rng(1164)
    cuda = ldpc.OsdDecoder(h, channel_probs=priors, refinement=32, backend="cuda")
    cpu = ldpc.OsdDecoder(h, channel_probs=priors, refinement=32)
    order0 = ldpc.OsdDecoder(h, channel_probs=priors, backend="cuda")
    moved = 0
    for row in syndromes:
        llrs = rng.normal(2.0, 3.0, size=h.shape[1]).astype(np.float32)
        device = np.asarray(cuda.decode(row, llrs))
        np.testing.assert_array_equal(device, np.asarray(cpu.decode(row, llrs)))
        moved += int((device != np.asarray(order0.decode(row, llrs))).any())
    assert moved > 0
    np.testing.assert_array_equal(corrections(cuda, syndromes), corrections(cpu, syndromes))
    with pytest.raises((RuntimeError, ValueError), match="prior weights"):
        ldpc.OsdDecoder(h, refinement=8, backend="cuda").decode(syndromes[0], np.ones(h.shape[1], np.float32))


def test_a_zero_target_refines_as_on_the_cpu():
    # Both columns of H = [[1, 1]] favour a flip: the refinement closes them into a witness of lower prior weight,
    # so a zero target decodes to 11 with the keyword on, and to 00 without it, on both backends.
    h = np.array([[1, 1]], dtype=np.uint8)
    zero = np.zeros((3, 1), dtype=np.uint8)
    for refine, answer in ((1, [1, 1]), (0, [0, 0])):
        cpu = ldpc.OsdDecoder(h, channel_llrs=[-1.0, -1.0], refinement=refine)
        cuda = ldpc.OsdDecoder(h, channel_llrs=[-1.0, -1.0], refinement=refine, backend="cuda")
        np.testing.assert_array_equal(np.asarray(cpu.decode(zero[0])), answer)
        np.testing.assert_array_equal(np.asarray(cuda.decode(zero[0])), answer)
        np.testing.assert_array_equal(corrections(cuda, zero), corrections(cpu, zero))


def test_the_refusals_are_by_name():
    pcm = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    with pytest.raises((RuntimeError, ValueError), match=r"refinement must be in \[0, 1024\]"):
        ldpc.BpOsdDecoder(pcm, channel_probs=[0.1] * 3, max_iterations=2, backend="cuda", refinement=1025)


_REFINING_OWNERS = ["OsdDecoder", "LsdDecoder", "BpOsdDecoder", "BpLsdDecoder", "EnsembleBpOsdDecoder",
                     "EnsembleBpLsdDecoder"]


def _two_routes(owner, p, pair, refine=8):
    # H = [[1,1,0],[1,0,1]] with syndrome 11: column 0 alone, or columns 1 and 2 at prior weight `pair` each. One BP
    # round fails the shot on the ensembles, so every owner hands it to the refining repair.
    keyword = "refinement"
    extra = ({} if owner in ("OsdDecoder", "LsdDecoder") else {"max_iterations": 1, "ensemble_size": 2}
             if owner.startswith("Ensemble") else {"max_iterations": 0})
    q = 1.0 / (1.0 + float(np.exp(pair)))
    decoder = decoder_named(owner)(np.asarray([[1, 1, 0], [1, 0, 1]], dtype=np.uint8), backend="cuda",
                                   precision="f64", channel_probs=[p, q, q], **{keyword: refine}, **extra)
    return np.asarray(decoder.decode(np.asarray([1, 1], dtype=np.uint8)), np.uint8)


@pytest.mark.parametrize("owner", _REFINING_OWNERS)
@pytest.mark.parametrize("p", [2.0 ** -1024, 2.0 ** -1074], ids=["at", "smallest"])
def test_a_probability_whose_prior_ratio_overflows_weighs_its_finite_log_odds_while_refining(owner, p):
    # In float64, (1 - p) / p overflows for 0 < p <= 2^-1024: the device owners weigh such a probability at
    # log1p(-p) - log(p), at most about 744.4, as the CPU ones do, so column 0 alone (against columns 1 and 2 at
    # 500 each) is the lighter correction of syndrome 11 (float32 narrows p to 0 first).
    np.testing.assert_array_equal(_two_routes(owner, p, 500.0), [1, 0, 0])


@pytest.mark.parametrize("owner", _REFINING_OWNERS)
def test_the_smallest_positive_probability_weighs_its_log_odds_while_refining(owner):
    # 2^-1074 weighs log1p(-p) - log(p), about 744.44: the refinement keeps column 0 against a pair 0.1 heavier
    # and takes the pair 0.1 lighter, which order 0 alone does not choose.
    p = 2.0 ** -1074
    weight = float(np.log1p(-p) - np.log(p))
    for pair, row in ((weight / 2 + 0.05, [1, 0, 0]), (weight / 2 - 0.05, [0, 1, 1])):
        np.testing.assert_array_equal(_two_routes(owner, p, pair), row)
        np.testing.assert_array_equal(_two_routes(owner, p, pair, refine=0), [1, 0, 0])
