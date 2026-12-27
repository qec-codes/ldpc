"""Floating-point BP keeps every LLR finite (bp/shared/bp_numerics.hpp).

With L = max(T)/4 and d a bound on the column degree (the check count on the CPU, INT_MAX on the GPU) a prior is at
most L/2 and the row minima behind a message at most L/(2d), so a posterior stays within L without a clip of its own.
Every route gives the scalar route's bytes at these limits too.
"""

import numpy as np
import pytest

import ldpc
from _circuits import circuit, sampled_problem, raw_matrices
from _helpers import builder_named, EnsembleBpDecoder, posteriors_of, shared_bit_matrix

CUDA = ["cuda"] if "cuda" in ldpc._decoder_support_matrix()["BpDecoder"] else []
CAPS = {"avx512": ["avx2", "avx512"], "avx2": ["avx2"], "neon": ["neon"]}.get(ldpc.simd_backend(), [])
X86_VECTOR = ldpc.simd_backend() in ("avx2", "avx512")
SCHEDULES = ("Flooding", "SingleScanFlooding", "SerialHorizontalCheckwise", "SerialVerticalBitwise")
TYPES = {"f32": np.float32, "f64": np.float64}
BOUND = {name: float(np.finfo(kind).max) / 4 for name, kind in TYPES.items()}
HUGE = {"f32": 3e38, "f64": 1.7e308}
AXES = ("horizontal", "vertical")
TRANSFORM = dict(min_sum_normalization=0.625, min_sum_offset=0.25)
_SAMPLE = "surface_uniform_d5_x_p1e-3"


def _bits(result):
    return np.asarray(result, dtype=np.uint8)


def _bounded(values, precision):
    values = np.asarray(values, dtype=np.float64)
    assert np.isfinite(values).all() and np.abs(values).max(initial=0.0) <= BOUND[precision]
    return values


@pytest.mark.parametrize("backend", ["scalar", "auto", *CUDA])
@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("precision", TYPES)
def test_a_shot_without_a_round_publishes_the_clipped_priors(backend, schedule, precision):
    """No round is allowed, or the syndrome is zero and every prior positive. The bound takes a prior's size and not its
    sign, at construction and in an update.
    """
    pcm = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], np.uint8)
    big, most = HUGE[precision], BOUND[precision] / 2
    for iterations, syndrome, llrs, expected in ((0, [1, 0, 1], [big, -big, big, -1.0], [most, -most, most, -1.0]),
                                                 (10, [0, 0, 0], [big, big, 1.0, big], [most, most, 1.0, most])):
        options = dict(precision=precision, schedule=schedule, layered=False, max_iterations=iterations, backend=backend)
        given = ldpc.BpDecoder(pcm, channel_llrs=llrs, **options, **posteriors_of(backend))
        updated = ldpc.BpDecoder(pcm, channel_probs=[0.1] * 4, **options, **posteriors_of(backend))
        updated.update_llrs(llrs)
        for decoder in (given, updated):
            correction = decoder.decode(np.asarray(syndrome, np.uint8))
            np.testing.assert_array_equal(correction, np.asarray(expected) < 0)
            np.testing.assert_array_equal(np.asarray(decoder.log_prob_ratios, np.float64), expected)
        if backend == "cuda":
            given.batch_decode(np.tile(np.asarray(syndrome, np.uint8), (3, 1)))
            np.testing.assert_array_equal(np.asarray(given.batch_posteriors, np.float64).reshape(3, 4), [expected] * 3)


@pytest.mark.parametrize("own,rounds,clamp", [(5, 1, None), (5, 2, None), (5, 1, 0.0), (5, 2, 0.0), (5, 1, 0.5), (5, 2, 0.5), (32, 2, None)])
@pytest.mark.parametrize("backend", ["scalar", *CAPS])
@pytest.mark.parametrize("precision", TYPES)
def test_every_kernel_clips_a_row_at_the_bound_before_the_transform(backend, precision, rounds, own, clamp):
    """Three checks of a block share a bit, and each has five or 32 bits of its own with huge priors of either sign. A round
    sends the shared bit the message -m three times: the bound, or what offset, normalisation and clamp make of it. The
    bit's prior is 3m but for a quarter of what one check more in the matrix would change: it flips where the prior is the
    smaller one and stays where it is the larger one, on every kernel, for one shot, a few and a batch.
    """
    blocks, rows, dtype = 64, 192, TYPES[precision]
    pcm = np.zeros((rows, blocks + own * rows), np.uint8)
    pcm[np.arange(rows), np.arange(rows) % blocks] = 1
    pcm[np.arange(rows)[:, None], blocks + np.arange(own * rows).reshape(rows, own)] = 1
    message, transform = BOUND[precision] / (2 * rows), {}
    if clamp is not None:
        transform = dict(TRANSFORM, min_sum_clamp=float(dtype(clamp * message)))
        message *= clamp or TRANSFORM["min_sum_normalization"]
    expected = (np.random.default_rng(5).random(pcm.shape[1]) < 0.5).astype(np.uint8)
    expected[:blocks] = 0
    syndrome, expected[:blocks] = pcm @ expected % 2 ^ 1, np.arange(blocks) % 2
    llrs = np.where(expected, -HUGE[precision], HUGE[precision])
    llrs[:blocks] = 3 * message * (1 + np.where(expected[:blocks], -1, 1) / (4 * rows))
    options = dict(precision=precision, channel_llrs=llrs, max_iterations=rounds, backend=backend, **transform)
    routes = [dict(_simd_mode="Off"), dict(_simd_mode="Off", convergence_check="EveryLayer"), *([] if backend == "scalar" else [dict(_simd_mode="Force")])]
    decoders = [builder_named("BpDecoder")(pcm, schedule=schedule, layered=layered, **options)
                for schedule in SCHEDULES for layered in ((False, True) if "Serial" in schedule else (False,))]
    decoders += [builder_named("EnsembleBpDecoder")(pcm, axes=[axis], ensemble_size=members, layered=layered, seed=3, **route, **options)
                 for axis in AXES for members in (1, 4) for layered in (False, True) for route in routes]
    batch = np.tile(syndrome, (40, 1))
    for decoder in decoders:
        np.testing.assert_array_equal(decoder.decode(syndrome), expected)
        for syndromes in (batch[:3], batch):
            np.testing.assert_array_equal(decoder.batch_decode(syndromes, num_threads=1), np.tile(expected, (len(syndromes), 1)))


@pytest.mark.parametrize("backend", ["scalar", "auto", *CUDA])
@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("precision", TYPES)
def test_long_runs_stay_within_the_bound(backend, schedule, precision):
    """Shots that no correction solves. In the block the messages of four agreeing checks grow from ordinary priors up to
    their bound; the dense matrix starts from priors at the type's edge, on columns of about 24 checks.
    """
    block, wrong = np.zeros((6, 6), np.uint8), np.zeros(6, np.uint8)
    block[:4, :4] = block[4:, 4:] = wrong[4] = 1
    rng = np.random.default_rng(9)
    dense = (rng.random((48, 24)) < 0.5).astype(np.uint8)
    dense[1] = dense[0]
    unsolvable = rng.integers(0, 2, 48).astype(np.uint8)
    unsolvable[:2] = 1, 0
    edge = HUGE[precision] * np.where(np.arange(24) % 2, 1.0, -1.0)
    for pcm, syndrome, rounds, update, priors in ((block, wrong, 1000, "MinSum", dict(channel_probs=[0.1] * 6)),
                                                  (dense, unsolvable, 100, "MinSum", dict(channel_llrs=edge)),
                                                  (dense, unsolvable, 100, "ProductSum", dict(channel_llrs=edge))):
        approximate = dict(allow_approximate_math=True) if backend == "cuda" and update == "ProductSum" else {}
        decoder = ldpc.BpDecoder(pcm, precision=precision, schedule=schedule, layered=False, max_iterations=rounds, backend=backend,
                                 check_update=update, **priors, **approximate, **posteriors_of(backend))
        decoder.decode(syndrome)
        assert int(np.max(decoder.iter)) == rounds
        posteriors = _bounded(decoder.log_prob_ratios, precision)
        if backend != "cuda":
            if pcm is block:
                assert np.abs(posteriors).max() == pytest.approx(4 * BOUND[precision] / (2 * len(block)), rel=1e-6)
            decoder.batch_decode(np.repeat(syndrome[None, :], 16, axis=0), num_threads=2)
            assert decoder._last_flat_batch_exceptional_reruns == 0  # no overflow or invalid flag either


def _huge_problem(precision, shape="surface", shots=6):
    """Priors at the type's edge on a circuit's model, or on three layers of column-disjoint rows that are wide enough for
    the node lanes and end in a row of one bit.
    """
    rng = np.random.default_rng(11)
    if shape == "surface":
        pcm, _, syndromes = sampled_problem(_SAMPLE)
        rows = syndromes[syndromes.any(axis=1)][:shots]
    else:
        bits, order = 2047, np.random.default_rng(4)
        pcm = np.zeros((3 * -(-bits // 6), bits), np.uint8)
        for layer in range(3):
            pcm[layer * -(-bits // 6) + np.arange(bits) // 6, order.permutation(bits)] = 1
        rows = (rng.random((shots, bits)) < 0.02).astype(np.uint8) @ pcm.T % 2
    signs = np.where(rng.random(pcm.shape[1]) < 0.3, -1.0, 1.0)
    return pcm, signs * HUGE[precision], np.ascontiguousarray(rows, dtype=np.uint8)


@pytest.mark.parametrize("shape,schedule,layered", [
    ("surface", "SerialHorizontalCheckwise", False), ("layered", "SerialHorizontalCheckwise", True),
    ("surface", "SerialVerticalBitwise", True), ("surface", "SerialVerticalBitwise", False),
    ("surface", "SingleScanFlooding", False), ("surface", "Flooding", False),
    ("layered", "SingleScanFlooding", False), ("layered", "Flooding", False)])
@pytest.mark.parametrize("precision", TYPES)
def test_every_cpu_route_publishes_the_scalar_saturated_bytes(shape, schedule, layered, precision):
    """The kernels of one shot and the engine of a batch give the scalar bytes."""
    pcm, llrs, rows = _huge_problem(precision, shape)
    options = dict(precision=precision, schedule=schedule, layered=layered, max_iterations=8, channel_llrs=llrs)
    reference, expected = builder_named("BpDecoder")(pcm, backend="scalar", **options), []
    for row in rows:
        bits = np.asarray(reference.decode(row)).copy()
        expected.append((bits, _bounded(reference.log_prob_ratios, precision).copy()))
    batch = np.repeat([bits for bits, _ in expected], 64, axis=0)
    for backend in ["auto"] + CAPS:
        decoder = builder_named("BpDecoder")(pcm, backend=backend, **options)
        if X86_VECTOR and backend == "auto" and schedule == "SerialHorizontalCheckwise":
            assert decoder.explain(1)["effective_executor"] != "scalar"
        for row, (bits, posterior) in zip(rows, expected):
            np.testing.assert_array_equal(decoder.decode(row), bits)
            np.testing.assert_array_equal(np.asarray(decoder.log_prob_ratios), posterior)
        np.testing.assert_array_equal(_bits(decoder.batch_decode(np.repeat(rows, 64, axis=0), num_threads=2)), batch)
        assert decoder._last_flat_batch_used_native or not X86_VECTOR
        assert decoder._last_flat_batch_exceptional_reruns == 0


@pytest.mark.parametrize("shape,axis", [("surface", "horizontal"), ("surface", "vertical"),
                                        ("layered", "horizontal")])
@pytest.mark.parametrize("precision", TYPES)
def test_ensemble_routes_decode_saturated_members_alike(shape, axis, precision):
    """The kernels across shots, the node lanes, the wave and the scalar members decode huge priors to the same answer."""
    pcm, llrs, rows = _huge_problem(precision, shape, shots=4)
    options = dict(precision=precision, channel_llrs=llrs, max_iterations=6, ensemble_size=4, seed=3, axes=[axis])
    batch = np.repeat(rows, 16, axis=0)
    expected = _bits(EnsembleBpDecoder(pcm, _simd_mode="Off", **options).batch_decode(batch, num_threads=1))
    for mode in ("Auto", "Force") if CAPS else ("Auto",):
        decoder = EnsembleBpDecoder(pcm, _simd_mode=mode, **options)
        np.testing.assert_array_equal(_bits(decoder.batch_decode(batch, num_threads=2)), expected)
    layered = EnsembleBpDecoder(pcm, layered=True, _simd_mode="Off", **options)
    for backend in ["auto"] + CAPS:
        latency = EnsembleBpDecoder(pcm, _execution_policy="PathParallelLatency", layered=True, backend=backend, **options)
        for row in rows:
            np.testing.assert_array_equal(latency.decode(row), layered.decode(row))


@pytest.mark.parametrize("backend", ["scalar", *CUDA])
@pytest.mark.parametrize("members", [2, 16])
@pytest.mark.parametrize("precision", TYPES)
def test_failure_aggregate_of_saturated_members_is_finite(backend, precision, members):
    """Every member fails with posteriors at the bound, whose float64 squares overflow. The aggregate is finite on every
    CPU route and on CUDA. Where both have the same posteriors (empty checks), CUDA gives the CPU's row to rounding.
    """
    syndrome = np.eye(8, dtype=np.uint8)[0]
    options = dict(precision=precision, max_iterations=1, ensemble_size=members, seed=3, failure_aggregate="combined")
    pcm, llrs = np.ones((8, 80), np.uint8), np.full(80, HUGE[precision])
    decoder = EnsembleBpDecoder(pcm, backend=backend, channel_llrs=llrs, **options, **posteriors_of(backend))
    correction = _bits(decoder.decode(syndrome))
    assert not decoder.converged and correction.shape == (80,)
    published = np.asarray(decoder.log_prob_ratios if backend == "cuda" else decoder.last_aggregate_llrs, np.float64)
    assert published.shape == (80,) and np.isfinite(published).all()
    if backend == "scalar":
        assert decoder.last_selected_member == -1
        # The member team computes a float64 shot's L2 denominators itself.
        team = EnsembleBpDecoder(pcm, channel_llrs=llrs, _execution_policy="PathParallelLatency", **options)
        np.testing.assert_array_equal(_bits(team.decode(syndrome)), correction)
        assert np.asarray(team.last_aggregate_llrs, np.float64).tobytes() == published.tobytes()
        return
    empty = dict(options, channel_llrs=np.where(np.arange(80) % 3, 1.0, -1.0) * HUGE[precision])
    cpu = EnsembleBpDecoder(np.zeros((8, 80), np.uint8), backend="scalar", **empty)
    gpu = EnsembleBpDecoder(np.zeros((8, 80), np.uint8), backend="cuda", collect_posteriors=True, **empty)
    np.testing.assert_array_equal(_bits(gpu.decode(syndrome)), _bits(cpu.decode(syndrome)))
    expected = np.asarray(cpu.last_aggregate_llrs, np.float64)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(np.asarray(gpu.log_prob_ratios, np.float64), expected, rtol=1e-6 if precision == "f32" else 1e-12, atol=0)


@pytest.mark.skipif(not CUDA, reason="needs the CUDA backend")
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("precision,members", [("f32", 1), ("f32", 4), ("f64", 1), ("f64", 4)])
def test_cuda_ensemble_publishes_from_the_clipped_prior(members, axis, precision):
    """A zero syndrome on one member gives the bounded prior, and the SECS row of a failed shot is made from it. Positive
    priors at the edge fail every other target.
    """
    pcm, _, syndromes = sampled_problem(_SAMPLE)
    rows = np.vstack([np.zeros((1, pcm.shape[0]), np.uint8), syndromes[syndromes.any(axis=1)][:3]])
    bits = pcm.shape[1]
    options = dict(precision=precision, channel_llrs=[HUGE[precision]] * bits, max_iterations=6,
                   ensemble_size=members, seed=3, axes=[axis], failure_aggregate="combined")
    gpu = EnsembleBpDecoder(pcm, backend="cuda", collect_posteriors=True, **options)
    gpu.batch_decode(rows)
    published = _bounded(np.asarray(gpu.batch_posteriors).reshape(len(rows), bits), precision)
    np.testing.assert_array_equal(published[0], np.full(bits, BOUND[precision] / 2))
    if members > 2:
        cpu = EnsembleBpDecoder(pcm, **options)
        for shot in range(1, len(rows)):
            cpu.decode(rows[shot])
            assert cpu.last_selected_member == -1
            np.testing.assert_array_equal(published[shot], np.asarray(cpu.last_aggregate_llrs, np.float64))


@pytest.mark.parametrize("schedule", SCHEDULES)
@pytest.mark.parametrize("precision", TYPES)
def test_a_posterior_of_zero_decides_one(schedule, precision):
    """Two bits of equal prior in one unsatisfied check: each message cancels the prior of its bit."""
    decoder = ldpc.BpDecoder([[1, 1]], channel_probs=[0.1, 0.1], max_iterations=1, schedule=schedule,
                             min_sum_normalization=1.0, precision=precision)
    assert list(decoder.decode([1])) == [1, 1]
    assert list(decoder.log_prob_ratios) == [0.0, 0.0] and not decoder.converged


@pytest.mark.parametrize("schedule", ["Flooding", "SingleScanFlooding"])
def test_posteriors_grow_past_a_fixed_ceiling_unless_a_clamp_is_named(schedule):
    """Flooding adds to the LLRs of a trapped shot in every iteration, and they are published as they are."""
    pytest.importorskip("stim")
    model = raw_matrices(circuit("bb72_uniform_d6_p1e-3_x").detector_error_model())
    syndrome = np.zeros(model.check_matrix.shape[0], dtype=np.uint8)
    syndrome[[72, 99, 105, 141, 177, 180, 207, 213]] = 1
    trapped = {}
    for clamp in (None, 100.0):
        decoder = ldpc.BpDecoder(model.check_matrix, channel_probs=model.channel_probs, max_iterations=20,
                                 schedule=schedule, precision="f64", **({} if clamp is None else {"_min_sum_clamp": clamp}))
        decoder.decode(syndrome)
        trapped[clamp] = decoder.log_prob_ratios[2230]
    assert trapped[100.0] < 250.0 < trapped[None]


@pytest.mark.parametrize("backend", ["scalar", *CUDA])
@pytest.mark.parametrize("precision", TYPES)
def test_products_of_ratios_are_clamped_and_keep_the_decision(backend, precision):
    """One bit in many checks, all with priors of 1e-12: the products of its ratios before and behind each check leave the
    range of a float32, and eight checks outvote six.
    """
    for degree, satisfied, iterations in ((12, 4, 30), (14, 6, 1)):
        syndrome = (np.arange(degree) >= satisfied).astype(np.uint8)
        decoder = ldpc.BpDecoder(shared_bit_matrix(degree), precision=precision, schedule="Flooding", max_iterations=iterations,
                                 check_update="ProductSumProbabilityRatios", channel_probs=[1e-12] * (degree + 1), backend=backend,
                                 **posteriors_of(backend))
        assert decoder.decode(syndrome)[0] == 1
        assert np.isfinite(np.asarray(decoder.log_prob_ratios, np.float64)).all()
