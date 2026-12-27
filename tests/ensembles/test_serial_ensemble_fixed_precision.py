"""The int16 and int8 message stores of an ensemble: the arithmetic, the codes of the priors, the counters and the width.

An int16 store runs under ``Force`` alone, and a scalar cap gives it the scalar kernel. ``test_ensemble_routes.py`` holds the
routes of a store to each other, and no test compares an integer store with a float one.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

import ldpc
from _helpers import (
    affinity_cores, batch_info, ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder,
    fixed_degree_matrix, force_or_skip, native_class, needs_int16_vector_object,
    node_lane_backends, process_scalar_capped, ran_node_lane, route_object_runs, runtime_worker_ceiling, sampled_syndromes)
from _subprocess import run_ldpc_python

H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
MODE, NODE_LANE = native.SerialEnsembleSimdMode, native.SerialEnsembleNodeLaneMode
POLICY, BACKEND = native.SerialEnsembleExecutionPolicy, native.SerialEnsembleBackend
CLASSES = (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder)
#: The largest code, and the codes of one unit of LLR at six fractional bits.
TOP, UNIT = 32767, 64


def _int16(matrix, llrs, cls=EnsembleBpDecoder, **options):
    return force_or_skip(cls, problem=matrix, channel_llrs=np.broadcast_to(np.asarray(llrs, dtype=float), matrix.shape[1]),
                         **dict(precision="i16", fractional_bits=6, ensemble_size=4, correction_limit=1, max_iterations=8,
                                seed=17, collect_statistics=True) | options)


def _layers(layers, rows, degree, seed):
    """Layers of ``rows`` rows without a common bit; two layers share all their bits."""
    rng, bits = np.random.default_rng(seed), rows * degree
    matrix = np.zeros((layers * rows, bits), dtype=np.uint8)
    for layer in range(layers):
        matrix[layer * rows + np.arange(bits) // degree, rng.permutation(bits)] = 1
    return matrix


# ---------------------------------------------------------------------------
# The rounds and the codes of the priors
# ---------------------------------------------------------------------------


def _saturated(value):
    return int(np.clip(value, -TOP, TOP))


def _member(matrix, priors, syndrome, order, rounds):
    """Oracle: a horizontal member in integers, one check after the other. A sum saturates, the later of two equal magnitudes
    is the least, a check of one bit sends 100, and a posterior of zero or less is a one."""
    checks = [np.flatnonzero(row).tolist() for row in matrix]
    posterior = [int(prior) for prior in priors]
    messages = {(check, bit): 0 for check, bits in enumerate(checks) for bit in bits}
    for done in range(1, rounds + 1):
        for check in order:
            incoming = {bit: _saturated(posterior[bit] - messages[check, bit]) for bit in checks[check]}
            least, second, winner = TOP, TOP, None
            for bit, message in incoming.items():
                if abs(message) <= least:
                    least, second, winner = abs(message), least, bit
                elif abs(message) <= second:
                    second = abs(message)
            odd = bool(syndrome[check]) ^ (sum(message <= 0 for message in incoming.values()) % 2 == 1)
            for bit, message in incoming.items():
                size = 100 * UNIT if len(incoming) == 1 else second if bit == winner else least
                old, messages[check, bit] = messages[check, bit], -size if odd != (message <= 0) else size
                posterior[bit] = _saturated(posterior[bit] + messages[check, bit] - old)
        row = np.array([value <= 0 for value in posterior], dtype=np.uint8)
        if np.array_equal(matrix @ row % 2, syndrome):
            return row, done, True
    return row, rounds, False


def _twins(gap):
    """Bits 0 and 1 have the same checks, and priors of 1 and 1 plus ``gap``."""
    matrix = fixed_degree_matrix(9, 12, 4, 21)
    matrix[:, 1] = matrix[:, 0]
    llrs = np.linspace(0.75, 2.5, 12)
    llrs[:2] = 1.0, 1.0 + gap
    return matrix, llrs


@pytest.mark.parametrize("twins", (False, True))
def test_the_rounds_are_those_of_an_independent_transcription(twins):
    """A shot that no member proves publishes member zero's row, and a shot of one candidate that candidate's. A prior that
    rounds to zero keeps one step of its sign. Twins whose priors differ by a quarter of a step run on the codes 64 and
    65."""
    matrix, llrs = fixed_degree_matrix(18, 30, 5, 31), np.random.default_rng(4).uniform(-3, 3, 30)
    if twins:
        matrix, llrs = _twins(1 / 256)
    matrix = np.vstack([matrix, np.eye(1, matrix.shape[1], 3, dtype=np.uint8)])  # and a check of one bit
    priors = np.rint(llrs * UNIT)
    assert twins or (priors == 0).any()
    priors[priors == 0] = np.sign(llrs[priors == 0])
    if twins:
        assert priors[0] == priors[1] == 64
        priors[1] = 65
    decoder = _int16(matrix, llrs, max_iterations=3)
    syndromes = sampled_syndromes(matrix, 64, rate=0.12, seed=12)
    failed = proved = 0
    for syndrome in syndromes[syndromes.any(axis=1)]:
        states = [_member(matrix, priors, syndrome, member.order, 3) for member in decoder.members]
        first = min((rounds for _row, rounds, converged in states if converged), default=None)
        candidates = [member for member, state in enumerate(states) if state[2] and state[1] == first]
        row = decoder.decode(syndrome)
        assert (decoder.converged, decoder.last_converged_member_mask) == (
            bool(candidates), sum(1 << member for member in candidates))
        if len(candidates) < 2:
            np.testing.assert_array_equal(row, states[candidates[0] if candidates else 0][0])
            failed, proved = failed + (not candidates), proved + len(candidates)
    assert failed and proved


#: The matrix, the priors, the bits that move and the codes that are clipped.
TWINS = {"a quarter of a step": (*_twins(1 / 256), 1, 0), "equal priors": (*_twins(0.0), 0, 0),
         "different checks": (fixed_degree_matrix(9, 12, 4, 21), _twins(1 / 256)[1], 0, 0),
         "past the top": (_twins(0.0)[0], np.array([900.0, 901.0] + [2.0] * 10), 1, 1)}


@pytest.mark.parametrize("case", TWINS)
def test_twins_with_different_priors_keep_different_codes(case):
    """Rounding would make them equal and tie them for good. Below the top one of the two moves down, and only the code that
    stays at the top counts as clipped."""
    matrix, llrs, moved, clipped = TWINS[case]
    decoder = _int16(matrix, llrs)
    decoder.batch_decode(sampled_syndromes(matrix, 64, seed=3), num_threads=2)
    counters = decoder.counters
    assert [counters[f"prior_rank_{name}"] for name in ("groups", "collisions", "groups_adjusted",
                                                        "bits_adjusted")] == [moved] * 4
    assert counters["quantised_prior_saturations"] == clipped


@pytest.mark.parametrize("axis", (H, V), ids=("horizontal", "vertical"))
def test_the_counters_of_clipped_values(axis):
    """Priors of 900 lie past the format, which ends at 512, and those of 1.5 inside. The count of posteriors needs the
    statistics. Where every member runs to its own end, it is the same in a batch, on one shot and on a team."""
    matrix = _layers(5, 64, 4, 3) if axis is H else _layers(5, 64, 4, 3).T
    bits, syndromes = matrix.shape[1], sampled_syndromes(matrix, 33, seed=41)
    syndromes[0] = 0

    def clipped(decoder):
        decoder.batch_decode(syndromes, num_threads=2)
        return decoder.counters["quantised_prior_saturations"], decoder.counters["saturated_member_posteriors"]

    options = dict(axes=[axis], layered=True, correction_limit=4)
    counted = _int16(matrix, 900.0, **options)
    priors, posteriors = clipped(counted)
    assert priors == bits and 0 < posteriors <= 32 * 4 * bits
    assert clipped(_int16(matrix, 900.0, **options, collect_statistics=False))[1] == 0
    assert clipped(_int16(matrix, 1.5, **options))[0] == 0
    floats = EnsembleBpDecoder(matrix, channel_llrs=[900.0] * bits, ensemble_size=4, collect_statistics=True, **options)
    assert clipped(floats) == (0, 0)
    counts = []
    for policy in (POLICY.ShotParallel, POLICY.PathParallelLatency):
        decoder = _int16(matrix, 900.0, **options, _execution_policy=policy)
        for row in syndromes[1:]:
            decoder.decode(row)
            counts.append(decoder.counters["saturated_member_posteriors"])
    assert counts[:32] == counts[32:] and sum(counts[:32]) == posteriors


@pytest.mark.parametrize("axis, schedule", [(H, "SerialHorizontalCheckwise"), (V, "SerialVerticalBitwise")])
@pytest.mark.parametrize("fractional_bits", (5, 6, 7, 8))
def test_one_member_is_the_int16_decoder_of_one_path(axis, schedule, fractional_bits):
    """With checks of one bit, which send a message of a fixed size."""
    matrix = np.array([[1, 0, 0, 1, 1, 1, 1], [1, 1, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 1, 1], [0, 1, 0, 0, 0, 1, 1],
                       [0, 1, 0, 0, 0, 0, 1], [0, 1, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0]], dtype=np.uint8)
    llrs = [-1.101513211225722, -2.998425130059836, -9.838764536399246, 18.50957443313051, 17.722028405467803,
            9.574873640796312, -13.528297120351507]
    member = native.SerialEnsembleMember(axis, range(7))
    shared = dict(max_iterations=5, fractional_bits=fractional_bits)
    ensemble = force_or_skip(EnsembleBpDecoder, problem=matrix, channel_llrs=llrs, members=[member], precision="i16",
                             **shared)
    single = ldpc.BpDecoder(matrix, channel_llrs=llrs, precision="i16", schedule=getattr(ldpc.BpSchedule, schedule),
                            **shared)
    for syndrome in np.random.default_rng(6).integers(0, 2, (40, 7), dtype=np.uint8):
        np.testing.assert_array_equal(ensemble.decode(syndrome), single.decode(syndrome))
        assert (ensemble.converged, ensemble.iter) == (single.converged, single.iter)


# ---------------------------------------------------------------------------
# Where the store runs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", CLASSES)
def test_an_int16_store_needs_force_or_a_scalar_cap(cls):
    """Under the cap every mode is the same decoder, also with one member, which is then no float decode."""
    matrix = fixed_degree_matrix(10, 16, 4, 5)
    syndromes = sampled_syndromes(matrix, 24, rate=0.08, seed=3)
    options = dict(problem=matrix, channel_probs=np.linspace(0.02, 0.45, 16), precision="i16", max_iterations=5)
    if not process_scalar_capped():
        for mode in (MODE.Off, MODE.Auto):
            with pytest.raises(RuntimeError, match="int16 message precision requires simd_mode"):
                cls(**options, ensemble_size=2, _simd_mode=mode)
    with pytest.raises(RuntimeError, match="single-axis member set"):
        cls(**options, ensemble_size=2, _simd_mode=MODE.Force, axes=[H, V])
    for members in (1, 4):
        published = []
        for mode in (MODE.Off, MODE.Auto, MODE.Force):
            decoder = cls(**options, ensemble_size=members, backend="scalar", _simd_mode=mode)
            rows = [np.asarray(part).tobytes() for part in batch_info(decoder, syndromes, 1)]
            published.append((rows, repr(decoder.quantization), decoder.precision, decoder.fractional_bits))
        assert published[0] == published[1] == published[2]
        assert published[0][1] != "None" and published[0][2] == "i16"


@pytest.mark.parametrize("cls", CLASSES)
@pytest.mark.parametrize("axis", (H, V), ids=("horizontal", "vertical"))
def test_a_native_float64_class_decodes_the_same_int16_store(cls, axis):
    """Its repair reads float64 posteriors, so a repaired row is compared by its proof. The node lane of the store belongs to
    float32, and the float64 class says so."""
    matrix = fixed_degree_matrix(16, 28, 4, 51)
    syndromes = sampled_syndromes(matrix, 48, rate=0.08, seed=52)
    probs = np.linspace(0.1, 0.3, 28).tolist()
    single = force_or_skip(cls, problem=matrix, channel_probs=probs, precision="i16", fractional_bits=6, axes=[axis],
                           ensemble_size=4, correction_limit=1, max_iterations=3, seed=17)
    double = native_class(cls, "f64")(
        matrix, channel_probs=probs, axes=[axis], ensemble_size=4, correction_limit=1, max_iterations=3, seed=17,
        simd_mode=MODE.Force,
        collect_statistics=True, message_precision=native.SerialEnsembleMessagePrecision.Int16, message_frac_bits=6)
    left, right = (list(map(np.asarray, batch_info(decoder, syndromes, 2))) for decoder in (single, double))
    proved = left[2] == 1
    assert 0 < proved.sum() < len(syndromes)
    np.testing.assert_array_equal(left[0][proved], right[0][proved])
    for one, other in zip(left[1:], right[1:], strict=True):
        np.testing.assert_array_equal(one, other)
    if cls is EnsembleBpDecoder:
        np.testing.assert_array_equal(left[0], right[0])
    else:
        np.testing.assert_array_equal(right[0] @ matrix.T % 2, syndromes)
    if axis is H:
        double.decode(syndromes[0])
        assert double.counters["node_lane_decline_reason"] == (
            "the int16 message store's node-lane objects serve the float32 lane; an f64 int16 ensemble keeps the integer member team")


PADDING = "post-degree-sort node-lane padding exceeds the adoption ceiling"
DISABLED = "the batch-one node-lane backend is disabled by configuration"


@needs_int16_vector_object
@pytest.mark.parametrize("policy", (POLICY.ShotParallel, POLICY.PathParallelLatency), ids=("shot", "team"))
@pytest.mark.parametrize("matrix, layered, mode, reason", [
    (_layers(4, 128, 4, 3), True, NODE_LANE.Auto, ""), (_layers(16, 30, 4, 3), True, NODE_LANE.Auto, ""),
    (_layers(4, 128, 4, 3), True, NODE_LANE.Off, DISABLED), (fixed_degree_matrix(24, 40, 4, 31), False, NODE_LANE.Auto,
                                                             PADDING),
    (fixed_degree_matrix(40, 160, 37, 37), True, NODE_LANE.Auto, PADDING)],
    ids=("wide layers", "layers below two registers", "off", "random members", "rows of 37 bits"))
def test_the_kernel_of_one_int16_shot(matrix, layered, mode, reason, policy):
    """Little padding is enough for a node lane, where a float32 one also needs layers of two registers. Elsewhere rows of
    sixteen bits and more run on the kernel of an edge row, and shorter ones on the scalar member."""
    try:
        decoder = _int16(matrix, 1.2, layered=layered, _node_lane_mode=mode, _execution_policy=policy)
    except RuntimeError as error:
        if "requires a build with OpenMP" not in str(error):
            raise
        pytest.skip(str(error))
    row = sampled_syndromes(matrix, 1, rate=0.04, seed=11)
    decoder.batch_decode(row, num_threads=4)
    counters = decoder.counters
    kernel = counters["selected_backend"], counters["selected_vector_width"]
    assert counters["node_lane_decline_reason"] == reason
    if not reason:
        assert ran_node_lane(counters, "i16"), kernel
    elif matrix.shape == (40, 160) and not process_scalar_capped():
        assert kernel == ((BACKEND.Neon, 8) if ldpc.simd_backend() == "neon" else (BACKEND.Avx2, 16))
    else:
        assert kernel == (BACKEND.Scalar, 1)
    if policy is POLICY.PathParallelLatency:
        assert counters["effective_workers"] == counters["effective_workers_min"] == min(4, runtime_worker_ceiling())
    decoder.batch_decode(np.tile(row, (40, 1)), num_threads=1)
    assert decoder.counters["selected_backend"] not in node_lane_backends()  # they decode one shot at a time


def test_the_vertical_wave_of_an_int16_store():
    """Layered vertical members run it under each cap, and a scalar cap takes it away. Random members have short waves, and
    run the scalar kernel in integers."""
    layers, random = _layers(4, 128, 5, 11).T, fixed_degree_matrix(24, 40, 4, 33)

    def kernel(matrix, **options):
        decoder = _int16(matrix, 900.0, axes=[V], **options)
        decoder.decode(sampled_syndromes(matrix, 1, rate=0.08, seed=31)[0])
        assert decoder.counters["quantised_prior_saturations"] == matrix.shape[1]
        return decoder.counters["selected_backend"], decoder.counters["selected_vector_width"]

    assert kernel(layers, layered=True, backend="scalar") == kernel(random) == (BACKEND.Scalar, 1)
    waves = {"avx512": (BACKEND.Avx512, 16), "avx2": (BACKEND.Avx2, 16), "neon": (BACKEND.Neon, 8)}
    runs = [cap for cap in waves if route_object_runs(cap, family="bp", precision="i16", route="vertical_wave")]
    if not runs:
        pytest.skip("no int16 vertical wave object on this build or CPU")
    assert kernel(layers, layered=True) == waves[runs[0]]
    for cap in runs:
        assert kernel(layers, layered=True, backend=cap) == waves[cap]


# ---------------------------------------------------------------------------
# The width of an integer tile (AVX-512 hosts that report their caches)
# ---------------------------------------------------------------------------

#: A child decodes 65 shots on a banded graph, whose row r has the bits 2r to 2r+5, and prints the width of each call. A call
#: is a number of threads, and whether the decoder is built on one CPU, which bounds the workers it ever runs.
_WIDTHS = r"""
import json, os, sys
import numpy as np
import ldpc
from _helpers import ensemble_native

precision, axis, bits, calls = json.loads(sys.argv[1])
rows = np.sort((2 * np.arange(bits // 2)[:, None] + np.arange(6)) % bits, axis=1)
pcm = ldpc.PCM(bits // 2, bits, list(range(0, 3 * bits + 1, 6)), rows.ravel().tolist())
columns = np.random.default_rng(71).integers(0, bits, size=65)
syndromes = np.ascontiguousarray([(rows == column).any(axis=1) for column in columns], dtype=np.uint8)
cpus, widths = os.sched_getaffinity(0), []
for threads, on_one_cpu in calls:
    os.sched_setaffinity(0, {min(cpus)} if on_one_cpu else cpus)
    decoder = ldpc._EnsembleBpDecoder(
        pcm, channel_llrs=[1.1] * bits, ensemble_size=2, max_iterations=2, precision=precision, axes=[axis],
        _simd_mode=ensemble_native.SerialEnsembleSimdMode.Force, collect_statistics=True)
    os.sched_setaffinity(0, cpus)
    decoder.batch_decode(syndromes, num_threads=threads)
    widths.append(decoder.counters["selected_vector_width"])
print(json.dumps(widths))
"""
WIDEST = {"i16": 32, "i8": 64}
#: The L3 bytes a bit at which half of the workers keep the widest tile and all of them do not, on 32 MiB of L3.
TEAMS = {("i8", "horizontal", 4): 600, ("i8", "horizontal", 8): 900, ("i8", "vertical", 4): 900, ("i8", "vertical", 8): 1800,
         ("i16", "vertical", 4): 1200, ("i16", "vertical", 8): 2400}
stores = pytest.mark.parametrize("precision, axis", [("i8", "horizontal"), ("i8", "vertical"), ("i16", "vertical")])


def _cache_bytes(level):
    try:
        size = Path(f"/sys/devices/system/cpu/cpu0/cache/index{level}/size").read_text()
        return int(size.strip().rstrip("K")) * 1024
    except (OSError, ValueError):
        pytest.skip("this host does not report the sizes of its caches")


def _widths(precision, axis, bits, *calls, cpus=()):
    """The widths of the calls, each a number of threads or ``(threads, built on one CPU)``."""
    narrow = "serial_ensemble_avx2" if precision == "i16" else "simd_executor_avx2"
    if ldpc._core._route_object_probes().get(narrow, (False, False)) != (True, True) or ldpc.simd_backend() != "avx512":
        pytest.skip("one width of integer tiles runs here")
    calls = [call if isinstance(call, tuple) else (call, False) for call in calls]
    environment = {name: value for name, value in os.environ.items() if name != "OMP_NUM_THREADS"}
    completed = run_ldpc_python(_WIDTHS, args=(json.dumps([precision, axis, bits, calls]),), env=environment,
                                cpu_affinity=cpus,
                                timeout=600)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _l3_domains():
    """One CPU of each core that this process may use, by the L3 cache they share."""
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("these cells read the affinity mask and the L3 domains of Linux")
    domains = {}
    for cpu, *_siblings in affinity_cores(os.sched_getaffinity(0)):
        try:
            shared = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list").read_text().strip()
        except OSError:
            pytest.skip("this host does not report its L3 domains")
        domains.setdefault(shared, []).append(cpu)
    return list(domains.values())


@stores
def test_a_tile_narrows_where_it_crowds_the_l3(precision, axis):
    """Every graph here takes at least 188 bytes a bit at the widest tile."""
    fits, crowds = (_widths(precision, axis, bits, 1)[0] for bits in (1024, _cache_bytes(3) // 150))
    assert (fits, crowds) == (WIDEST[precision], WIDEST[precision] // 2)


def test_a_horizontal_int16_tile_fits_four_l2_or_half_the_l3():
    """It takes 256 bytes a bit at 32 lanes."""
    l2, l3 = _cache_bytes(2), _cache_bytes(3)
    if l3 < 10 * l2:
        pytest.skip("half this L3 is not five L2s")
    assert [_widths("i16", "horizontal", hot // 256, 1)[0] for hot in (5 * l2, l3 // 2 + 256 * 64)] == [32, 16]


@pytest.mark.parametrize("precision, axis, workers", sorted(TEAMS))
def test_the_workers_of_one_l3_share_it(precision, axis, workers):
    """Half of them keep the widest tile and all of them do not. Four in each of two domains count as four."""
    domains, bits = _l3_domains(), _cache_bytes(3) // TEAMS[precision, axis, workers]
    domain = next((cores for cores in domains if len(cores) >= workers), None)
    if domain is None:
        pytest.skip(f"needs {workers} cores on one L3 domain")
    half, whole = _widths(precision, axis, bits, workers // 2, workers, cpus=domain[:workers])
    if half != WIDEST[precision]:
        pytest.skip("this host's L3 narrows half the workers at this size")
    assert whole == half // 2
    pairs = [cores[:4] for cores in domains if len(cores) >= 4]
    if workers == 8 and len(pairs) > 1:
        assert _widths(precision, axis, bits, 8, cpus=pairs[0] + pairs[1]) == [half]


@stores
def test_workers_that_do_not_run_are_not_charged(precision, axis):
    """Eight threads on a decoder that was built on one CPU, and the second threads of cores that have too little work."""
    domains = _l3_domains()
    if sum(map(len, domains)) >= 8:
        one, eight, capped = _widths(precision, axis, _cache_bytes(3) // 600, 1, 8, (8, True))
        assert eight == one or capped == one == WIDEST[precision]
    siblings = {core[0]: core[:2] for core in affinity_cores(os.sched_getaffinity(0)) if len(core) > 1}
    four = next((cores[:4] for cores in domains if len(cores) >= 4 and set(cores[:4]) <= set(siblings)), None)
    if four is None:
        pytest.skip("needs four cores of two threads on one L3 domain")
    cores, threads = _widths(precision, axis, _cache_bytes(3) // TEAMS[precision, axis, 8], 4, 8,
                             cpus=[cpu for core in four for cpu in siblings[core]])
    assert cores == threads
