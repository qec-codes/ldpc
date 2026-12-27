"""The chunks of a batch, the memory they take, and the counters of the tiles.

``Force`` and ``Auto`` decode a batch chunk by chunk, each chunk in tiles of as many shots as a vector has lanes. A budget
bounds the bytes of a chunk, and so does the memory that is left. ``test_ensemble_routes.py`` holds the rows.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
import pytest

import ldpc
from _circuits import sampled_problem
from _helpers import (
    batch_info, cross_shot_widths, ensemble_native as native, EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder,
    fixed_degree_matrix, force_or_skip, is_neon_build, layered_pcm, narrow_cross_shot_object_runs, omp_worker_budget,
    runtime_worker_ceiling, skip_below_team_width, skip_below_worker_floor, skip_without_forced_simd,
    skip_without_narrow_cross_shot_object, tile_width, tiles)
from _subprocess import run_ldpc_python

core = ldpc._core
H = native.SerialEnsembleAxis.HorizontalChecks
OFF = native.SerialEnsembleSimdMode.Off
POLICY = native.SerialEnsembleExecutionPolicy
BUDGET = native.SerialEnsembleChunkByteBudget
MIB = 1 << 20

#: Bits of one check each: a shot is large, and a round is cheap. Bits of one prior fail in it. Its rows of 32 entries and
#: those of the first bits of the surface code, 37, are short enough for the lanes of ``Auto`` on NEON.
CHECKS, BITS = 256, 8192
SURFACE_CHECKS, SURFACE_BITS = 120, 1500
WIDE = np.zeros((CHECKS, BITS), dtype=np.uint8)
WIDE[np.arange(BITS) % CHECKS, np.arange(BITS)] = 1
SPREAD = np.linspace(0.01, 0.05, BITS)


def _one_detection(shots, checks=CHECKS):
    syndromes = np.zeros((shots, checks), dtype=np.uint8)
    syndromes[:, 0] = 1
    return syndromes


# ---------------------------------------------------------------------------
# The bytes of a shot and the shots of a chunk
# ---------------------------------------------------------------------------


def _shot_bytes(members, bits, checks, rows, scalar=4):
    """Oracle: the posterior rows that are stored; each member's decisions, its rounds and two flags; the aggregate of a
    failed shot; the syndrome; and the state of a correction limit of one."""
    return rows * bits * scalar + members * ((bits + 7) // 8 + 6) + bits * scalar + checks + 13


@pytest.mark.parametrize("precision, scalar", [("f32", 4), ("f64", 8)])
@pytest.mark.parametrize("statistics", (True, False))
def test_a_chunk_holds_the_shots_of_the_budget(precision, scalar, statistics):
    """In whole tiles of eight, at most 32 a worker. The posteriors of all members are stored with statistics, else those of
    the two that a failed shot hands on."""
    members = 64
    price = _shot_bytes(members, BITS, CHECKS, members if statistics else 2, scalar)
    chunk = min(64 * MIB // price, 8 * core.SERIAL_ENSEMBLE_SPAN_TARGET_TILES) // 8 * 8
    if statistics:
        assert core.serial_ensemble_chunk_per_shot_bytes(members, BITS, CHECKS, 1, scalar_bytes=scalar) == price
        assert core.serial_ensemble_chunk_capacity(1, members, BITS, CHECKS, 1, scalar_bytes=scalar,
                                                   chunk_byte_budget=BUDGET.Default) == chunk
    decoder = force_or_skip(EnsembleBpDecoder, problem=WIDE, channel_probs=0.05, precision=precision, ensemble_size=members,
                            max_iterations=1, collect_statistics=statistics, _chunk_byte_budget=BUDGET.Default)
    for shots, chunks in ((chunk, [chunk]), (chunk + 1, [chunk, 1]), (2 * chunk + 5, [chunk, chunk, 5])):
        decoder.batch_decode(_one_detection(shots), num_threads=1)
        counters = decoder.counters
        assert counters["executed_chunks"] == len(chunks)
        if statistics:
            width = counters["selected_vector_width"]
            assert list(counters["executed_chunk_shots"]) == chunks
            assert counters["dense_tiles"] == sum(tiles(part, width) for part in chunks)
            assert (counters["adopted_shots"], counters["scalar_fallback_shots"]) == (shots, 0)
    # What the decoder keeps is the block of one chunk, without room for an aggregate of every shot.
    assert chunk * (price - (BITS * scalar + CHECKS + 13)) <= decoder.cross_shot_dense_state_bytes < chunk * price


def test_the_budgets_and_the_ceiling():
    """The surface code of distance 5 with 16 members on 16 workers, where a budget decides; the throughput budget is the
    default. A chunk with less than a tile a worker grows, at most to 256 MiB."""
    shape = dict(ensemble_size=16, bit_count=1949, check_count=120, correction_limit=1)
    price = _shot_bytes(16, 1949, 120, 16)
    capacity = core.serial_ensemble_chunk_capacity
    assert (core.SERIAL_ENSEMBLE_MAX_CHUNK_BYTES, core.SERIAL_ENSEMBLE_THROUGHPUT_CHUNK_BYTES,
            core.SERIAL_ENSEMBLE_FORCE_CHUNK_BYTE_CEILING) == (64 * MIB, 192 * MIB, 256 * MIB)
    assert capacity(16, **shape, chunk_byte_budget=BUDGET.Default) == 64 * MIB // price // 8 * 8 == 488
    assert capacity(16, **shape, chunk_byte_budget=BUDGET.Throughput) == 192 * MIB // price // 8 * 8 == capacity(16, **shape)
    large = _shot_bytes(64, BITS, CHECKS, 64)
    grown = capacity(32, 64, BITS, CHECKS, 1, chunk_byte_budget=BUDGET.Default)
    assert grown == 256 * MIB // large // 8 * 8 > 64 * MIB // large


def test_a_double_costs_eight_bytes_a_lane():
    shape = dict(ensemble_size=4, bit_count=512, check_count=256, edge_count=3072, correction_limit=2, vector_width=8)
    worker = [core.serial_ensemble_worker_state_bytes(**shape, span_capacity=32, scalar_bytes=size) for size in (4, 8)]
    assert worker[1] - worker[0] >= 4 * 8 * (512 + 3072) * 4
    assert worker[0] == core.serial_ensemble_worker_state_bytes(**shape, span_capacity=32)
    surplus = [core.serial_ensemble_async_cohort_extra_bytes(**shape, stream_count=32, thread_count=16, shot_count=1024,
                                                             scalar_bytes=size) for size in (4, 8)]
    assert surplus[0] < surplus[1]


def test_a_rerun_of_failed_shots_takes_no_place_in_a_chunk():
    """The aggregate over all rounds needs a second decode of the failed shots, which runs in a block of its own."""
    def capacity(members, extra):
        return core.serial_ensemble_chunk_capacity(1, members, BITS, CHECKS, 1, extra_bytes_per_shot=extra,
                                                   chunk_byte_budget=BUDGET.Default)
    members = next(m for m in range(3, 65) if capacity(m, 4 * BITS) < capacity(m, 0))
    chunk = capacity(members, 0)
    decoder = force_or_skip(EnsembleBpLsdDecoder, problem=WIDE, channel_probs=0.05, precision="f32", ensemble_size=members,
                            max_iterations=1, collect_statistics=True, _chunk_byte_budget=BUDGET.Default,
                            failure_aggregate="both", llr_history="final")
    decoder.batch_decode(_one_detection(2 * chunk + 3), num_threads=1)
    assert list(decoder.counters["executed_chunk_shots"]) == [chunk, chunk, 3]


def test_an_int8_chunk_leaves_room_for_one_group_of_reruns():
    """A group takes at most a sixteenth of the budget. The least posteriors of two members take two planes of a shot."""
    members, budget = 64, 64 * MIB
    price = members * BITS + members * 5
    group = budget // 16 // (members * BITS + CHECKS) * (members * BITS + CHECKS)
    expected = {("first_two", "final"): budget // price, ("both", "final"): (budget - group) // price,
                ("first_two", "round_minimum"): budget // (price + 2 * (BITS + 1))}
    for (aggregate, history), chunk in expected.items():
        decoder = EnsembleBpLsdDecoder(WIDE, channel_probs=0.05, precision="i8", ensemble_size=members, max_iterations=1,
                                       collect_statistics=True, failure_aggregate=aggregate, llr_history=history,
                                       _chunk_byte_budget=BUDGET.Default)
        if decoder._int8_cross_shot_width <= 1:
            pytest.skip("no vector int8 cross-shot engine is reachable here")
        decoder.batch_decode(_one_detection(chunk + 3), num_threads=1)
        assert list(decoder.counters["executed_chunk_shots"]) == [chunk, 3], (aggregate, history)


@pytest.mark.parametrize("batch", (192, 512))
def test_a_starved_chunk_grows_to_a_tile_a_worker(batch):
    """The model of BB72 with 16 members on 16 workers: 64 MiB hold fewer tiles than workers. One batch is one chunk, the
    other needs full chunks and a tail."""
    _skip_where_the_memory_is_short()
    workers = members = 16
    skip_below_worker_floor(workers, needs="the chunk of sixteen workers")
    pcm, priors, rows = sampled_problem("bb72_uniform_d6_p1e-3_xz")
    capacity = 256 * MIB // _shot_bytes(members, pcm.shape[1], len(pcm), members) // 8 * 8
    decoder = force_or_skip(EnsembleBpDecoder, problem=pcm, channel_probs=priors, precision="f32", ensemble_size=members,
                            axes=[H], max_iterations=5, collect_statistics=True, _execution_policy=POLICY.ShotParallel,
                            _chunk_byte_budget=BUDGET.Default)
    decoder.batch_decode(np.ascontiguousarray(rows[:batch]), num_threads=workers)
    counters = decoder.counters
    full, tail = divmod(batch, capacity)
    executed = list(counters["executed_chunk_shots"])
    assert executed == [capacity] * full + [tail] and (full == 0) == (batch == 192)
    # Beyond the physical cores a team keeps the second thread of a core only where one L3 cache holds every worker's lanes.
    l3 = os.sysconf("SC_LEVEL3_CACHE_SIZE") if "SC_LEVEL3_CACHE_SIZE" in getattr(os, "sysconf_names", ()) else 0
    if l3 > workers * 8 * 4 * (pcm.shape[1] + int(pcm.sum())):
        pytest.skip("this host's L3 may hold the lanes of sixteen workers")
    granted = min(omp_worker_budget(), int(core._runtime_cpu_budget()[1]) or workers)
    busy = [min(workers, tiles(shots, tile_width()), granted) for shots in executed]
    assert (counters["effective_workers"], counters["effective_workers_min"]) == (max(busy), min(busy))


# ---------------------------------------------------------------------------
# The floor of ``Force``, and thin calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", (EnsembleBpDecoder, EnsembleBpLsdDecoder, EnsembleBpOsdDecoder))
@pytest.mark.parametrize("precision", ("f32", "f64"))
def test_force_below_its_floor_runs_the_loop_over_shots(cls, precision):
    """Zero shots do not count. The counters name the kernel of the loop, which is the edge kernel on rows of ten bits, and
    the reason, with statistics only."""
    pcm = fixed_degree_matrix(12, 40, 10, np.random.default_rng(5))
    floor = core.SERIAL_ENSEMBLE_FORCE_ACTIVE_LANE_FLOOR
    options = dict(problem=pcm, channel_probs=0.1, precision=precision, ensemble_size=4, max_iterations=3)
    counted = dict(options, collect_statistics=True, _execution_policy=POLICY.ShotParallel)
    forced, loop = force_or_skip(cls, **counted), cls(**counted, _simd_mode=OFF)
    edge = ldpc.BpDecoder(pcm, channel_probs=0.1, precision=precision, schedule=ldpc.BpSchedule.SerialHorizontalCheckwise)
    below = "the active lane count is below the forced SIMD floor"
    for active in {1, floor - 1, floor, floor + 1} - {0}:
        rows = np.concatenate([_one_detection(active, 12), np.zeros((2 * floor, 12), dtype=np.uint8)])
        for decoder in (forced, loop):
            decoder.batch_decode(rows, num_threads=1)
        counters, single = forced.counters, loop.counters
        kernel = counters["selected_backend"], counters["selected_vector_width"]
        assert counters["zero_syndrome_fastpath_shots"] == 2 * floor
        if active < floor:
            assert kernel == (single["selected_backend"], single["selected_vector_width"])
            assert kernel[1] == max(1, edge._serial_horizontal_edge_simd_width)
            assert (counters["adopted_shots"], counters["scalar_fallback_shots"]) == (0, active)
            assert counters["dense_tiles"] == counters["tile_iterations"] == counters["active_lane_iterations"] == 0
        else:
            assert kernel[0] is not native.SerialEnsembleBackend.Scalar and kernel[1] in cross_shot_widths(precision)
            assert (counters["adopted_shots"], counters["scalar_fallback_shots"]) == (active, 0)
            assert counters["dense_tiles"] == tiles(active, kernel[1])
        assert counters["auto_fallback_reason"] == (below if active < floor else "")
        assert single["auto_fallback_reason"] == "" and single["executed_chunks"] == single["effective_workers"] == 0
    reasons = {}
    quiet, auto = force_or_skip(cls, **options), cls(**options, collect_statistics=True)
    for name, decoder in dict(forced=forced, quiet=quiet, auto=auto).items():
        decoder.decode(rows[0])
        reasons[name] = decoder.counters["auto_fallback_reason"]
    assert reasons == dict(forced=below, quiet="", auto="single-shot decode does not use cross-shot SIMD")


@pytest.mark.parametrize("precision", ("f32", "f64"))
def test_a_thin_call_of_long_rows_runs_on_the_cohort_and_not_in_tiles(precision):
    """Sixteen shots of BB72's model on two workers leave most lanes of a tile empty. One f32 shot fills NEON's."""
    skip_below_team_width(2, needs="the asynchronous member cohort")
    if core._one_worker_a_core(2) < 2:
        pytest.skip("the asynchronous member cohort runs one worker a physical core and this process has one")
    skip_without_narrow_cross_shot_object("the rule for long rows")
    pcm, priors, rows = sampled_problem("bb72_uniform_d6_p1e-3_xz")
    rows = np.ascontiguousarray(rows[rows.any(axis=1)][:16])
    published = []
    for policy in (POLICY.ShotParallel, POLICY.AsyncMemberCohort):
        decoder = EnsembleBpDecoder(pcm, channel_probs=priors, ensemble_size=2, max_iterations=30, seed=7,
                                    precision=precision, collect_statistics=True, _execution_policy=policy)
        published += [[np.asarray(part).tobytes() for part in batch_info(decoder, rows, 2)], decoder.counters]
    tile_rows, tile, cohort_rows, cohort = published
    whole = precision == "f32" and is_neon_build()
    reason, *ran = (("one shot fills the 128-bit registers", POLICY.ShotParallel, 0) if whole else
                    ("a thin call gives each worker", POLICY.AsyncMemberCohort, 16))
    assert tile["adopted_shots"] == 0 and tile["auto_fallback_reason"].startswith(reason)
    assert [cohort["selected_execution_policy"], cohort["adopted_shots"]] == ran
    assert tile_rows == cohort_rows


# ---------------------------------------------------------------------------
# The rounds of the members
# ---------------------------------------------------------------------------


def test_the_counted_rounds_of_members():
    """The loop runs all members round by round and stops them at the cutoff. A tile runs one member after the other, so it
    runs rounds past the cutoff; the count of them is the difference. No count depends on the workers."""
    pcm = layered_pcm()
    errors = np.random.default_rng(8675309).random((96, pcm.shape[1])) < 0.15
    rows = np.ascontiguousarray(errors @ pcm.T % 2, dtype=np.uint8)
    options = dict(problem=pcm, channel_probs=0.05, precision="f32", ensemble_size=16, correction_limit=1, max_iterations=8,
                   seed=24301, _execution_policy=POLICY.ShotParallel)
    forced = force_or_skip(EnsembleBpDecoder, **options, collect_statistics=True)
    loop = EnsembleBpDecoder(**options, collect_statistics=True, _simd_mode=OFF)
    quiet = force_or_skip(EnsembleBpDecoder, **options)

    def rounds(decoder, threads):
        decoder.batch_decode(rows, num_threads=threads)
        return decoder.counters["total_member_rounds"], decoder.counters["post_cutoff_member_rounds"]

    (needed, none), (total, wasted) = rounds(loop, 1), rounds(forced, 1)
    assert none == 0 < needed and wasted == total - needed > 0
    assert {rounds(forced, threads) for threads in (2, 4, 8)} == {(total, wasted)}
    assert rounds(quiet, 1) == (0, 0)


# ---------------------------------------------------------------------------
# The memory that is left
# ---------------------------------------------------------------------------

#: A child decodes a batch with little address space left (RLIMIT_AS), which is what the library reads, and then without the
#: limit on a new decoder. A first batch before the limit makes the decoder's threads and its first block.
_LIMITED = r"""
import hashlib, json, resource, sys
import numpy as np
import ldpc
from _circuits import sampled_problem
from _helpers import batch_info, ensemble_native

case = json.loads(sys.argv[1])
if case["graph"] == "surface":
    pcm, probs, rows = sampled_problem("surface_uniform_d5_x_p1e-3")
    pcm, probs = pcm[:, :case["bits"]].copy(), probs[:case["bits"]]
    batch = np.ascontiguousarray(np.resize(rows[rows.any(axis=1)], (case["shots"], len(pcm))))
else:
    from test_serial_ensemble_simd import SPREAD, WIDE as pcm
    probs = SPREAD if case["graph"] == "wide" else 0.05
    batch = (np.random.default_rng(7).random((case["shots"], len(pcm))) < 0.3).astype(np.uint8)

def make():
    return getattr(ldpc, case["decoder"])(
        pcm, channel_probs=probs, max_iterations=1, seed=24301,
        _simd_mode=getattr(ensemble_native.SerialEnsembleSimdMode, case["mode"]), **case["options"])

def status(key):
    with open("/proc/self/status") as lines:
        return next(int(line.split()[1]) * 1024 for line in lines if line.startswith(key))

def digest(info):
    return hashlib.sha256(b"".join(np.ascontiguousarray(np.asarray(part)).tobytes() for part in info)).hexdigest()

threads = case["threads"]
decoder = make()
decoder.batch_decode(np.ascontiguousarray(np.resize(batch, (case["first"], len(pcm)))), num_threads=threads)
if threads > 1:
    make().batch_decode(batch[:4096], num_threads=threads)
result = dict(held=[getattr(decoder, "cross_shot_dense_state_bytes", None)])  # the repair classes have none
limits = resource.getrlimit(resource.RLIMIT_AS)
resource.setrlimit(resource.RLIMIT_AS, (status("VmSize:") + case["left"], limits[1]))
with open("/proc/self/clear_refs", "w") as refs:
    refs.write("5")  # the peak starts anew
before = status("VmRSS:")
published = batch_info(decoder, batch, num_threads=threads)
result.update(peak=status("VmHWM:") - before, output=sum(np.asarray(part).nbytes for part in published))
resource.setrlimit(resource.RLIMIT_AS, limits)
limited = digest(published)
del published
result["held"].append(getattr(decoder, "cross_shot_dense_state_bytes", None))
reference = make()
result.update(kept=status("VmRSS:") - before, same=limited == digest(batch_info(reference, batch, num_threads=threads)))
for name, owner in (("chunks", decoder), ("reference_chunks", reference)):
    result[name] = list(owner.counters["executed_chunk_shots"])
result.update(executed=decoder.counters["executed_chunks"], reason=str(decoder.counters["auto_fallback_reason"]),
              width=int(reference.counters["selected_vector_width"]))
print(json.dumps(result))
"""


def _skip_where_the_memory_is_short():
    """A call may take half of what is left, and of that the part of its CPUs in the machine's."""
    if not sys.platform.startswith("linux"):
        pytest.skip("the memory that is left is read from Linux procfs")
    available = next(int(line.split()[1]) * 1024 for line in pathlib.Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    if available // 2 // -(-os.cpu_count() // len(os.sched_getaffinity(0))) < 1024 * MIB:
        pytest.skip("less than 1 GiB of the memory that is left is for this process")


def _limited(shots, left, *, threads=1, first=8, decoder="_EnsembleBpDecoder", mode="Auto", graph="surface", cpus=(),
             **options):
    """What the child read, which has the same rows with ``left`` bytes and with all."""
    skip_without_forced_simd()
    _skip_where_the_memory_is_short()
    if any(name in os.environ.get("LD_PRELOAD", "") for name in ("asan", "tsan")):
        pytest.skip("a sanitizer's own mappings take the address space that is left")
    case = dict(shots=shots, left=left, threads=threads, first=first, decoder=decoder, mode=mode, graph=graph,
                bits=SURFACE_BITS, options=dict(ensemble_size=64, precision="f32") | options)
    completed = run_ldpc_python(_LIMITED, args=(json.dumps(case),), cpu_affinity=cpus, timeout=600,
                                env=dict(os.environ, MALLOC_MMAP_THRESHOLD_="131072"))  # a freed block leaves the process
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    assert result["same"], result
    return result


def _first_chunk():
    """The largest call that runs as one chunk of the throughput budget without a look at the memory."""
    return core.serial_ensemble_chunk_capacity(1, 64, SURFACE_BITS, SURFACE_CHECKS, 1, 32, 4, BUDGET.Throughput,
                                               SURFACE_BITS * 4)


@pytest.mark.parametrize("over", (-1, 0, 1))
def test_a_call_of_one_chunk_is_split_where_the_memory_is_short(over):
    shots = _first_chunk() + over
    result = _limited(shots, 32 * MIB, collect_statistics=True)
    if over <= 0 and narrow_cross_shot_object_runs():
        assert result["reference_chunks"] == [shots] != result["chunks"]


@pytest.mark.parametrize("threads", (1, 4, "eight on two cores"))
def test_a_short_memory_goes_before_a_tile_a_worker(threads):
    """28 MiB hold one tile of sixteen shots."""
    crowded = dict(threads=threads)
    if isinstance(threads, str):
        if not hasattr(os, "sched_getaffinity"):
            pytest.skip("no CPU affinity to set")
        crowded = dict(threads=8, cpus=sorted(os.sched_getaffinity(0))[:2])
    _limited(2 * _first_chunk(), 28 * MIB, collect_statistics=True, **crowded)


@pytest.mark.parametrize("precision, mode, below", [("f32", "Force", 16), ("i8", "Auto", 64), ("f32", "Auto", None)])
def test_a_memory_below_one_tile(precision, mode, below):
    """``Force`` and the int8 store run chunks smaller than a tile. ``Auto`` runs whole tiles of a width that fits, or says
    that none does and runs the loop."""
    left = 12 * MIB
    shots = 2048 if precision == "i8" else 2 * _first_chunk()
    result = _limited(shots, left, mode=mode, precision=precision, collect_statistics=True,
                      **(dict(fractional_bits=1) if precision == "i8" else {}))
    if below is not None:
        assert 0 < max(result["chunks"]) < below, result
    elif result["chunks"]:
        largest = max(result["chunks"])
        assert largest >= result["width"] and largest % result["width"] == 0, result
        assert largest * _shot_bytes(64, SURFACE_BITS, SURFACE_CHECKS, 64) <= left, result
    else:
        declined = "no complete SIMD tile" if narrow_cross_shot_object_runs() else "no horizontal SIMD object was compiled"
        assert declined in result["reason"], result


def test_a_large_call_fills_its_share_with_chunks():
    """With statistics it stores the row of every member, so its chunks are smaller."""
    skip_without_narrow_cross_shot_object("the chunks of an adopted call")
    options = dict(graph="wide", threads=min(runtime_worker_ceiling(), 8), ensemble_size=4)
    chunks = [_limited(3000, 256 * MIB, **options, collect_statistics=statistics)["executed"]
              for statistics in (False, True)]
    assert 2 <= chunks[0] < chunks[1]


def test_the_rows_that_wait_for_a_repair_stay_within_the_share():
    """Every shot fails, and the two rows and the sums that each hands on take 390 MB. They are repaired before they fill the
    share, half of what is left; the call then keeps the block of its chunk and no more."""
    left, slack, row = 384 * MIB, 48 * MIB, BITS * 4
    result = _limited(3000, left, threads=min(runtime_worker_ceiling(), 8), graph="failing", ensemble_size=2,
                      decoder="_EnsembleBpOsdDecoder")
    assert result["peak"] <= left // 2 + result["output"] + slack, result
    block, staged = _shot_bytes(2, BITS, CHECKS, 2) + row, 2 * (2 * row + 16)
    assert result["kept"] <= left * 3 // 8 * block // (block + staged) + slack, result


def test_the_block_that_a_decoder_keeps():
    """A call releases a block above its share and keeps one within it. Shown on one worker: a batch of up to 256 shots a
    worker reads no share, and a cohort of several releases the block for any smaller batch. The block of a large call is
    not charged to the next one, which would then run without tiles."""
    skip_without_narrow_cross_shot_object("the block that a decoder keeps")
    _skip_where_the_memory_is_short()
    short, ample = (_limited(1000, left * MIB, first=3000, graph="wide", ensemble_size=2)["held"] for left in (128, 4096))
    assert 0 < short[1] < short[0] == ample[0] == ample[1]
    threads = min(runtime_worker_ceiling(), 8)
    decoder = EnsembleBpDecoder(WIDE, channel_probs=SPREAD, precision="f32", ensemble_size=2, max_iterations=1)
    for shots in (4200, 512):
        decoder.batch_decode(_one_detection(shots), num_threads=threads)
        assert decoder.counters["executed_chunks"] == 1
        assert shots == 512 or decoder.cross_shot_dense_state_bytes > 256 * MIB
