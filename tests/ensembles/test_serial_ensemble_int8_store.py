"""The int8 message store of an ensemble: whose codes its members have, which kernels run, and what the counters say of them.

A member is the int8 ``BpDecoder`` on the problem in the member's order, down to the integer codes.
``test_ensemble_routes.py`` holds the routes of the store to each other. Its accuracy is compared with that of float32 on the
same shots.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc
from _circuits import sampled_problem, surface_d5_sample
from _helpers import (
    assert_int8_follows_float32, batch_info, builder_named, ensemble_native as native, EnsembleBpDecoder, is_neon_build,
    is_unavailable_isa_refusal, node_lane_backends, node_lane_width, runtime_worker_ceiling, wide_wave_pcm)

H, V = native.SerialEnsembleAxis.HorizontalChecks, native.SerialEnsembleAxis.VerticalBits
POLICY, BACKEND = native.SerialEnsembleExecutionPolicy, native.SerialEnsembleBackend
#: Of each instruction set, the backend, the lanes of one shot's horizontal kernel and the shots of a batch's tile.
KERNELS = {"avx512": (BACKEND.Avx512, 16, 64), "avx2": (BACKEND.Avx2, 8, 32), "neon": (BACKEND.Neon, 16, 16),
           "scalar": (BACKEND.Scalar, 1, 1)}[ldpc.simd_backend()]
#: Each axis with the fractional bits that its members have by default.
AXES = {H: 1, V: 2}
#: Why no node lanes run: no kernel for these members, or the shape of the graph, or the time that both kernels took.
NO_NODE_LANES = ("needs the direct family's vector per-member kernel", "node-lane padding exceeds the adoption ceiling",
                 "the mean commuting wave is below twice the vector width", "the construction-time calibration")
each_axis = pytest.mark.parametrize("axis", AXES, ids=("horizontal", "vertical"))
pytestmark = pytest.mark.filterwarnings("ignore::ldpc.QuantizationWarning")

PCM, PRIORS, _SAMPLE = sampled_problem("surface_uniform_d5_x_p1e-3")
SHOTS = _SAMPLE[_SAMPLE.any(axis=1)][:40]


def _build(pcm=PCM, priors=PRIORS, cls=EnsembleBpDecoder, **options):
    """Three members that all run to their own proof, unless a limit is given."""
    settings = dict(channel_probs=priors, precision="i8", ensemble_size=3, correction_limit=3, max_iterations=6, seed=24301,
                    collect_statistics=True)
    try:
        return cls(pcm, **settings | options)
    except RuntimeError as error:
        if is_unavailable_isa_refusal(str(error)) or "requires a build with OpenMP" in str(error):
            pytest.skip(str(error))
        raise


def _need_tiles():
    if KERNELS[2] == 1:
        pytest.skip("no vector int8 engine on this build, CPU or cap")


# ---------------------------------------------------------------------------
# The members
# ---------------------------------------------------------------------------


@each_axis
@pytest.mark.parametrize("transform", ({}, dict(min_sum_offset=0.5, min_sum_normalization=0.75)),
                         ids=("plain", "offset and factor"))
@pytest.mark.parametrize("graph", ("surface", "wide layers"))
def test_every_member_has_the_codes_of_the_int8_decoder(graph, transform, axis):
    """Shot by shot and in a batch, with the rounds. On wide layers the members are layered."""
    if graph == "surface":
        pcm, priors, rows = PCM, PRIORS, SHOTS
    else:
        pcm, priors = wide_wave_pcm(bits=3072), np.full(3072, 0.04)
        rows = np.zeros((3, len(pcm)), dtype=np.uint8)
        rows[0, [3, 17]] = rows[1, 1::7] = rows[2, 2::7] = 1
    ensemble = _build(pcm, priors, axes=[axis], layered=graph != "surface", **transform)
    assert ensemble.fractional_bits == AXES[axis]
    codes, rounds = [], []
    for row in rows:
        ensemble.decode(row)
        codes.append(np.array(ensemble._int8_member_posteriors, dtype=int).reshape(3, -1))
        rounds.append(list(ensemble._int8_member_iterations))
    if KERNELS[2] > 1:
        ensemble.batch_decode(np.repeat(rows, 2 if len(rows) > 20 else 16, axis=0), num_threads=3)
        batch = np.array(ensemble._int8_batch_member_posteriors, dtype=int).reshape(3, -1, pcm.shape[1])
        assert ensemble.counters["selected_vector_width"] == KERNELS[2]
        for index, member in enumerate(ensemble.members):  # a batch leaves the bits of a vertical member in its order
            mine = np.array(codes)[:, index, member.order if axis is V else slice(None)]
            np.testing.assert_array_equal(batch[index, ::batch.shape[1] // len(rows)], mine)
    for index, member in enumerate(ensemble.members):
        order = np.array(member.order)
        rows_first = axis is H
        single = builder_named("BpDecoder")(
            pcm[order] if rows_first else pcm[:, order], channel_probs=priors if rows_first else priors[order],
            precision="i8",
            max_iterations=6, **({} if rows_first else dict(schedule=ldpc.BpSchedule.SerialVerticalBitwise)), **transform)
        for shot, row in enumerate(rows):
            single.decode(row[order] if rows_first else row)
            mine = codes[shot][index] if rows_first else codes[shot][index][order]
            np.testing.assert_array_equal(mine / 2 ** AXES[axis], single.log_prob_ratios)
            assert rounds[shot][index] == single.iter
    assert len({tuple(row) for row in rounds}) > 1 or graph != "surface"


@each_axis
def test_the_native_class_resolves_the_fraction_of_its_axis(axis):
    cls, options = type(_build()), dict(channel_probs=PRIORS.tolist(), max_iterations=6, ensemble_size=3, axes=[axis],
                                        seed=3)
    int8 = dict(options, message_precision=native.SerialEnsembleMessagePrecision.Int8)
    omitted, given = cls(PCM, **int8), cls(PCM, message_frac_bits=AXES[axis], **int8)
    assert omitted.fractional_bits == given.fractional_bits == omitted._int8_frac_bits == AXES[axis]
    np.testing.assert_array_equal(omitted.batch_decode(SHOTS, num_threads=2), given.batch_decode(SHOTS, num_threads=2))
    for row in SHOTS:
        np.testing.assert_array_equal(omitted.decode(row), given.decode(row))
        np.testing.assert_array_equal(omitted.last_posterior_llrs, given.last_posterior_llrs)
    assert cls(PCM, **options).fractional_bits is None
    assert _build(axes=[axis], fractional_bits=4).fractional_bits == 4


@pytest.mark.parametrize("support", ("every bit", "the last bit"))
def test_a_code_of_zero_is_a_one_in_the_flips_too(support):
    """A bit without a check and with a prior of one half keeps the code zero. The flips come from the codes, in words for a
    wide observable and bit by bit for a narrow one."""
    pcm = np.zeros((12, 25), dtype=np.uint8)
    pcm[np.arange(24) // 2, np.arange(24)] = 1
    observables = np.ones((1, 25), dtype=np.uint8) if support == "every bit" else np.eye(25, dtype=np.uint8)[24:]
    decoder = EnsembleBpDecoder(pcm, channel_llrs=[1.0, 3.0] * 12 + [0.0], max_iterations=4, ensemble_size=2, precision="i8",
                                logical_observables=observables)
    rows = np.eye(12, dtype=np.uint8)
    corrections = decoder.batch_decode_correction(rows, num_threads=1)
    np.testing.assert_array_equal(corrections, np.hstack([np.repeat(rows, 2, axis=1) * ([1, 0] * 12), np.ones((12, 1))]))
    for threads in (1, 4):
        np.testing.assert_array_equal(decoder.batch_decode(rows, num_threads=threads), corrections @ observables.T % 2)
    for row, correction in zip(rows, corrections):
        np.testing.assert_array_equal(decoder.decode(row), observables @ correction % 2)
        assert decoder.last_posterior_llrs[24] == 0.0


@each_axis
@pytest.mark.parametrize("layered", (True, False), ids=("layered", "random"))
def test_the_logical_error_rate_follows_that_of_float32(layered, axis):
    """The same members on the same shots."""
    pcm, priors, *sample = surface_d5_sample()
    f32, i8 = (EnsembleBpDecoder(pcm, channel_probs=priors, max_iterations=12, ensemble_size=2, layered=layered, axes=[axis],
                                 seed=24301, precision=precision) for precision in ("f32", "i8"))
    assert [member.order for member in f32.members] == [member.order for member in i8.members]
    assert_int8_follows_float32(f32, i8, *sample)


# ---------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------


@each_axis
def test_one_shot_runs_the_kernel_that_the_counters_name(axis):
    """Horizontal members have the kernel of ``BpDecoder`` or node lanes, and vertical ones the scalar sweep."""
    for policy in (POLICY.ShotParallel, POLICY.PathParallelLatency):
        decoder = _build(axes=[axis], _execution_policy=policy)
        for row in SHOTS[:4]:
            before = decoder._int8_member_rows_vectorized
            decoder.decode(row)
            counters = decoder.counters
            ran = counters["selected_backend"], counters["selected_vector_width"]
            if ran[0] in node_lane_backends() and counters["node_lane_lanes_issued"]:
                assert ran[1] == node_lane_width("i8") and counters["node_lane_decline_reason"] == ""
                continue
            assert ran == ((BACKEND.Scalar, 1) if axis is V else KERNELS[:2])
            assert any(reason in counters["node_lane_decline_reason"] for reason in NO_NODE_LANES)
            assert counters["vertical_wave_decline_reason"] == ""
            assert (decoder._int8_member_rows_vectorized > before) == (axis is H and KERNELS[1] > 1)


def test_a_member_team_has_its_width_on_a_zero_syndrome_too():
    team = _build(_execution_policy=POLICY.PathParallelLatency)
    for row in (SHOTS[0], np.zeros(len(PCM), dtype=np.uint8)):
        team.batch_decode(row[None], num_threads=3)
        assert team.counters["effective_workers"] == min(3, runtime_worker_ceiling())


@pytest.mark.parametrize("cap", ("auto", "scalar"))
def test_the_int8_decoder_names_the_kernel_of_one_shot(cap):
    """Rows of zero to seventeen bits, on both sides of a register; the vertical schedule has the scalar body."""
    degrees = np.array([0, 1, 3, 4, 7, 8, 15, 16, 17])
    pcm = np.zeros((9, degrees.sum()), dtype=np.uint8)
    pcm[np.repeat(np.arange(9), degrees), np.arange(degrees.sum())] = 1
    options = dict(channel_probs=[0.1] * pcm.shape[1], max_iterations=1, precision="i8", backend=cap)
    single = ldpc.BpDecoder(pcm, **options)
    assert single._single_shot_width == {"avx2": 16, "neon": 8, "scalar": 0}[single._single_shot_backend]
    assert (single._single_shot_decline_reason == "") == (single._single_shot_width > 0)
    vertical = ldpc.BpDecoder(pcm, schedule=ldpc.BpSchedule.SerialVerticalBitwise, **options)
    assert vertical._single_shot_width == 0 and vertical._single_shot_decline_reason != ""


@each_axis
@pytest.mark.parametrize("threads", (1, 3))
def test_a_batch_below_the_crossover_runs_shot_by_shot(axis, threads):
    """And says so. ``explain`` names the crossover before the batch, and the rows are those of the tiles."""
    _need_tiles()
    decoder = _build(axes=[axis])
    crossover = next(shots for shots in range(2, 65)
                     if decoder.explain(shots, num_threads=threads)["routes"]["cross_shot"]["consulted"])
    whole = batch_info(decoder, SHOTS, threads)
    assert (decoder.counters["selected_backend"], decoder.counters["selected_vector_width"]) == (KERNELS[0], KERNELS[2])
    for shots in {2, crossover - 1, crossover}:
        for part, expected in zip(batch_info(decoder, SHOTS[:shots], threads), whole, strict=True):
            np.testing.assert_array_equal(part, expected[:shots])
        counters = decoder.counters
        if shots == crossover:
            assert (counters["selected_vector_width"], counters["auto_fallback_reason"]) == (KERNELS[2], "")
        else:
            assert counters["auto_fallback_reason"] == (
                "the active shot count is below the integer message store's measured per-shot crossover; each shot runs the "
                "store's per-shot route")
            assert counters["selected_vector_width"] < KERNELS[2] or (is_neon_build() and axis is H)


def test_a_batch_under_a_scalar_cap_says_why_it_has_no_tiles():
    decoder = _build(backend="scalar")
    decoder.batch_decode(SHOTS, num_threads=4)
    assert (decoder.counters["selected_backend"], decoder.counters["auto_fallback_reason"]) == (
        BACKEND.Scalar,
        "the int8 member store's cross-shot route is unavailable under this build, cap or graph; the batch runs the "
        "int8 member loop per shot")


def test_the_node_lanes_are_timed_once_for_a_decoder_and_its_copies():
    decoder = _build(layered=True, axes=[H], _execution_policy=POLICY.ShotParallel)
    names = ("node_lane_calibrations", "selected_backend", "selected_vector_width", "node_lane_decline_reason",
             "node_lane_calibration_lane_ns", "node_lane_calibration_iteration_ns")
    decoder.decode(SHOTS[0])
    timed = [decoder.counters[name] for name in names]
    if timed[0] == 0:
        pytest.skip("this build or CPU has no int8 node lanes")
    decoder.batch_decode(SHOTS, num_threads=8)
    assert decoder.counters["node_lane_calibrations"] == 0
    decoder.decode(SHOTS[0])
    assert [decoder.counters[name] for name in names] == timed and timed[0] == 1


# ---------------------------------------------------------------------------
# The counters of the tiles
# ---------------------------------------------------------------------------


def test_the_counters_of_a_batch_add_up():
    """Each round takes a lane of a tile, and with a limit below the members some run past the final cutoff. Without
    statistics the number of chunks alone is counted."""
    _need_tiles()
    rows, work = np.tile(SHOTS, (5, 1)), ("tile_iterations", "active_lane_iterations", "refill_events", "dense_tiles",
                                         "total_member_rounds", "post_cutoff_member_rounds")
    for statistics in (True, False):
        decoder = _build(correction_limit=1, collect_statistics=statistics, _execution_policy=POLICY.ShotParallel)
        decoder.batch_decode(rows, num_threads=2)
        counters = decoder.counters
        assert counters["executed_chunks"] == 1
        if not statistics:
            assert not any(counters[name] for name in work) and not len(counters["executed_chunk_shots"])
            continue
        assert list(counters["executed_chunk_shots"]) == [counters["adopted_shots"]] == [len(rows)]
        tiles, lanes = counters["tile_iterations"], counters["active_lane_iterations"]
        assert 0 < tiles <= lanes <= tiles * KERNELS[2]
        assert 0 < counters["post_cutoff_member_rounds"] < counters["total_member_rounds"] and counters["dense_tiles"] > 0


def test_a_team_takes_members_before_it_splits_the_shots():
    """With two members a worker the tiles are as full as on one."""
    _need_tiles()
    rounds = []
    for threads in (1, 2):
        decoder = _build(ensemble_size=8, correction_limit=1, _execution_policy=POLICY.ShotParallel)
        decoder.batch_decode(np.tile(SHOTS, (5, 1)), num_threads=threads)
        rounds.append(decoder.counters["tile_iterations"])
    assert rounds[0] == rounds[1] > 0


def test_the_count_of_saturated_posteriors_is_exact_where_no_member_is_cut():
    """Below that limit the tiles may count the later row of a member past the cutoff."""
    _need_tiles()
    counted = {}
    for limit in (1, 3):
        decoder = _build(correction_limit=limit, fractional_bits=2)
        shots = 0
        for row in SHOTS:
            decoder.decode(row)
            shots += decoder.counters["saturated_member_posteriors"]
        decoder.batch_decode(SHOTS, num_threads=4)
        counted[limit] = shots, decoder.counters["saturated_member_posteriors"]
    assert counted[3][0] == counted[3][1] > 0 and counted[1][0] <= counted[1][1]
