"""Small BP batches run shot by shot, with the bytes of the scalar oracle.

Below its limit (``runtime/call_shape.hpp``) a batch decodes each shot on the object of a single ``decode()``, or on
the scalar kernel where there is none. A single flooding shot runs the flooding row object.

Outputs, logical outputs and signed iterations equal ``backend='scalar'`` at small batches and around each number of
shots that a vector holds, at one and several workers, on rows of degree zero, one, around eight and above forty, ties,
signed zeros, many zero syndromes and some without a solution.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc

from _helpers import (  # noqa: E402
    assert_same_arrays as _assert_same, batch_info, bp_batch_outputs as _outputs, cross_shot_widths, decoder_named,
    ensemble_native, f32_node_lane_object, int16_store_or_skip, is_neon_build, is_unavailable_isa_refusal,
    mixed_syndromes as _syndromes, process_scalar_capped, ragged_matrix, route_name, route_object_runs, runtime_worker_ceiling,
    tied_priors as _priors)

SCHEDULES = ("Flooding", "SingleScanFlooding", "SerialHorizontalCheckwise",
             "SerialVerticalBitwise")
PRECISIONS = ("f32", "f64", "i16", "i8")
BATCHES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 17, 31, 33, 63, 65, 200)
#: The widest vectors of this machine, and on one with AVX-512 those of AVX2 too, which run kernels of their own.
BACKENDS = ("auto",) + ("avx2",) * (ldpc.simd_backend() == "avx512")
# runtime::kWithinShotPerShotCrossover, or its 512-bit row where this process
# runs the 512-bit cross-shot objects.
_WIDE_ISA = f32_node_lane_object() == "avx512"
CROSSOVER = 11 if _WIDE_ISA else 6
# The horizontal within-shot rows of runtime::kPerShotCrossoverTable: the f64
# edge row's own value and the integer intra-frame objects'.
HORIZONTAL_CROSSOVER = {"f32": CROSSOVER, "f64": 7, "i16": 11 if _WIDE_ISA else 7,
                        "i8": 11 if _WIDE_ISA else 7}
# runtime::kScalarPerShotCrossover on the vertical axis: below it a layered
# serial-vertical claim runs shot by shot.
SCALAR_VERTICAL_CROSSOVER = 2


def _adversarial_pcm(seed: int = 7) -> np.ndarray:
    """Rows of degree 0, 1 and 2..17 (ragged about eight-edge blocks), and two so long that a kernel copies them."""
    rng = np.random.default_rng(seed)
    bits = 72
    degrees = [0, 1, 1, 2, 3, 5, 7, 8, 9, 11, 13, 16, 17] * 3 + [4] * 6 + [33, 41]
    return ragged_matrix(degrees, bits, rng)


def _decoder(pcm, llrs, precision, schedule, backend, max_iterations=12, **kw):
    return ldpc.BpDecoder(
        pcm,
        channel_llrs=llrs,
        max_iterations=max_iterations,
        precision=precision,
        schedule=getattr(ldpc.BpSchedule, schedule),
        backend=backend,
        logical_observables=pcm[:4],
        **kw,
    )


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_small_batches_match_the_scalar_oracle(precision, schedule):
    """Lanes that end together after one round or, with zeros among the priors, in the last one; lanes that end each in its
    own round, at every third, or unchecked; and an integer format so fine that the posteriors saturate."""
    pcm = _adversarial_pcm()
    tied = _priors(pcm.shape[1])
    likely = np.where(tied > 0, tied, 3.0)
    rows = _syndromes(pcm, 320)
    last = {"i16": dict(fractional_bits=12), "i8": dict(fractional_bits=5)}.get(precision, dict(_check_syndrome=False))
    for rounds, llrs, more in ((1, tied, {}), (12, tied, {}), (12, likely, {}),
                               (12, likely, dict(_syndrome_check_interval=3)), (12, likely, last)):
        oracle, *vector = (_decoder(pcm, llrs, precision, schedule, backend, rounds, **more)
                           for backend in ("scalar", *BACKENDS))
        start = 0
        for batch in BATCHES:
            block = rows[start:start + batch]
            start = (start + batch) % (len(rows) - max(BATCHES))
            expected = _outputs(oracle, block, 1)
            alone = [_outputs(oracle, row[None, :], 1) for row in block[:3]]
            for decoder in vector:
                for threads in (1, 3):
                    _assert_same(_outputs(decoder, block, threads), expected)
                for row, answer in zip(block, alone):  # as a latency caller issues it
                    _assert_same(_outputs(decoder, row[None, :], 1), answer)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("schedule", SCHEDULES)
def test_each_transform_matches_the_scalar_oracle_on_rows_of_any_length(precision, schedule):
    """No kernel copies a row of 280 bits, and no byte counts its bits."""
    pcm = ragged_matrix([280, 1] + [5] * 38, 320, 29)
    llrs, rows = np.maximum(_priors(320), 0.5), _syndromes(pcm, 160, seed=31)
    for transform in ({}, dict(_min_sum_offset=0.5), dict(min_sum_normalization=0.75),
                      dict(_min_sum_offset=1.0, min_sum_normalization=0.875),
                      *([dict(_min_sum_clamp=1.5)] if precision in ("f32", "f64") else [])):
        oracle, *vector = (_decoder(pcm, llrs, precision, schedule, backend, 8, **transform) for backend in ("scalar", *BACKENDS))
        for block in (rows[:1], rows[:7], rows[:33], rows):
            expected = _outputs(oracle, block, 1)
            for decoder in vector:
                _assert_same(_outputs(decoder, block, 1), expected)


@pytest.mark.parametrize("precision, schedule, update", [
    (precision, schedule, update) for precision in PRECISIONS for schedule in SCHEDULES
    for update in ("MinSum", *(("ProductSum",) if precision in ("f32", "f64") else ()),
                   *(("ProductSumProbabilityRatios",) if precision in ("f32", "f64") and "Serial" not in schedule else ()))])
def test_one_decoder_takes_mixed_calls_like_fresh_ones(precision, schedule, update):
    """No call reads the messages, the priors or the counts that the one before left."""
    pcm = _adversarial_pcm(seed=23)
    first = _priors(pcm.shape[1])
    rows = _syndromes(pcm, 80, seed=11)
    more = dict(check_update=getattr(ldpc.BpCheckUpdate, update))
    held = _decoder(pcm, first, precision, schedule, "auto", **more)
    for llrs in (first, first[::-1].copy(), first):
        held.update_llrs(llrs)
        for call in (lambda d: d.decode(rows[1]), lambda d: d.batch_decode(rows[:3]), lambda d: d.batch_decode(rows),
                     lambda d: d.decode(rows[2]), lambda d: d.decode_correction(rows[3]),
                     lambda d: d.batch_decode(rows[:40], details=True), lambda d: d.batch_decode_correction(rows[:9])):
            got, expected = (call(d) for d in (held, _decoder(pcm, llrs, precision, schedule, "auto", **more)))
            if isinstance(got, tuple):
                np.testing.assert_array_equal(got[1].iterations, expected[1].iterations)
                np.testing.assert_array_equal(got[1].converged, expected[1].converged)
                got, expected = got[0], expected[0]
            np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("precision", ("f32", "f64"))  # the integer lanes refuse a layer partition
def test_layered_sub_width_batches_match_the_scalar_oracle(precision):
    pcm = _adversarial_pcm(seed=19)
    llrs = _priors(pcm.shape[1], seed=5)
    rows = _syndromes(pcm, 64, seed=9)
    schedule = "SerialHorizontalCheckwise"
    oracle = _decoder(pcm, llrs, precision, schedule, "scalar", layered=True)
    auto = _decoder(pcm, llrs, precision, schedule, "auto", layered=True)
    for batch in BATCHES:
        block = rows[:batch]
        expected = _outputs(oracle, block, 1)
        for threads in (1, 2):
            _assert_same(_outputs(auto, block, threads), expected)


def _banded_pcm(seed: int = 31) -> np.ndarray:
    """Banded columns of degree three with about 32 a layer, some edges dropped, and rows of degree zero and one."""
    rng = np.random.default_rng(seed)
    checks, bits = 96, 1536
    pcm = np.zeros((checks + 2, bits), dtype=np.uint8)
    for bit in range(bits):
        for stride in (0, 5, 11):
            pcm[(bit + stride) % checks, bit] = 1
    for row in range(0, checks, 7):
        columns = np.flatnonzero(pcm[row])
        pcm[row, rng.choice(columns, size=5, replace=False)] = 0
    pcm[checks + 1, 7] = 1  # row `checks` keeps degree zero
    return pcm


@pytest.mark.parametrize("precision", ("f32", "f64"))
def test_layered_vertical_sub_width_batches_match_the_scalar_oracle(precision):
    """Below the limit a layered serial-vertical batch runs shot by shot, from it on the cross-shot engine. Both equal the
    scalar oracle at one and three workers.
    """
    pcm = _banded_pcm()
    llrs = _priors(pcm.shape[1], seed=13)
    rows = _syndromes(pcm, 96, seed=17)
    oracle, auto = (_decoder(pcm, llrs, precision, "SerialVerticalBitwise", backend, layered=True)
                    for backend in ("scalar", "auto"))
    if auto.explain(8, num_threads=1)["isa"] == "scalar":
        pytest.skip("no vertical cross-shot vector object on this host or build")
    crossover = SCALAR_VERTICAL_CROSSOVER
    for batch in sorted({*BATCHES, crossover - 1, crossover, crossover + 1, 64}):
        block = rows[:batch]
        expected = _outputs(oracle, block, 1)
        for threads in (1, 3):
            _assert_same(_outputs(auto, block, threads), expected)

    # The route of a one-worker call of nonzero shots, by its size (the limit is per worker).
    nonzero = rows[rows.any(axis=1)]
    for batch in range(1, crossover + 1):
        auto.batch_decode(nonzero[:batch], num_threads=1)
        assert auto._last_flat_batch_used_native is (batch == crossover)
        assert (auto.explain(batch, num_threads=1)["effective_executor"] == "scalar") is (batch < crossover)


@pytest.mark.parametrize("precision", ("i16", "i8"))
@pytest.mark.parametrize("schedule", ("SerialHorizontalCheckwise", "Flooding"))
def test_integer_mostly_zero_one_worker_batches_match_the_scalar_oracle(precision, schedule):
    """One worker takes up to 4096 int8 shots at once, so a batch with few nonzero shots runs them one by one. Sizes
    around 1025 and counts around the limit, at one and three workers.
    """
    pcm = _adversarial_pcm(seed=31)
    # Nonnegative priors, so zero rows retire before the engine and only the
    # live rows reach the claim.
    llrs = np.abs(_priors(pcm.shape[1], seed=37))
    live_rows = _syndromes(pcm, 64, seed=19)
    live_rows = live_rows[live_rows.any(axis=1)]
    oracle = _decoder(pcm, llrs, precision, schedule, "scalar")
    auto = _decoder(pcm, llrs, precision, schedule, "auto")
    crossover = (HORIZONTAL_CROSSOVER if schedule == "SerialHorizontalCheckwise"
                 else FLOODING_CROSSOVER)[precision]
    for batch in (513, 1025, 2048, 4096):
        for live in (crossover - 1, crossover, crossover + 1):
            rows = np.zeros((batch, pcm.shape[0]), dtype=np.uint8)
            rows[np.linspace(0, batch - 1, live).astype(int)] = live_rows[:live]
            expected = _outputs(oracle, rows, 1)
            for threads in (1, 3):
                _assert_same(_outputs(auto, rows, threads), expected)
            assert auto._last_batch_nontrivial_shots == live


def _oracle_and_auto(family, pcm, probs, precision):
    return [decoder_named(family)(pcm, channel_probs=probs, max_iterations=8, precision=precision,
                                  schedule=ldpc.BpSchedule.SerialHorizontalCheckwise, backend=backend)
            for backend in ("scalar", "auto")]


@pytest.mark.parametrize("precision", ("i16", "i8"))
@pytest.mark.parametrize("family", ("BpLsdDecoder", "BpOsdDecoder"))
@pytest.mark.parametrize("batches", (BATCHES, (513, 1024, 1025, 2049)), ids=("sub-width", "claims"))
def test_integer_repair_pipelines_match_the_scalar_oracle(family, precision, batches):
    """Below a vector's width, and about the 1024-shot claims of a one-worker int8 call and the 512-shot balance claims,
    at one to three workers."""
    pcm = _adversarial_pcm(seed=23)
    probs = np.full(pcm.shape[1], 0.05)
    # Syndromes in the matrix image, so every shot has a valid repair.
    rows = _syndromes(pcm, max(batches), seed=13, in_image=True)
    oracle, auto = _oracle_and_auto(family, pcm, probs, precision)
    for batch in batches:
        expected = oracle.batch_decode(rows[:batch], num_threads=1)
        for threads in (1, 2, 3):
            _assert_same(auto.batch_decode(rows[:batch], num_threads=threads), expected)


def _edge_rows_pcm() -> np.ndarray:
    """A graph whose every row reaches the edge objects' eight-edge floor."""
    return ragged_matrix([10] * 24, 96, 29)


def test_maintained_float_route_witnesses():
    pcm = _edge_rows_pcm()
    decoder = ldpc.BpDecoder(
        pcm, channel_probs=np.full(pcm.shape[1], 0.03), max_iterations=10,
        precision="f32", schedule=ldpc.BpSchedule.SerialHorizontalCheckwise)
    if not decoder._serial_horizontal_edge_simd_active:
        pytest.skip("no maintained edge object on this host or build")
    rng = np.random.default_rng(1)
    rows = np.ascontiguousarray(rng.integers(0, 2, size=(CROSSOVER, 24), dtype=np.uint8))
    rows[rows.sum(axis=1) == 0, 0] = 1
    # Below the crossover the batch is decoded shot by shot on the edge row.
    for batch in (1, CROSSOVER - 1):
        decoder.batch_decode(rows[:batch], num_threads=1)
        assert decoder._last_flat_batch_used_native is False
        assert decoder.explain(batch, num_threads=1)["effective_executor"].startswith(
            "horizontal_edge_")
    # At the crossover the cross-shot engine takes it.
    decoder.batch_decode(rows[:CROSSOVER], num_threads=1)
    assert decoder._last_flat_batch_used_native is True
    # The readback of the one-worker call just made (the claim cut is per worker).
    assert (decoder.explain(CROSSOVER, num_threads=1)["effective_executor"]
            != decoder.explain(1, num_threads=1)["effective_executor"])
    # Zero rows do not count: a wide batch with few nonzero shots is sub-width.
    sparse = np.zeros((40, 24), dtype=np.uint8)
    sparse[[3, 17]] = rows[:2]
    decoder.batch_decode(sparse, num_threads=2)
    assert decoder._last_flat_batch_used_native is False


# The lanes of the flooding row object: the edges of one row that a register holds.
FLOODING_WIDTH = {"avx2": {"f32": 8, "f64": 4, "i16": 16, "i8": 16}, "neon": {"f32": 4, "f64": 2, "i16": 8, "i8": 8}}


def _flooding_isa(precision):
    """The instruction set of the flooding row object that runs here, else ``scalar``."""
    return next((isa for isa in FLOODING_WIDTH if route_object_runs(isa, family="bp", precision=precision, axis="flooding")), "scalar")


@pytest.mark.parametrize("schedule", ("Flooding", "SingleScanFlooding"))
@pytest.mark.parametrize("precision", PRECISIONS)
def test_one_shot_flooding_takes_the_flooding_row_object(precision, schedule):
    """Wherever the object runs, one shot selects it and gives the bytes of ``backend='scalar'``."""
    pcm, isa = _edge_rows_pcm(), _flooding_isa(precision)
    llrs = _priors(pcm.shape[1], seed=43)
    decoder, capped = (_decoder(pcm, llrs, precision, schedule, backend) for backend in ("auto", "scalar"))
    for owner, name in ((decoder, isa), (capped, "scalar")):
        explained = owner.explain(1)
        assert explained["isa"] == name and explained["lane_width"] == FLOODING_WIDTH.get(name, {}).get(precision, 1), explained
        assert explained["effective_executor"] == ("scalar" if name == "scalar" else f"flooding_row_{name}"), explained
        assert precision not in ("i16", "i8") or owner._single_shot_backend == name
    if isa != "scalar":
        assert decoder.explain(1)["routes"]["cross_shot"]["reason"] == (
            "route-table row flooding-batch-one-within-shot" + "-neon" * (isa == "neon"))
    for shot in _syndromes(pcm, 8, seed=19):
        np.testing.assert_array_equal(decoder.decode_correction(shot), capped.decode_correction(shot))


# runtime::kFloodingPerShotCrossover and its f64/int16/int8 twins, both
# flooding spellings (the calibrated table's flooding rows).
FLOODING_CROSSOVER = {"f32": 5, "f64": 4, "i16": 5, "i8": 4}
# runtime::kFloodingPerShotCrossoverNeonF32: the NEON f32 row (AArch64 only).
FLOODING_CROSSOVER_NEON_F32 = 2


@pytest.mark.parametrize("schedule", ("Flooding", "SingleScanFlooding"))
@pytest.mark.parametrize("precision", PRECISIONS)
def test_flooding_crossover_routes_either_side(precision, schedule):
    """One shot below the limit of flooding runs shot by shot, at the limit the engine does, both with the scalar bytes.
    """
    pcm = _edge_rows_pcm()
    llrs = _priors(pcm.shape[1], seed=43)
    auto = _decoder(pcm, llrs, precision, schedule, "auto")
    oracle = _decoder(pcm, llrs, precision, schedule, "scalar")
    if (isa := _flooding_isa(precision)) == "scalar":
        pytest.skip("no flooding row object on this host or build")
    crossover = FLOODING_CROSSOVER[precision]
    # The crossover table's one NEON row: the NEON f32 object takes one shot
    # only (runtime::kFloodingPerShotCrossoverNeonF32); the NEON f64 and integer
    # objects read the AVX2 rows.
    if isa == "neon" and precision == "f32":
        crossover = FLOODING_CROSSOVER_NEON_F32
    rows = _syndromes(pcm, 64, seed=19)
    nonzero = np.ascontiguousarray(rows[rows.any(axis=1)])
    for batch in sorted({1, crossover - 1, crossover}):
        # The readback of a one-worker call (the claim cut is per worker).
        executor = auto.explain(batch, num_threads=1)["effective_executor"]
        assert (executor == f"flooding_row_{isa}") == (batch < crossover), (batch, executor)
        block = nonzero[:batch]
        expected = _outputs(oracle, block, 1)
        for threads in (1, 3):
            _assert_same(_outputs(auto, block, threads), expected)


@pytest.mark.parametrize("precision", ("i16", "i8"))
def test_integer_one_shot_batch_runs_the_intra_frame_object(precision):
    pcm = _edge_rows_pcm()
    decoder = ldpc.BpDecoder(
        pcm, channel_probs=np.full(pcm.shape[1], 0.03), max_iterations=10,
        precision=precision, schedule=ldpc.BpSchedule.SerialHorizontalCheckwise)
    if decoder._single_shot_backend == "scalar":
        pytest.skip(f"no {precision} intra-frame object on this host or build")
    crossover = HORIZONTAL_CROSSOVER[precision]
    rows = np.zeros((crossover, 24), dtype=np.uint8)
    rows[:, 0] = 1
    for batch in (1, crossover - 1):
        decoder.batch_decode(rows[:batch], num_threads=1)
        assert decoder._last_batch_nontrivial_shots == batch
        assert decoder.explain(batch, num_threads=1)["effective_executor"].startswith("intra_frame_")
    decoder.batch_decode(rows, num_threads=1)
    assert decoder.explain(crossover, num_threads=1)["effective_executor"].startswith("intra_frame_") is False


@pytest.mark.parametrize("precision", ("i16", "i8"))
@pytest.mark.parametrize("family", ("BpDecoder", "BpOsdDecoder", "BpLsdDecoder"))
def test_integer_worker_shares_run_per_shot_with_the_same_bytes(family, precision):
    """A call whose share per worker is below eight and the crossover spreads over the workers,
    one shot at a time on each worker's own workspace, and publishes the one-worker
    bytes; a slot retains what the graph's shape allows, whatever the call."""
    pcm = _edge_rows_pcm()
    decoder = decoder_named(family)(
        pcm, channel_probs=np.full(pcm.shape[1], 0.03), max_iterations=10, precision=precision,
        schedule=ldpc.BpSchedule.SerialHorizontalCheckwise)
    if decoder.explain(1)["isa"] == "scalar":
        pytest.skip(f"no {precision} intra-frame object on this host or build")
    rows = _syndromes(pcm, 96, seed=11, in_image=True)
    rows = np.ascontiguousarray(rows[rows.any(axis=1)])
    plain = lambda part: np.asarray(part[0] if isinstance(part, tuple) else part)
    singles = plain(decoder.batch_decode(rows, num_threads=1))
    share = min(HORIZONTAL_CROSSOVER[precision], 8) - 1
    for batch in (2, 3 * share, 3 * share + 1):
        np.testing.assert_array_equal(plain(decoder.batch_decode(rows[:batch], num_threads=3)),
                                      singles[:batch])
    # The request of three is granted one worker a physical core, within the host budget.
    workers = ldpc._core._one_worker_a_core(min(3, runtime_worker_ceiling()))
    if workers < 2:
        pytest.skip("spreading a call over workers needs two physical cores")
    assert decoder.explain(workers * share, num_threads=3)["effective_executor"].startswith("intra_frame_")
    assert not decoder.explain(workers * (share + 1), num_threads=3)["effective_executor"].startswith("intra_frame_")


def test_int16_one_shot_names_its_route_row():
    """The int16 one shot reads back the row of the edge rows, and B=1..9 hold the oracle."""
    pcm = _edge_rows_pcm()
    llrs = _priors(pcm.shape[1], seed=41)
    schedule = "SerialHorizontalCheckwise"
    auto = _decoder(pcm, llrs, "i16", schedule, "auto")
    oracle = _decoder(pcm, llrs, "i16", schedule, "scalar")
    explained = auto.explain(1, "single")
    if auto._single_shot_backend == "scalar":
        assert explained["effective_executor"] == "scalar"
        assert explained["effective_executor_reason"]
    else:
        assert explained["effective_executor"] == "intra_frame_" + auto._single_shot_backend
        row = explained["routes"]["cross_shot"]["reason"]
        assert row == "route-table row horizontal-batch-one-within-shot", row
    rows = _syndromes(pcm, 48, seed=17)
    for batch in range(1, 10):
        block = rows[:batch]
        _assert_same(_outputs(auto, block, 1), _outputs(oracle, block, 1))


# --- integer ensembles --------------------------------------------------------
#
# Below runtime::integer_ensemble_per_shot_crossover an int16 or int8 ensemble
# runs each shot by itself. Corrections, iterations, flags and members equal the
# scalar route, ``decode()`` and the cross-shot engine.

ENSEMBLE_BATCHES = (1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 27, 28, 29, 33)
AXES = {"horizontal": "HorizontalChecks", "vertical": "VerticalBits"}
INTEGER_CROSSOVER_REASON = (
    "the active shot count is below the integer message store's measured "
    "per-shot crossover; each shot runs the store's per-shot route")


def _ensemble(cls_name, pcm, precision, axis, backend="auto", probs=None, **extra):
    if probs is None:
        probs = np.full(pcm.shape[1], 0.04)
    kwargs = dict(channel_probs=np.asarray(probs).tolist(), max_iterations=8,
                  ensemble_size=4, precision=precision, seed=5, backend=backend,
                  axes=[getattr(ensemble_native.SerialEnsembleAxis, AXES[axis])], **extra)
    if cls_name != "EnsembleBpDecoder":
        kwargs["correction_limit"] = 1
    try:
        return decoder_named(cls_name)(pcm, **kwargs)
    except RuntimeError as error:
        if not is_unavailable_isa_refusal(str(error)):
            raise
        pytest.skip(str(error).splitlines()[0])


def _ensemble_outputs(decoder, rows, threads):
    return [np.asarray(part).copy()
            for part in batch_info(decoder, np.ascontiguousarray(rows), threads)]


def _crossover(decoder):
    """The smallest shot count the one-worker readback sends to the cross-shot engine."""
    return next((shots for shots in range(2, 65)
                 if decoder.explain(shots, num_threads=1)["routes"]["cross_shot"]["consulted"]), None)


@pytest.mark.parametrize("axis", sorted(AXES))
@pytest.mark.parametrize("precision", ("i16", "i8"))
@pytest.mark.parametrize("cls_name", ("EnsembleBpDecoder", "EnsembleBpLsdDecoder",
                                      "EnsembleBpOsdDecoder"))
def test_integer_ensemble_thin_batches_match_the_scalar_oracle(cls_name, precision, axis):
    """B = 1..33 around the crossover, T = 1/3/4: the scalar cap, the per-row
    decode and a batch wide enough for the cross-shot engine publish the same
    bytes as the routed call."""
    pcm = _adversarial_pcm(seed=23)
    rows = _syndromes(pcm, 96, seed=29, in_image=True)
    auto = _ensemble(cls_name, pcm, precision, axis)
    oracle = _ensemble(cls_name, pcm, precision, axis, backend="scalar")
    wide = _ensemble_outputs(auto, rows[:64], 1)
    for batch in ENSEMBLE_BATCHES:
        block = rows[:batch]
        expected = _ensemble_outputs(oracle, block, 1)
        for part, whole in zip(expected, wide, strict=True):
            np.testing.assert_array_equal(part, whole[:batch])
        for threads in (1, 3, 4):
            for got, want in zip(_ensemble_outputs(auto, block, threads), expected, strict=True):
                np.testing.assert_array_equal(got, want)
    for row in rows[:3]:
        single = _ensemble_outputs(auto, row[None, :], 1)
        np.testing.assert_array_equal(
            single[0][0], np.asarray(auto.decode(np.ascontiguousarray(row))))


@pytest.mark.parametrize("axis", sorted(AXES))
@pytest.mark.parametrize("precision", ("i16", "i8"))
def test_integer_ensemble_crossover_reads_back_and_publishes_its_reason(precision, axis):
    """explain() and the counters agree on either side of the crossover: below it
    the call runs per shot and names the crossover, at it the engine runs."""
    pcm = _adversarial_pcm(seed=23)
    rows = _syndromes(pcm, 96, seed=29, in_image=True)
    rows = rows[rows.any(axis=1)]
    decoder = _ensemble("EnsembleBpDecoder", pcm, precision, axis, collect_statistics=True,
                        _simd_mode=ensemble_native.SerialEnsembleSimdMode.Force)
    crossover = _crossover(decoder)
    if crossover is None and process_scalar_capped():
        pytest.skip("under a scalar cap the int16 store runs every call per shot")
    assert crossover is not None and crossover >= 2
    # Compare against this host's admitted tile.
    decoder.batch_decode(np.ascontiguousarray(rows[:crossover]), num_threads=1)
    wide = int(decoder.counters["selected_vector_width"])
    # The i8 tile fits twice as many shots in the same ISA register.
    assert wide in tuple(w * (2 if precision == "i8" else 1)
                         for w in cross_shot_widths("i16"))
    for shots in sorted({1, crossover - 1, crossover}):
        if shots == 0:
            continue
        explained = decoder.explain(shots, num_threads=1)
        decoder.batch_decode(np.ascontiguousarray(rows[:shots]), num_threads=1)
        counters = decoder.counters
        if shots < crossover:
            assert not explained["routes"]["cross_shot"]["consulted"]
            if shots > 1:
                assert counters["adopted_shots"] == counters["dense_tiles"] == 0
                # A one-shot call may adopt the node lane; a thin batch's
                # worker clones run the store's per-shot object.
                assert explained["effective_executor_reason"] == INTEGER_CROSSOVER_REASON
                assert counters["auto_fallback_reason"] == INTEGER_CROSSOVER_REASON
                member_width = int(counters["selected_vector_width"])
                # The int16 edge object and the tile have the same width, as have int8's on
                # NEON; the flags and the reason tell them apart.
                assert member_width < wide or (
                    axis == "horizontal" and member_width == wide and
                    (precision == "i16" or (is_neon_build() and wide == 16)))
        else:
            assert explained["routes"]["cross_shot"]["consulted"]
            assert counters["auto_fallback_reason"] != INTEGER_CROSSOVER_REASON
            assert int(counters["selected_vector_width"]) == wide
            assert counters["adopted_shots"] == shots
            assert counters["dense_tiles"] > 0


def test_int16_one_shot_batch_runs_the_integer_member_kernel():
    """A ShotParallel one-row int16 batch is decode(): the integer member kernel
    (its wide rows on the int16 edge-row object)."""
    pcm = _adversarial_pcm(seed=23)
    rows = _syndromes(pcm, 16, seed=29, in_image=True)
    row = next(r for r in rows if r.any())
    decoder = _ensemble("EnsembleBpDecoder", pcm, "i16", "horizontal",
                        _execution_policy=ensemble_native.SerialEnsembleExecutionPolicy.ShotParallel)
    batch = decoder.explain(1)
    single = decoder.explain(1, entry_point="single")
    assert batch["effective_executor"] == single["effective_executor"]
    assert batch["object_prepared"] and not batch["routes"]["cross_shot"]["consulted"]
    decoder.batch_decode(np.ascontiguousarray(row[None, :]), num_threads=1)
    counters = decoder.counters
    witness = f"{str(counters['selected_backend']).split('.')[-1]} w{int(counters['selected_vector_width'])}"
    assert witness == batch["effective_executor"]
    # The witness alone cannot name the tile: the int16 edge-row object fills
    # the same word lanes. The route record does, after the call too.
    assert not decoder.explain(1)["routes"]["cross_shot"]["consulted"]


def _wide_rows_pcm() -> np.ndarray:
    """Every check row at twenty edges, past the int16 edge-row object's
    sixteen-edge licence, so a live shot's member kernel runs the edge row."""
    return ragged_matrix([20] * 16, 96, 41)


@pytest.mark.parametrize("collect_statistics", (False, True))
@pytest.mark.parametrize("cls_name", ("EnsembleBpDecoder", "EnsembleBpLsdDecoder",
                                      "EnsembleBpOsdDecoder"))
@int16_store_or_skip()
def test_int16_thin_batch_witness_does_not_depend_on_shot_order(cls_name, collect_statistics):
    """A thin int16 batch runs per shot on worker clones; its backend witness is
    the widest member kernel a worker ran, so a zero shot (which runs no round)
    never erases a live shot's edge-row witness, whichever comes first."""
    pcm = _wide_rows_pcm()
    error = np.zeros(pcm.shape[1], dtype=np.uint8)
    error[[5, 40]] = 1
    live = (pcm.astype(np.int64) @ error % 2).astype(np.uint8)
    assert live.any()
    extra = {} if cls_name == "EnsembleBpDecoder" else {"correction_limit": 1}
    decoder = decoder_named(cls_name)(
        pcm, channel_probs=[0.04] * pcm.shape[1], max_iterations=8, ensemble_size=8,
        precision="i16", seed=5, axes=[ensemble_native.SerialEnsembleAxis.HorizontalChecks],
        # Random-permutation members decline the node lane, so each live shot
        # runs the integer member kernel and its edge rows.
        layered=False, collect_statistics=collect_statistics,
        _execution_policy=ensemble_native.SerialEnsembleExecutionPolicy.ShotParallel, **extra)

    def counters():
        # The pipelines publish their stage-one ensemble's record separately.
        return decoder.counters

    zero_first = np.zeros((5, pcm.shape[0]), dtype=np.uint8)
    zero_first[4] = live
    zero_last = np.zeros_like(zero_first)
    zero_last[0] = live

    def witness(rows, threads):
        decoder.batch_decode(np.ascontiguousarray(rows), num_threads=threads)
        return route_name(counters())

    decoder.decode(np.ascontiguousarray(live))
    single = route_name(counters())
    for threads in (1, 3):
        assert witness(zero_first, threads) == single
        assert witness(zero_last, threads) == single
    if process_scalar_capped() or ldpc.simd_backend() not in ("avx2", "avx512", "neon"):
        assert single == "Scalar w1"
    elif ldpc.simd_backend() == "neon":
        assert single == "Neon w8"
    else:
        assert single in ("Avx2 w16", "Avx512 w32")
    # A standalone zero shot runs no round and says so.
    decoder.decode(np.zeros(pcm.shape[0], dtype=np.uint8))
    assert int(counters()["selected_vector_width"]) == 1


TRANSFORMS = {
    "default": {},
    "offset_clamp": dict(min_sum_offset=0.5, min_sum_clamp=6.0),
    "normalised": dict(min_sum_normalization=0.75),
}


@pytest.mark.parametrize("transform", sorted(TRANSFORMS))
@pytest.mark.parametrize("axis", sorted(AXES))
@pytest.mark.parametrize("precision", ("i16", "i8"))
def test_integer_ensemble_thin_batches_and_transforms(precision, axis, transform):
    """Zero priors and the min-sum transform steps publish the scalar cap's bytes."""
    pcm = _adversarial_pcm(seed=31)
    rows = _syndromes(pcm, 48, seed=37, in_image=True)
    probs = np.full(pcm.shape[1], 0.04)
    probs[::7] = 0.5  # zero-LLR priors, the integer image of the float grid's +/-0 cell
    extra = dict(TRANSFORMS[transform])
    if precision == "i8":
        # The int8 store runs no min_sum_clamp and refuses one (pinned in
        # test_bp_boundary_validation.py); its offset step still runs here.
        extra.pop("min_sum_clamp", None)
    decoder, scalar = (_ensemble("EnsembleBpDecoder", pcm, precision, axis, backend=backend, probs=probs, **extra)
                       for backend in ("auto", "scalar"))
    for batch in (1, 2, 3, 7, 9, 17):
        block = np.ascontiguousarray(rows[:batch])
        expected = _ensemble_outputs(scalar, block, 1)
        for threads in (1, 3):
            for left, right in zip(_ensemble_outputs(decoder, block, threads), expected, strict=True):
                np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("precision", ("f32", "f64", "i16", "i8"))
@pytest.mark.parametrize("name", ("BpDecoder", "BpLsdDecoder", "BpOsdDecoder"))
def test_a_shot_without_detections_follows_new_ratios(name, precision):
    """Every fault of a ring flips two neighbouring detectors, so all faults together flip none. With negative ratios
    they are the likely answer to the zero syndrome, which needs no BP with positive ones. Each update decides anew."""
    ring = (np.eye(12, dtype=np.uint8) + np.roll(np.eye(12, dtype=np.uint8), 1, axis=1)) % 2
    decoder = getattr(ldpc, name)(ring, channel_probs=0.1, max_iterations=5, precision=precision)
    for ratio, bit in ((2.0, 0), (-2.0, 1), (2.0, 0)):
        decoder.update_llrs(np.full(12, ratio))
        assert (decoder.decode(np.zeros(12, np.uint8)) == bit).all()
        for shots in (1, 3, 40):
            rows, details = decoder.batch_decode(np.zeros((shots, 12), np.uint8), num_threads=1, details=True)
            assert (rows == bit).all() and (np.abs(details.iterations) == bit).all()
