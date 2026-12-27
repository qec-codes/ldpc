"""The refinement after LSD-0 and OSD-0 (``refinement`` on every owner; ``lsd_refine`` and ``osd_refine`` are refused by
name).

A count W keeps up to W nullspace witnesses, for LSD in each gated cluster and for OSD from the free columns past the
fast exit, and lowers the correction's prior weight by toggling them (docs/repair.md, "Refinement"). The exact rules are
held to their references in ``tests/cpp/lsd_refine_parity.cpp`` and ``tests/cpp/osd_solver_parity.cpp``. This module holds
what each owner must show: the keyword reads back, 0 is the plain repair's bytes, every corrected syndrome stays
satisfied, no correction weighs more in prior weight than the plain repair's, some correction moves, the batch, team and
one-shot routes agree on every lane, a channel update reaches every worker, a probability whose prior ratio overflows
weighs its finite log odds, and the refusals are by name.
"""

from __future__ import annotations

import numpy as np
import pytest

import ldpc

stim = pytest.importorskip("stim")
from ldpc.dem import compile_dem  # noqa: E402
from ldpc.sector import SECTOR_ROUTES, SectorModel  # noqa: E402
from _circuits import circuit_matrices, circuit as packaged_circuit  # noqa: E402
from _helpers import decoder_named, ensemble_native, EnsembleBpLsdDecoder, rows_of, SectorDecoder  # noqa: E402

both_repairs = pytest.mark.parametrize("repair", ["Lsd", "Osd"])


def _superdense(distance: int = 5, shots: int = 400, seed: int = 1153):
    circuit = packaged_circuit(f"superdense_uniform_d{distance}_p3e-3")
    detectors, _ = circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return circuit, detectors.astype(np.uint8)


def _assert_refined(matrices, h, syndromes, off_bits, on_bits):
    p = np.asarray(matrices.channel_probs, dtype=np.float64)
    weight = np.log((1 - p) / p)
    satisfied = np.all(((h.astype(np.int64) @ off_bits.T).T & 1) == syndromes, axis=1)
    np.testing.assert_array_equal(((h.astype(np.int64) @ on_bits[satisfied].T).T & 1), syndromes[satisfied])
    np.testing.assert_array_equal(on_bits[~satisfied], off_bits[~satisfied])
    assert np.all(on_bits @ weight <= off_bits @ weight + 1e-6)
    assert np.any(on_bits != off_bits), "the refinement changed no correction on this fixture"


@pytest.mark.parametrize("value", [-1, 1025])
@pytest.mark.parametrize("owner", ["BpLsdDecoder", "LsdDecoder", "BpOsdDecoder", "OsdDecoder"])
def test_the_band_is_refused(owner, value):
    pcm = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    budget = {"max_iterations": 2} if owner.startswith("Bp") else {}
    with pytest.raises(ValueError, match=rf"^{owner}: refinement must be in \[0, 1024\]; got {value}$"):
        decoder_named(owner)(pcm, channel_probs=[0.1] * 3, refinement=value, **budget)


@both_repairs
@pytest.mark.parametrize("precision", ["f32", "f64", "i16", "i8"])
def test_the_pipeline_refines_on_every_lane_and_route(repair, precision):
    circuit, syndromes = _superdense()
    matrices, h = circuit_matrices(circuit)
    cls = decoder_named(f"Bp{repair}Decoder")
    common = dict(channel_probs=matrices.channel_probs, max_iterations=4, precision=precision)
    off = cls(matrices.check_matrix, **common)
    zero = cls(matrices.check_matrix, refinement=0, **common)
    on = cls(matrices.check_matrix, refinement=64, **common)
    assert (off.refinement, zero.refinement, on.refinement) == (0, 0, 64)
    off_bits = rows_of(off.batch_decode(syndromes, num_threads=1))
    np.testing.assert_array_equal(rows_of(zero.batch_decode(syndromes, num_threads=1)), off_bits)
    on_bits = rows_of(on.batch_decode(syndromes, num_threads=1))
    np.testing.assert_array_equal(rows_of(on.batch_decode(syndromes, num_threads=4)), on_bits)
    _assert_refined(matrices, h, syndromes, off_bits, on_bits)
    for i in range(0, len(syndromes), 41):
        assert np.array_equal(np.asarray(on.decode(syndromes[i]), dtype=np.uint8), on_bits[i])


@both_repairs
def test_the_ensemble_refines(repair):
    circuit, syndromes = _superdense()
    matrices, h = circuit_matrices(circuit)
    cls = decoder_named(f"EnsembleBp{repair}Decoder")
    common = dict(channel_probs=matrices.channel_probs, max_iterations=4, ensemble_size=2)
    off = cls(matrices.check_matrix, **common)
    on = cls(matrices.check_matrix, refinement=64, **common)
    assert on.refinement == 64 and off.refinement == 0
    on_bits = rows_of(on.batch_decode(syndromes, num_threads=1))
    np.testing.assert_array_equal(rows_of(on.batch_decode(syndromes, num_threads=4)), on_bits)
    _assert_refined(matrices, h, syndromes, rows_of(off.batch_decode(syndromes, num_threads=1)), on_bits)


@both_repairs
def test_a_standalone_solver_takes_its_channel_as_the_priors(repair):
    circuit, syndromes = _superdense(shots=200)
    matrices, h = circuit_matrices(circuit)
    common = dict(channel_probs=matrices.channel_probs, precision="f64")
    off = decoder_named(f"{repair}Decoder")(matrices.check_matrix, **common)
    on = decoder_named(f"{repair}Decoder")(matrices.check_matrix, refinement=64, **common)
    assert on.refinement == 64 and off.refinement == 0
    off_bits, on_bits = (np.asarray([decoder.decode(s) for s in syndromes], dtype=np.uint8) for decoder in (off, on))
    _assert_refined(matrices, h, syndromes, off_bits, on_bits)


@both_repairs
@pytest.mark.parametrize("precision", ["f64", "i16", "i8"])
def test_a_channel_update_reaches_the_refinement_of_every_worker(repair, precision):
    """The gate and the descent read the owner's prior weights, on the integer lanes the channel as given, in double. So
    an update replaces the priors of the owner and of every worker that cloned the old ones: a team built on the old
    channel publishes, after the update, the bytes of a decoder built on the new one, on shots the change moves."""
    circuit, syndromes = _superdense()
    matrices, _ = circuit_matrices(circuit)
    cls = decoder_named(f"Bp{repair}Decoder")
    p = np.asarray(matrices.channel_probs, dtype=np.float64)
    q = p[np.random.default_rng(1159).permutation(len(p))]
    common = dict(max_iterations=4, precision=precision, refinement=64)
    for key, value in (("probs", q), ("llrs", np.log((1 - q) / q))):
        fresh = cls(matrices.check_matrix, **{f"channel_{key}": value}, **common)
        expected = rows_of(fresh.batch_decode(syndromes, num_threads=1))
        updated = cls(matrices.check_matrix, channel_probs=p, **common)
        assert np.any(rows_of(updated.batch_decode(syndromes, num_threads=4)) != expected)
        (updated.update_channel_probs if key == "probs" else updated.update_llrs)(value)
        np.testing.assert_array_equal(rows_of(updated.batch_decode(syndromes, num_threads=4)), expected)
        np.testing.assert_array_equal(rows_of(updated.batch_decode(syndromes, num_threads=1)), expected)
        for i in range(0, len(syndromes), 41):
            np.testing.assert_array_equal(np.asarray(updated.decode(syndromes[i]), dtype=np.uint8), expected[i])


def test_the_cpu_sector_route_takes_up_to_4096_and_every_other_route_refuses_past_1024_by_name():
    circuit, syndromes = _superdense(shots=64)
    model = SectorModel.from_circuit(circuit)
    wide = ldpc.Vibe(circuit, refinement=4096)
    assert wide.explain()["options"]["refinement"] == 4096
    np.testing.assert_array_equal(wide.batch_decode(syndromes, num_threads=1),
                                  np.array([wide.decode(row, num_threads=1) for row in syndromes]))
    assert SectorDecoder(model, ensemble_size=4, precision="f32", refinement=4096).explain()["options"]["refinement"] == 4096
    with pytest.raises(ValueError, match=r"^Vibe: refinement must be in \[0, 4096\]; got 4097$"):
        ldpc.Vibe(circuit, refinement=4097)
    with pytest.raises(ValueError, match=r"^SectorDecoder: refinement must be in \[0, 4096\]; got 4097$"):
        SectorDecoder(model, ensemble_size=4, precision="f32", refinement=4097)
    beyond = r"the CPU sector-passing decoder takes up to 4096$"
    on_cuda = r"^Vibe: refinement=2048 on CUDA: it takes at most 1024 witnesses; "
    with pytest.raises(ValueError, match=on_cuda + beyond):
        ldpc.Vibe(circuit, refinement=2048, backend="cuda")
    with pytest.raises(ValueError, match=r"^SectorDecoder: refinement=2048 on CUDA: .*" + beyond):
        SectorDecoder(model, ensemble_size=4, precision="f32", refinement=2048, backend="cuda")
    full = r"^Vibe: refinement=2048 on the matrix ensemble \(method='full'\): .*"
    with pytest.raises(ValueError, match=full + beyond):
        ldpc.Vibe(model, method="full", max_iterations=5, refinement=2048)
    pcm = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    with pytest.raises(ValueError, match=r"^Vibe: refinement=2048 on the matrix ensemble: .*" + beyond):
        ldpc.Vibe(pcm, channel_probs=[0.1] * 3, refinement=2048)
    # A matrix names its own bound past 4096 too.
    with pytest.raises(ValueError, match=r"^Vibe: refinement=5000 on the matrix ensemble: .*" + beyond):
        ldpc.Vibe(pcm, channel_probs=[0.1] * 3, refinement=5000)


def test_only_cpu_sector_passing_takes_more_than_1024_witnesses():
    circuit, syndromes = _superdense(shots=16)
    single = ldpc.Vibe(circuit, ensemble_size=1, max_iterations=5, refinement=2048)
    assert single.explain()["options"]["refinement"] == 2048
    assert np.asarray(single.batch_decode(syndromes, num_threads=1)).shape == (16, circuit.num_observables)
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder

    adapter = SinterDecoder(ldpc.Vibe, method="sector_passing", ensemble_size=1, refinement=2048)
    assert adapter.compile_decoder_for_dem(dem=circuit.detector_error_model()) is not None
    for cls in (ldpc.BpLsdDecoder, ldpc.BpOsdDecoder):
        with pytest.raises(ValueError, match=r"refinement must be in \[0, 1024\]; got 2048"):
            cls(circuit, refinement=2048)
        with pytest.raises(ValueError, match=r"refinement must be in \[0, 1024\]; got 2048"):
            SinterDecoder(cls, refinement=2048)


def test_the_small_cluster_enumeration_is_refused_beside_it():
    pcm = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    with pytest.raises(ValueError, match="^BpLsdDecoder: refinement does not combine with "
                                         "_small_cluster_enum_max_bits$"):
        ldpc.BpLsdDecoder(pcm, channel_probs=[0.1] * 3, max_iterations=2, refinement=4,
                           _small_cluster_enum_max_bits=8)


def test_sector():
    circuit, syndromes = _superdense()
    model = SectorModel.from_circuit(circuit)
    off = SectorDecoder(model, ensemble_size=4, precision="f32")
    on = SectorDecoder(model, ensemble_size=4, precision="f32", refinement=16)
    assert on.explain()["options"]["refinement"] == 16
    assert "witnesses" in on.explain()["description"]
    off_bits = off.batch_decode_correction(syndromes, num_threads=1)
    on_bits, on_routes = on.batch_decode_correction(syndromes, num_threads=1, details=True)
    on_routes = on_routes.route
    team_bits, team_routes = on.batch_decode_correction(syndromes, num_threads=4, details=True)
    team_routes = team_routes.route
    np.testing.assert_array_equal(team_bits, on_bits)
    np.testing.assert_array_equal(team_routes, on_routes)
    for i in range(len(syndromes)):
        if SECTOR_ROUTES[on_routes[i]] != "unresolved":
            check = np.zeros(model.detector_count, dtype=np.uint8)
            for column, parent in enumerate(model.parents):
                if on_bits[i, column]:
                    check[list(parent.detectors)] ^= 1
            assert np.array_equal(check, syndromes[i])
    assert np.any(np.asarray(on_bits) != np.asarray(off_bits))
    for i in range(0, len(syndromes), 53):
        assert np.array_equal(on.decode_correction(syndromes[i]), on_bits[i])


def test_the_sector_refuses_it_beside_the_prior_residual():
    circuit, _ = _superdense(distance=3, shots=1)
    model = SectorModel.from_circuit(circuit)
    with pytest.raises((RuntimeError, ValueError), match="^sector: refinement does not combine with repair_prior_residual"):
        SectorDecoder(model, precision="i16", refinement=8, _repair_prior_residual=True)


_REFINE_KEYS = {"lsd_refine_solves", "lsd_refine_shots", "lsd_refine_admissions", "lsd_refine_witnesses",
                "lsd_refine_moves", "lsd_refine_arena_full", "lsd_refine_arena_full_shots"}


def test_the_sector_counters_carry_the_refine_keys_only_when_on():
    circuit, syndromes = _superdense()
    model = SectorModel.from_circuit(circuit)
    off = SectorDecoder(model, ensemble_size=4, precision="f32")
    on = SectorDecoder(model, ensemble_size=4, precision="f32", refinement=16)
    off.batch_decode_correction(syndromes, num_threads=2)
    on.batch_decode_correction(syndromes, num_threads=2)
    assert not (_REFINE_KEYS & set(off.counters))
    counts = {key: on.counters[key] for key in _REFINE_KEYS}
    assert counts["lsd_refine_solves"] > 0 and counts["lsd_refine_witnesses"] > 0
    assert counts["lsd_refine_shots"] <= counts["lsd_refine_solves"]
    assert counts["lsd_refine_arena_full_shots"] <= counts["lsd_refine_arena_full"] <= counts["lsd_refine_solves"]
    team = SectorDecoder(model, ensemble_size=4, precision="f32", refinement=16)
    team.batch_decode_correction(syndromes, num_threads=4)
    assert {key: team.counters[key] for key in _REFINE_KEYS} == counts
    on.batch_decode_correction(np.zeros_like(syndromes[:8]), num_threads=1)  # nothing to repair: present and zero
    assert all(on.counters[key] == 0 for key in _REFINE_KEYS)


_BY_SECTOR = ("lsd_refine_solves", "lsd_refine_witnesses", "lsd_refine_moves")


@pytest.mark.parametrize("proof", ["logical_sector", "syndrome"])
def test_the_sector_counters_read_the_repairs_and_the_refinement_back_per_sector(proof):
    """sector_repairs and the refinement's solves, witnesses and moves read back per sector: the repairs' pair sums to
    the total, the refinement's to the totals less a full fallback's, and the
    checkpoint-0 solves are among the repairs. Under the logical-sector proof only the proof sector's terminal and
    checkpoint-0 repairs run, so the other sector's are auxiliary certificates alone."""
    circuit, syndromes = _superdense()
    model = SectorModel.from_circuit(circuit)
    on = SectorDecoder(model, ensemble_size=4, precision="f32", refinement=16, proof=proof)
    on.batch_decode(syndromes, num_threads=2)
    counters = on.counters
    assert sum(counters["sector_repairs_by_sector"]) == counters["sector_repairs"] > 0
    assert 0 <= counters["checkpoint0_repairs"] <= counters["sector_repairs"]
    for key in _BY_SECTOR:  # the totals also count a full fallback's solves
        pair = counters[f"{key}_by_sector"]
        assert len(pair) == 2 and (sum(pair) == counters[key] if counters["full_fallbacks"] == 0
                                   else sum(pair) <= counters[key]), key
    if proof == "syndrome":
        assert min(counters["sector_repairs_by_sector"]) > 0  # both sectors repaired
    team = SectorDecoder(model, ensemble_size=4, precision="f32", refinement=16, proof=proof)
    team.batch_decode(syndromes, num_threads=4)
    assert {key: team.counters[key] for key in ("sector_repairs_by_sector", "checkpoint0_repairs",
                                                *(f"{key}_by_sector" for key in _BY_SECTOR))} == {
        key: counters[key] for key in ("sector_repairs_by_sector", "checkpoint0_repairs",
                                       *(f"{key}_by_sector" for key in _BY_SECTOR))}
    off = SectorDecoder(model, ensemble_size=4, precision="f32", proof=proof)
    off.batch_decode(syndromes, num_threads=2)
    assert "lsd_refine_solves_by_sector" not in off.counters  # the refinement's counts exist only where it runs
    assert sum(off.counters["sector_repairs_by_sector"]) == off.counters["sector_repairs"]


def test_the_ensemble_reads_back_its_refine_counts_under_statistics():
    circuit, syndromes = _superdense()
    matrices, _ = circuit_matrices(circuit)
    common = dict(channel_probs=matrices.channel_probs, max_iterations=4, ensemble_size=2)
    assert EnsembleBpLsdDecoder(matrices.check_matrix, **common).lsd_refine_counters is None
    quiet = EnsembleBpLsdDecoder(matrices.check_matrix, refinement=64, **common)
    quiet.batch_decode(syndromes, num_threads=2)
    assert quiet.lsd_refine_counters is None
    loud = EnsembleBpLsdDecoder(matrices.check_matrix, refinement=64, collect_statistics=True, **common)
    loud.batch_decode(syndromes, num_threads=2)
    counts = loud.lsd_refine_counters
    assert set(counts) == _REFINE_KEYS and counts["lsd_refine_solves"] > 0
    assert counts["lsd_refine_shots"] == counts["lsd_refine_solves"]  # one repair row a shot here
    one = EnsembleBpLsdDecoder(matrices.check_matrix, channel_probs=matrices.channel_probs,
                               max_iterations=4, ensemble_size=1, refinement=64, collect_statistics=True)
    one.batch_decode(syndromes, num_threads=1)
    assert one.lsd_refine_counters == dict.fromkeys(_REFINE_KEYS, 0)  # the bypass publishes no solve


def test_distinct_refined_repairs_close_the_shot_once():
    """A refined shot can have several solves and witnesses on several workers."""
    circuit, syndromes = _superdense(shots=128)
    matrices, _ = circuit_matrices(circuit)
    options = dict(
        channel_probs=matrices.channel_probs, max_iterations=3, ensemble_size=8, correction_limit=8,
        _execution_policy=ensemble_native.SerialEnsembleExecutionPolicy.PathParallelLatency,
        refinement=64, collect_statistics=True, failure_aggregate="both",
    )
    reference = EnsembleBpLsdDecoder(matrices.check_matrix, _tail_solver="Serial", **options)
    team = EnsembleBpLsdDecoder(matrices.check_matrix, **options)
    # Grow the pool on a batch first. A subsequent shot reads only its own
    # solves, including when fewer slots run and the others stay idle.
    team.batch_decode(syndromes, num_threads=4)
    reached = False
    for syndrome in syndromes:
        np.testing.assert_array_equal(team.decode(syndrome), reference.decode(syndrome))
        counts = team.lsd_refine_counters
        assert counts == reference.lsd_refine_counters
        if counts["lsd_refine_solves"] > 1:
            reached = True
            assert counts["lsd_refine_shots"] == 1
            assert counts["lsd_refine_witnesses"] > 0
            width = min(team.counters["effective_workers"], team.lsd_invocations)
            assert team.counters['repair_active_workers'] == width - 1
    assert reached
    for start in range(0, len(syndromes), 3):
        block = syndromes[start:start + 3]
        np.testing.assert_array_equal(team.batch_decode(block), reference.batch_decode(block))
        assert team.lsd_refine_counters == reference.lsd_refine_counters


@pytest.mark.parametrize("owner", ["LsdDecoder", "OsdDecoder"])
def test_a_solver_without_priors_refuses_the_count_naming_refinement(owner):
    # A per-call LLR vector orders the solve but is no prior weight: the native refusal says refinement.
    pcm = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    decoder = getattr(ldpc, owner)(pcm, refinement=4)
    with pytest.raises(RuntimeError, match=f"^{owner} refinement needs the owner's prior weights$"):
        decoder.decode(np.asarray([1, 0], dtype=np.uint8), llrs=np.full(3, 2.0))


@pytest.mark.parametrize("owner", ["OsdDecoder", "BpOsdDecoder"])
def test_the_lsd_enumeration_is_not_named_as_a_refinement_conflict(owner):
    # The enumeration is LSD-0's: beside OSD-0 it is refused as the keyword it is.
    pcm = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    budget = {} if owner == "OsdDecoder" else {"max_iterations": 2}
    with pytest.raises((TypeError, ValueError), match="small_cluster_enum_max_bits") as error:
        getattr(ldpc, owner)(pcm, channel_probs=[0.1] * 3, refinement=4, _small_cluster_enum_max_bits=8, **budget)
    assert "does not combine" not in str(error.value)


def test_a_tiny_positive_probability_weighs_its_finite_log_odds():
    # The only solutions of s = [1, 1] are [1, 0, 0] (about 744.4 LLR) and [0, 1, 1] (800), one witness apart.
    # 2^-1074 has finite log odds although (1 - p) / p overflows: the cheaper solution stands.
    h = np.array([[1, 1, 0], [1, 0, 1]], dtype=np.uint8)
    decoder = ldpc.BpOsdDecoder(h, channel_probs=[2.0 ** -1074, np.exp(-400.0), np.exp(-400.0)], precision="f64",
                                 max_iterations=0, refinement=1)
    np.testing.assert_array_equal(decoder.decode(np.array([1, 1], np.uint8)), [1, 0, 0])


# H = [[1,1,0],[1,0,1]] with syndrome 11: column 0 alone, or columns 1 and 2 at
# a prior weight of 500 each. In binary64 the refinement's prior ratio
# (1 - p) / p overflows exactly for 0 < p <= 2^-1024; such a probability weighs
# log1p(-p) - log(p), at most about 744.4, so column 0 alone is the lighter
# correction (the clamp of p = 0, +2048, makes it the heavier).
_TWO_ROUTES = np.asarray([[1, 1, 0], [1, 0, 1]], dtype=np.uint8)
_LIMIT = 2.0 ** -1024
_STEP = 2.0 ** -1074  # the subnormal spacing


def _refining(owner, first_prob, pair=500.0, refine=8, **extra):
    # One BP round fails the shot on the ensembles, so every owner hands it to the refining repair.
    probs = [first_prob, 1.0 / (1.0 + float(np.exp(pair))), 1.0 / (1.0 + float(np.exp(pair)))]
    if owner.startswith("Ensemble"):
        extra = {"max_iterations": 1, "ensemble_size": 2, **extra}
    elif owner.startswith("Bp"):
        extra = {"max_iterations": 0, **extra}
    return decoder_named(owner)(_TWO_ROUTES, channel_probs=probs, precision="f64", refinement=refine, **extra)


def _two_routes_row(decoder):
    return np.asarray(decoder.decode(np.asarray([1, 1], dtype=np.uint8)), dtype=np.uint8)


@pytest.mark.parametrize("owner", ["OsdDecoder", "LsdDecoder", "BpOsdDecoder", "BpLsdDecoder",
                                   "EnsembleBpOsdDecoder", "EnsembleBpLsdDecoder"])
@pytest.mark.parametrize("p", [_LIMIT, _LIMIT - _STEP, 1e-310, _STEP], ids=["at", "below", "deep", "smallest"])
def test_a_probability_whose_prior_ratio_overflows_weighs_its_finite_log_odds_while_refining(owner, p):
    np.testing.assert_array_equal(_two_routes_row(_refining(owner, p)), [1, 0, 0])


@pytest.mark.parametrize("owner", ["OsdDecoder", "LsdDecoder", "BpOsdDecoder", "BpLsdDecoder",
                                   "EnsembleBpOsdDecoder", "EnsembleBpLsdDecoder"])
def test_a_probability_above_one_weighs_as_one_while_refining(owner, monkeypatch):
    # The constructor refuses p > 1. The native owners behind it read it as 1, the refinement's weight too.
    monkeypatch.setattr(ldpc._decoders.resolve, "refuse_non_probability", lambda *_: None)
    one = _two_routes_row(_refining(owner, 1.0, pair=0.01))
    np.testing.assert_array_equal(_two_routes_row(_refining(owner, 1.0 + 1e-12, pair=0.01)), one)
    np.testing.assert_array_equal(_two_routes_row(_refining(owner, 1.5, pair=0.01)), one)


@pytest.mark.parametrize("precision", ["i16", "i8"])
@pytest.mark.parametrize("owner", ["BpOsdDecoder", "BpLsdDecoder"])
def test_an_integer_lane_refuses_an_unweighable_refinement_prior_as_the_float_lanes_do(owner, precision):
    probs = [float("nan"), 0.01, 0.01]
    for lane in ("f64", precision):
        with pytest.raises(ValueError, match="must be probabilities from 0 to 1; got nan"):
            decoder_named(owner)(_TWO_ROUTES, channel_probs=probs, precision=lane, refinement=8, max_iterations=1)
        decoder = decoder_named(owner)(_TWO_ROUTES, channel_probs=[0.01] * 3, precision=lane, refinement=8,
                                       max_iterations=1)
        with pytest.raises(ValueError, match="update_channel_probs: channel_probs must be probabilities from 0 to 1; got nan"):
            decoder.update_channel_probs(probs)


@pytest.mark.parametrize("owner", ["OsdDecoder", "LsdDecoder", "BpOsdDecoder", "BpLsdDecoder",
                                   "EnsembleBpOsdDecoder", "EnsembleBpLsdDecoder"])
def test_the_smallest_positive_probability_weighs_its_log_odds_while_refining(owner):
    # 2^-1074 weighs log1p(-p) - log(p), about 744.44: the refinement keeps column 0 against a pair 0.1 heavier
    # and takes the pair 0.1 lighter, which order 0 alone does not choose.
    weight = float(np.log1p(-_STEP) - np.log(_STEP))
    for pair, row in ((weight / 2 + 0.05, [1, 0, 0]), (weight / 2 - 0.05, [0, 1, 1])):
        np.testing.assert_array_equal(_two_routes_row(_refining(owner, _STEP, pair=pair)), row)
        np.testing.assert_array_equal(_two_routes_row(_refining(owner, _STEP, pair=pair, refine=0)), [1, 0, 0])


@pytest.mark.parametrize("p", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_a_non_finite_probability_is_refused_by_name_while_refining(p):
    with pytest.raises(ValueError, match="must be probabilities from 0 to 1; got (inf|nan)"):
        _refining("BpOsdDecoder", p)


@pytest.mark.parametrize("owner", ["BpOsdDecoder", "BpLsdDecoder"])
def test_a_channel_update_with_an_overflowing_prior_ratio_weighs_its_finite_log_odds_while_refining(owner):
    # Column 0 at the smallest positive probability weighs about 744.44: less than two columns of 500, more than two
    # of 372. Its clamped weight at p = 0 loses to the pair the decoder starts with.
    decoder = _refining(owner, 0.0)
    np.testing.assert_array_equal(_two_routes_row(decoder), [0, 1, 1])
    for weight, row in ((500, [1, 0, 0]), (372, [0, 1, 1]), (500, [1, 0, 0])):
        decoder.update_channel_probs([_STEP, float(np.exp(-weight)), float(np.exp(-weight))])
        np.testing.assert_array_equal(_two_routes_row(decoder), row)


def test_an_overflowing_prior_ratio_is_accepted_without_the_refinement():
    decoder = ldpc.BpOsdDecoder(_TWO_ROUTES, channel_probs=[_LIMIT, 0.01, 0.01], max_iterations=0, precision="f64")
    assert decoder.refinement == 0


@pytest.mark.parametrize("owner", ["OsdDecoder", "BpOsdDecoder"])
def test_a_probability_just_above_the_limit_keeps_its_finite_prior_weight(owner):
    # log((1 - p) / p) of the next probability above 2^-1024 is about 709.8,
    # lighter than the two columns of weight 500 that also satisfy 11.
    np.testing.assert_array_equal(_two_routes_row(_refining(owner, _LIMIT + _STEP)), [1, 0, 0])


@pytest.mark.parametrize("owner", ["OsdDecoder", "BpOsdDecoder"])
@pytest.mark.parametrize("p, row", [(0.0, [0, 1, 1]), (1.0, [1, 0, 0])], ids=["zero", "one"])
def test_the_endpoints_keep_their_clamped_prior_weights(owner, p, row):
    # p = 0 weighs +2048 (the upper clamp) and p = 1 weighs -2048 (the lower).
    np.testing.assert_array_equal(_two_routes_row(_refining(owner, p)), row)


@pytest.mark.parametrize("cls", ["BpOsdDecoder", "EnsembleBpOsdDecoder"])
def test_cuda_takes_it_and_reads_it_back(cls):
    # The device stage and its CPU identity are pinned in tests/cuda/test_cuda_refinement.py.
    if "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"]:
        pytest.skip("CUDA build required")
    pcm = np.asarray([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    decoder = decoder_named(cls)(pcm, channel_probs=[0.1] * 3, max_iterations=2, backend="cuda", refinement=8)
    assert decoder.refinement == 8


def test_sinter_hands_it_to_the_repair_classes():
    stim = pytest.importorskip("stim")
    pytest.importorskip("sinter")
    from ldpc.sinter_decoder import SinterDecoder

    dem = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.1) D0 D1\nerror(0.1) D1")
    for cls in (ldpc.BpOsdDecoder, ldpc.BpLsdDecoder):
        adapter = SinterDecoder(cls, max_iterations=4, refinement=8)
        assert adapter.configuration()["keywords"]["refinement"] == 8
        assert adapter.compile_decoder_for_dem(dem=dem)._decoder.refinement == 8


@pytest.mark.parametrize("owner", ["OsdDecoder", "BpOsdDecoder"])
def test_a_window_takes_it_as_the_class_does(owner):
    """A window hands the count to its inner class: one window over every round decodes the class's own rows, at 4 as
    at 0, and the inner reads the count back."""
    from ldpc.window import detector_rounds_from_coordinates

    circuit, detectors = _superdense(3, shots=120)
    rounds = np.asarray(detector_rounds_from_coordinates(circuit, time_coordinate=2))
    budget = {} if owner == "OsdDecoder" else {"max_iterations": 8}
    cls = getattr(ldpc, owner)
    for count in (4, 0):
        whole = cls(circuit, refinement=count, **budget)
        windowed = cls(circuit, detector_rounds=rounds, window=int(rounds.max()) + 1, refinement=count, **budget)
        assert windowed._decoder._inners[0].refinement == count
        for entry in ("decode", "decode_correction"):
            for row in detectors:
                np.testing.assert_array_equal(np.asarray(getattr(windowed, entry)(row)),
                                              np.asarray(getattr(whole, entry)(row)))
    # A window of two rounds builds and decodes at a positive count as well.
    windowed = cls(circuit, detector_rounds=rounds, window=2, refinement=4, **budget)
    assert np.asarray(windowed.batch_decode(detectors)).shape[0] == len(detectors)


def test_vibes_window_takes_it_as_vibe_does():
    """On Vibe's composed matrix route, OSD-0's count reaches the window's inner ensemble as the class keyword: one
    window over every round decodes Vibe's own rows at 4 as at 0."""
    from ldpc.window import detector_rounds_from_coordinates

    circuit, detectors = _superdense(3, shots=80)
    matrices = compile_dem(circuit.detector_error_model(decompose_errors=False))
    rounds = np.asarray(detector_rounds_from_coordinates(circuit, time_coordinate=2))
    keywords = dict(channel_probs=matrices.channel_probs, logical_observables=matrices.logical_observables,
                    max_iterations=5, repair="osd")
    for count in (4, 0):
        whole = ldpc.Vibe(matrices.check_matrix, refinement=count, **keywords)
        windowed = ldpc.Vibe(matrices.check_matrix, refinement=count, detector_rounds=rounds,
                              window=int(rounds.max()) + 1, **keywords)
        assert windowed._decoder._inners[0].refinement == count
        for row in detectors:
            np.testing.assert_array_equal(np.asarray(windowed.decode(row)), np.asarray(whole.decode(row)))
    ldpc.Vibe(matrices.check_matrix, refinement=4, detector_rounds=rounds, window=2, **keywords)


def test_the_sinter_vibe_adapter_reads_the_count_as_vibe_does():
    from ldpc.sinter_decoder import SinterDecoder

    circuit, _ = _superdense(3, shots=1)
    dem = circuit.detector_error_model(decompose_errors=False)
    vibe = ldpc.Vibe(dem, method="full", max_iterations=5, refinement=32)
    assert vibe.refinement == 32
    adapter = SinterDecoder(ldpc.Vibe, method="full", max_iterations=5, refinement=32)
    assert adapter.configuration() == {"decoder": adapter.name, **vibe.configuration()}
    assert SinterDecoder.from_configuration(vibe.configuration()).configuration() == adapter.configuration()
    SinterDecoder(ldpc.Vibe, method="full", max_iterations=5, repair=None, refinement=0)  # as Vibe takes it
    ldpc.Vibe(dem, method="full", max_iterations=5, repair=None, refinement=0)
