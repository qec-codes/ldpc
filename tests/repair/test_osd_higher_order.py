"""OSD-E, OSD-CS, LSD-E and LSD-CS under ldpc2's keywords, on ``ldpc.BpOsdDecoder`` and ``ldpc.BpLsdDecoder``.

A positive order runs from ``ldpc._order``, which the first decoder that asks for one loads; order 0 under the same
keywords is the plain class. Only these two classes run a positive order; the matching standalone and ensemble
repairs also accept their own method with order zero. The search itself is held to dense references by
``tests/cpp/higher_order_decoder.cpp``.
"""

from __future__ import annotations

import itertools
import os

import numpy as np
import pytest

import ldpc
from _helpers import random_case
from _subprocess import run_ldpc_python
from test_fork_openmp import _FORK_UNDER_SANITIZER

_CUDA = "cuda" in ldpc._decoder_support_matrix()["BpDecoder"]
_OTHER_CLASSES = ("OsdDecoder", "LsdDecoder", "BpDecoder", "Vibe", "_EnsembleBpOsdDecoder", "_EnsembleBpLsdDecoder")
_REFUSAL = ("'{keyword}' is ldpc2's keyword; ldpc.BpOsdDecoder takes osd_method= and osd_order=, ldpc.BpLsdDecoder "
            "lsd_method= and lsd_order=, and every other class runs order 0; omit it")
_SEARCHES = [(repair, f"{repair.upper()}_{search}") for repair in ("osd", "lsd") for search in ("E", "CS")]


def _class(repair: str):
    return ldpc.BpOsdDecoder if repair == "osd" else ldpc.BpLsdDecoder


def _case(seed: int = 5, checks: int = 8, bits: int = 18):
    """A sparse matrix, distinct priors and the syndromes of 200 sampled errors."""
    pcm, _ = random_case(seed, checks, bits)
    rng = np.random.default_rng(seed)
    probs = rng.uniform(0.02, 0.3, bits)
    return pcm, probs, ((rng.random((200, bits)) < probs) @ pcm.T % 2).astype(np.uint8)


def _costs(rows: np.ndarray, probs: np.ndarray) -> np.ndarray:
    return np.asarray(rows) @ -np.log(probs)


def test_the_module_loads_with_the_first_positive_order() -> None:
    done = run_ldpc_python("""
import sys, ldpc
build = lambda cls, **k: cls([[1, 1, 0], [0, 1, 1]], channel_probs=[0.1] * 3, **k)
build(ldpc.BpOsdDecoder, osd_method="OSD_CS", osd_order=0), build(ldpc.BpLsdDecoder, lsd_order=0)
assert "ldpc._order" not in sys.modules
decoder = build(ldpc.BpOsdDecoder, osd_method="OSD_CS", osd_order=1)
assert "ldpc._order" in sys.modules and isinstance(decoder, ldpc.BpOsdDecoder)
""")
    assert done.returncode == 0, done.stderr


@_FORK_UNDER_SANITIZER
def test_a_child_forked_after_the_modules_team_decodes_with_the_main_module() -> None:
    """The parent opens its OpenMP teams through ``ldpc._order`` alone, at the first batch and not at construction; the
    child's teams, in either module, run."""
    if not hasattr(os, "fork") or ldpc._core._one_worker_a_core(2) < 2:
        pytest.skip("thread-budget: needs fork and two physical cores for a team")
    done = run_ldpc_python("""
import os, signal
import numpy as np, ldpc
rng = np.random.default_rng(4)
pcm = (rng.random((30, 80)) < 0.1).astype(np.uint8)
shots = ((rng.random((256, 80)) < 0.05) @ pcm.T % 2).astype(np.uint8)
build = lambda **k: ldpc.BpOsdDecoder(pcm, channel_probs=[0.05] * 80, max_iterations=3, **k)
plain, ordered = build(), build(osd_method="OSD_CS", osd_order=3)
assert not ldpc._order._openmp_pool_opened()
ordered.batch_decode(shots, num_threads=2)
assert ldpc._order._openmp_pool_opened()
child = os.fork()
if child == 0:
    signal.alarm(20)
    for decoder in (plain, ordered):
        decoder.batch_decode(shots, num_threads=2)
    os._exit(0)
assert os.waitpid(child, 0)[1] == 0
""")
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("precision", ("f32", "f64"))
@pytest.mark.parametrize("repair,method", _SEARCHES)
def test_a_higher_order_raises_no_cost_and_lowers_some_on_every_entry(repair: str, method: str, precision: str) -> None:
    pcm, probs, syndromes = _case()
    logicals = random_case(9, 3, pcm.shape[1])[0]
    build = dict(channel_probs=probs, max_iterations=2, precision=precision)
    order = {f"{repair}_method": method.lower(), f"{repair}_order": 4}
    order0 = _class(repair)(pcm, **build)
    plain = _costs(order0.batch_decode(syndromes), probs)
    decoder = _class(repair)(pcm, **build, **order)
    rows, details = decoder.batch_decode(syndromes, num_threads=3, details=True)
    assert details.converged.all() and ((rows @ pcm.T) % 2 == syndromes).all()
    costs = _costs(rows, probs)
    assert (costs <= plain + 1e-5).all() and (costs < plain - 1e-3).any()
    np.testing.assert_array_equal(rows, [decoder.decode(shot) for shot in syndromes])
    np.testing.assert_array_equal(
        _class(repair)(pcm, **build, **order, logical_observables=logicals).batch_decode(syndromes),
        rows @ logicals.T % 2)
    assert (getattr(decoder, f"{repair}_method"), getattr(decoder, f"{repair}_order")) == (method, 4)
    assert decoder.refinement == 0 and set(dir(type(order0))) <= set(dir(decoder))
    assert decoder.explain(shots=64) == order0.explain(shots=64)
    record = decoder.configuration()
    assert record[f"{repair}_method"] == method and record[f"{repair}_order"] == 4


@pytest.mark.parametrize("precision", ("f32", "f64"))
@pytest.mark.parametrize("repair,method", _SEARCHES)
def test_the_refinement_starts_from_the_searchs_correction(repair: str, method: str, precision: str) -> None:
    pcm, _ = random_case(5, 30, 90)
    rng = np.random.default_rng(5)
    probs = np.exp(-rng.uniform(5, 8, 90))
    syndromes = ((rng.random((200, 90)) < 0.15) @ pcm.T % 2).astype(np.uint8)
    build = dict(channel_probs=probs, max_iterations=2, precision=precision)
    build |= {f"{repair}_method": method, f"{repair}_order": 3}
    first = _class(repair)(pcm, **build)
    want = first.batch_decode(syndromes)
    assert first.refinement == 0
    np.testing.assert_array_equal(_class(repair)(pcm, refinement=0, **build).batch_decode(syndromes), want)
    decoder = _class(repair)(pcm, refinement=16, **build)
    rows, details = decoder.batch_decode(syndromes, num_threads=3, details=True)
    assert details.converged.all() and ((rows @ pcm.T) % 2 == syndromes).all()
    odds = np.log1p(-probs) - np.log(probs)
    assert (rows @ odds <= want @ odds + 1e-3).all() and (rows @ odds < want @ odds - 1).any()
    np.testing.assert_array_equal(rows, [decoder.decode(shot) for shot in syndromes])
    assert decoder.refinement == decoder.configuration()["refinement"] == 16


@pytest.mark.parametrize("repair", ("osd", "lsd"))
def test_the_packed_batch_is_the_byte_batch(repair: str) -> None:
    """A shot that no correction satisfies is a row there too, and a refused call reports no work."""
    pcm, probs, syndromes = _case()
    pcm = np.vstack([pcm, pcm[:1]])
    syndromes = np.hstack([syndromes, syndromes[:, :1]])
    syndromes[::7, -1] ^= 1
    decoder = _class(repair)(pcm, channel_probs=probs, max_iterations=2,
                             **{f"{repair}_method": f"{repair.upper()}_CS", f"{repair}_order": 3})
    want, details = decoder.batch_decode(syndromes, details=True)
    failed = decoder.last_batch_bp_failed_shots
    assert not details.converged[::7].any() and failed > 0
    packed = np.packbits(syndromes, axis=1, bitorder="little")
    rows, flags = decoder.batch_decode(packed, num_threads=2, details=True, bit_packed=True)
    np.testing.assert_array_equal(np.unpackbits(rows, axis=1, bitorder="little")[:, :pcm.shape[1]], want)
    np.testing.assert_array_equal(flags.converged, details.converged)
    assert decoder.last_batch_bp_failed_shots == failed
    with pytest.raises(ValueError):
        decoder.batch_decode(packed[:, :1], num_threads=2, bit_packed=True)
    assert decoder.last_batch_bp_failed_shots == 0


def test_an_order_over_every_free_column_gives_the_cheapest_correction() -> None:
    pcm, probs, syndromes = _case(checks=6, bits=12)
    words = np.array(list(itertools.product((0, 1), repeat=pcm.shape[1])), dtype=np.uint8)
    costs, images = _costs(words, probs), words @ pcm.T % 2
    decoder = ldpc.BpOsdDecoder(pcm, channel_probs=probs, max_iterations=0, precision="f64",
                                osd_method="OSD_E", osd_order=pcm.shape[1])
    rows, details = decoder.batch_decode(syndromes[:40], details=True)
    assert len(rows) == 40 and details.converged.all()
    np.testing.assert_array_equal(rows @ pcm.T % 2, syndromes[:40])
    for syndrome, row in zip(syndromes, rows):
        cheapest = costs[(images == syndrome).all(axis=1)].min()
        assert syndrome.any() == row.any() and _costs(row, probs) == pytest.approx(cheapest, abs=1e-5)


@pytest.mark.parametrize("repair,method", _SEARCHES)
def test_the_search_reads_the_updated_channel(repair: str, method: str) -> None:
    pcm, probs, syndromes = _case()
    build = lambda channel: _class(repair)(pcm, channel_probs=channel, max_iterations=0,  # noqa: E731
                                           **{f"{repair}_method": method, f"{repair}_order": 3})
    decoder = build(probs)
    before = decoder.batch_decode(syndromes, num_threads=2)
    decoder.update_channel_probs(probs[::-1].copy())
    want = build(probs[::-1].copy()).batch_decode(syndromes)
    assert not np.array_equal(want, before)
    np.testing.assert_array_equal(decoder.batch_decode(syndromes, num_threads=2), want)
    for bad in (np.nan, np.inf):
        broken = np.where(np.arange(len(probs)) == 3, bad, probs)
        with pytest.raises(ValueError, match="^update_channel_probs: channel_probs must be probabilities from 0 to 1; got"):
            decoder.update_channel_probs(broken)
        np.testing.assert_array_equal(decoder.batch_decode(syndromes, num_threads=2), want)
        with pytest.raises(ValueError, match="must be probabilities from 0 to 1; got"):
            build(broken)


@pytest.mark.parametrize("repair", ("osd", "lsd"))
def test_a_circuit_and_a_sinter_worker_take_the_order(repair: str) -> None:
    stim = pytest.importorskip("stim")
    pytest.importorskip("sinter")
    from ldpc.dem import compile_dem
    from ldpc.sinter_decoder import SinterDecoder, sinter_decoders

    circuit = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                     after_clifford_depolarization=0.01)
    dem = circuit.detector_error_model()
    model = compile_dem(dem)
    shots = circuit.compile_detector_sampler(seed=3).sample(500)
    order = {"max_iterations": 2, f"{repair}_method": f"{repair.upper()}_CS", f"{repair}_order": 6}
    want = _class(repair)(model.check_matrix, channel_probs=model.channel_probs,
                          logical_observables=model.logical_observables, **order).batch_decode(shots)
    np.testing.assert_array_equal(_class(repair)(circuit, **order).batch_decode(shots), want)
    adapter = SinterDecoder(_class(repair), **order)
    with pytest.raises(ValueError, match="a higher order.*file it under an alias"):
        sinter_decoders(adapter)
    worker = adapter.compile_decoder_for_dem(dem=dem)
    packed = worker.decode_shots_bit_packed(
        bit_packed_detection_event_data=np.packbits(shots, axis=1, bitorder="little"))
    np.testing.assert_array_equal(np.unpackbits(packed, axis=1, bitorder="little")[:, :want.shape[1]], want)


@pytest.mark.parametrize("keywords,sentence", [
    (dict(osd_order=3), "osd_order= needs osd_method='OSD_E' or 'OSD_CS'; got None"),
    (dict(osd_method="OSD_0", osd_order=3), "osd_order= needs osd_method='OSD_E' or 'OSD_CS'; got 'OSD_0'"),
    *((dict(osd_method="Osd_cst", **order), "osd_method= must be 'OSD_0', 'OSD_E' or 'OSD_CS'; got 'Osd_cst'")
      for order in ({}, {"osd_order": 0}, {"osd_order": None}, {"osd_order": 3})),
    *((dict(osd_method="OSD_E", **order), "osd_method='OSD_E' needs an integer osd_order= in [1, 20]; "
       f"got {order.get('osd_order')!r}")
      for order in ({}, {"osd_order": -1}, {"osd_order": 21}, {"osd_order": True}, {"osd_order": 2.0})),
    (dict(osd_method="osd_cs", osd_order=2**31),
     "osd_method='OSD_CS' needs an integer osd_order= in [1, 2147483647]; got 2147483648"),
    (dict(osd_method="OSD_CS", osd_order=3, refinement="8"), "refinement must be an integer; got '8'"),
    (dict(osd_method="OSD_CS", osd_order=3, refinement=-1), "refinement must be in [0, 1024]; got -1"),
    *((dict(osd_method="OSD_CS", osd_order=3, **beside), "osd_order=3 runs on the CPU at precision 'f32' or 'f64', on "
       "the whole problem")
      for beside in (dict(precision="i8"), dict(precision="i16"), dict(backend="cuda"),
                     dict(window=1, detector_rounds=[0, 1]))),
])
def test_an_order_no_lane_runs_is_refused(keywords, sentence: str) -> None:
    with pytest.raises(ValueError) as raised:
        ldpc.BpOsdDecoder([[1, 1, 0], [0, 1, 1]], channel_probs=[0.1] * 3, **keywords)
    assert str(raised.value) == f"BpOsdDecoder: {sentence}"


@pytest.mark.parametrize("repair", ("osd", "lsd"))
def test_cuda_refuses_a_positive_order(repair: str) -> None:
    order = {f"{repair}_method": f"{repair.upper()}_CS", f"{repair}_order": 1}
    with pytest.raises(ValueError, match=f"^{_class(repair).__name__}: {repair}_order=1 runs on the CPU at precision 'f32' or "
                                         "'f64', on the whole problem$"):
        _class(repair)([[1, 1, 0], [0, 1, 1]], channel_probs=[0.1] * 3, backend="cuda", **order)


def test_the_small_cluster_enumeration_takes_no_order() -> None:
    build = dict(channel_probs=[0.1] * 3, lsd_method="LSD_CS", lsd_order=2)
    with pytest.raises(ValueError, match="^BpLsdDecoder: lsd_order= does not combine with _small_cluster_enum"):
        ldpc.BpLsdDecoder([[1, 1, 0], [0, 1, 1]], _small_cluster_enum_max_bits=4, **build)
    assert ldpc.BpLsdDecoder([[1, 1, 0], [0, 1, 1]], _small_cluster_enum_max_bits=0, **build).lsd_order == 2


@pytest.mark.parametrize("backend", ("auto", "cuda") if _CUDA else ("auto",))
@pytest.mark.parametrize("class_name,keyword", [
    *itertools.product(_OTHER_CLASSES, ("osd_method", "osd_order", "lsd_method", "lsd_order")),
    *itertools.product(("BpOsdDecoder",), ("lsd_method", "lsd_order")),
    *itertools.product(("BpLsdDecoder",), ("osd_method", "osd_order"))])
def test_every_other_class_refuses_the_keywords_by_name(class_name: str, keyword: str, backend: str) -> None:
    with pytest.raises(TypeError) as raised:
        getattr(ldpc, class_name)([[1, 1, 0], [0, 1, 1]], channel_probs=[0.1] * 3, backend=backend, **{keyword: 1})
    assert str(raised.value) == f"{class_name.lstrip('_')}: " + _REFUSAL.format(keyword=keyword)
    assert keyword not in ldpc.Vibe.__doc__


@pytest.mark.parametrize("repair", ("osd", "lsd"))
def test_every_lane_of_the_main_module_reads_order_zero_back(repair: str) -> None:
    lanes = [lane for cuda in (False, True)
             for lane in ldpc._decoders.construct._backend_lanes(_class(repair)._ldpc_spec, cuda).values()]
    assert len(set(lanes)) >= (6 if _CUDA else 3)
    for lane in lanes:
        assert (getattr(lane, f"{repair}_method").fget(None), getattr(lane, f"{repair}_order").fget(None)) == (
            f"{repair.upper()}_0", 0)


@pytest.mark.parametrize("method", ("0", "e", "CS"))
@pytest.mark.parametrize("class_name", ("OsdDecoder", "LsdDecoder", "BpOsdDecoder", "BpLsdDecoder",
                                        "_EnsembleBpOsdDecoder", "_EnsembleBpLsdDecoder"))
def test_order_zero_is_the_plain_class(class_name: str, method: str) -> None:
    pcm, probs, syndromes = _case()
    repair = "osd" if "Osd" in class_name else "lsd"
    build = dict(channel_probs=probs, **({} if class_name in ("OsdDecoder", "LsdDecoder") else {"max_iterations": 2}))
    plain = getattr(ldpc, class_name)(pcm, **build)
    ordered = getattr(ldpc, class_name)(pcm, **build, **{f"{repair}_order": 0,
                                                         f"{repair}_method": f"{repair.upper()}_{method}"})
    assert type(ordered) is type(plain)
    assert np.asarray(ordered.batch_decode(syndromes)).tobytes() == np.asarray(plain.batch_decode(syndromes)).tobytes()
