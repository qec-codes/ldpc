"""What the six public classes share: what a shot leaves to be read, per-call reliabilities, the
passes of the sector route and the names and records of the Sinter adapter."""

import json

import numpy as np
import pytest

import ldpc
from _circuits import both_sides_dem, surface_circuit
from _helpers import decoder_named

pytest.importorskip("stim")
SINGLES = [ldpc.BpDecoder, ldpc.BpLsdDecoder, ldpc.BpOsdDecoder, ldpc.LsdDecoder, ldpc.OsdDecoder]
H = np.array([[1, 1, 0], [0, 1, 1]], np.uint8)
pytestmark = pytest.mark.filterwarnings("ignore::ldpc.PathOversubscriptionWarning")


@pytest.fixture(scope="module")
def dem():
    return both_sides_dem(0.01)


@pytest.mark.parametrize("cls", SINGLES + [ldpc.Vibe])
def test_a_shot_leaves_its_proof_and_the_record_holds_the_call_and_not_the_plan(cls) -> None:
    decoder = cls(H, channel_llrs=[1., 2., 3.], backend="cpu")
    for name in ("decode", "decode_correction"):
        for row in (H[:, 0], H[:, 1], np.zeros(2, np.uint8)):
            expected, details = getattr(decoder, "batch_" + name)(row[None], details=True)
            np.testing.assert_array_equal(getattr(decoder, name)(row, num_threads=1), expected[0])
            assert decoder.converged is bool(details.converged[0]) and type(decoder.counters) is dict
        with pytest.raises(ValueError, match="num_threads must be non-negative"):
            getattr(decoder, name)(H[:, 0], num_threads=-1)
    record = json.loads(json.dumps(decoder.configuration()))
    assert record == cls(H, channel_llrs=[1., 2., 3.], backend="auto").configuration()  # 'cpu' names no cap
    assert record["backend"] == "auto" and "channel_llrs" not in record
    assert isinstance(decoder.explain(1, "single", 1), dict)


@pytest.mark.parametrize("cls", [ldpc.LsdDecoder, ldpc.OsdDecoder])
def test_a_repair_class_takes_the_reliabilities_of_each_shot(cls) -> None:
    """``[6, 1, 2]`` makes bit 1 the likely error of ``[1, 0]``'s first check, ``[1, 2, 3]`` bit 0."""
    decoder = cls(H, logical_observables=np.array([[1, 0, 0]], np.uint8))
    shots = np.tile(np.array([[1, 0]], np.uint8), (8, 1))
    llrs = np.tile([[1., 2., 3.], [6., 1., 2.]], (4, 1))
    for name, want in (("decode", [[1], [0]]), ("decode_correction", [[1, 0, 0], [0, 1, 1]])):
        single, batch = getattr(decoder, name), getattr(decoder, "batch_" + name)
        for form in (list, np.float32, np.float64):
            np.testing.assert_array_equal([single(shots[0], llrs=form(soft)) for soft in llrs[:2]], want)
        for threads in (1, 4):
            rows, details = batch(shots, llrs=llrs, num_threads=threads, details=True)
            np.testing.assert_array_equal(rows, np.tile(want, (4, 1)))
            assert details.converged.all()
        for bad in (llrs[:-1], llrs[0], llrs[:, :2]):
            with pytest.raises(ValueError, match="llrs"):
                batch(shots, llrs=bad)


@pytest.mark.parametrize("repair", ["lsd", "osd"])
def test_reliabilities_stand_for_their_probabilities_and_a_negative_one_is_refused(repair) -> None:
    llrs = np.array([1., 2., 3.])
    shots = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.uint8)
    soft = ldpc.Vibe(H, channel_llrs=llrs, repair=repair)
    hard = ldpc.Vibe(H, channel_probs=1 / (1 + np.exp(llrs)), repair=repair)
    np.testing.assert_array_equal(soft.batch_decode(shots), hard.batch_decode(shots))
    with pytest.raises(ValueError, match="at least 0"):
        ldpc.Vibe(H, channel_llrs=[-5., 1., 2.], repair=repair)


@pytest.mark.parametrize("precision", ["f32", "f64", "i16", "i8"])
def test_posteriors_and_priors_are_arrays_and_integer_codes_are_exact_in_them(precision) -> None:
    decoder = ldpc.BpDecoder(H, channel_probs=[0.1] * 3, max_iterations=3, precision=precision)
    decoder.decode(np.array([1, 0], np.uint8))
    assert decoder.converged is True and decoder.iter >= 1
    dtype = np.float64 if precision == "f64" else np.float32
    assert decoder.log_prob_ratios.dtype == dtype and decoder.log_prob_ratios.shape == (3,)
    if precision in ("f32", "f64"):
        assert decoder.channel_llrs.dtype == dtype
        np.testing.assert_allclose(decoder.channel_llrs, np.log(9), rtol=1e-6)
    else:
        codes = decoder.log_prob_ratios.astype(np.float64) * 2.0 ** decoder.fractional_bits
        np.testing.assert_array_equal(codes, np.round(codes))


@pytest.mark.parametrize("family", ["BpOsdDecoder", "BpLsdDecoder", "EnsembleBpOsdDecoder", "EnsembleBpLsdDecoder"])
def test_a_repair_class_reports_the_first_stage_and_the_final_check_apart(family) -> None:
    """One BP iteration leaves the weight-two syndrome [1, 1, 0] unanswered on this code; the repair answers it."""
    matrix = np.array([[1, 1, 0, 1, 0, 0], [0, 1, 1, 0, 1, 0], [1, 0, 1, 0, 0, 1]], np.uint8)
    decoder = decoder_named(family)(matrix, channel_probs=[0.1] * 6, max_iterations=1,
                                    **(dict(ensemble_size=2, seed=1) if family.startswith("Ensemble") else {}))
    np.testing.assert_array_equal(matrix @ decoder.decode(np.array([1, 1, 0], np.uint8)) % 2, [1, 1, 0])
    assert (decoder.converged, decoder.bp_converged, decoder.iter) == (True, False, 1)


@pytest.mark.parametrize("keywords, limits", [
    (dict(ensemble_size=8), [5] * 3), (dict(ensemble_size=4), [5] * 4), *((dict(passes=n), [5] * n) for n in (2, 3, 4))], ids=str)
def test_a_named_limit_holds_for_each_pass_of_the_plan(keywords, limits, dem) -> None:
    decoder = ldpc.Vibe(dem, max_iterations=5, **keywords)
    assert decoder.pass_plan(0)["iterations_per_pass"] == limits
    assert bool(decoder.explain().get("halves")) == (keywords == dict(ensemble_size=8))


@pytest.mark.parametrize("keywords", [{}, {"proof": "syndrome"}, {"window": 1}], ids=str)
def test_two_passes_are_refused_where_one_sector_holds_the_observables(keywords) -> None:
    with pytest.raises(ValueError, match="Vibe: passes must be at least 3 unless both sectors carry observables; got 2"):
        ldpc.Vibe(surface_circuit(3), passes=2, max_iterations=2, **keywords)


def test_a_partition_given_by_hand_is_named_as_such(dem) -> None:
    assert ldpc.Vibe(dem, partition=[0] * dem.num_detectors).explain()["partition"]["schema"] == "explicit"


@pytest.mark.parametrize("cls", SINGLES)
def test_the_adapter_of_a_class_loads_from_its_record(cls) -> None:
    from ldpc.sinter_decoder import SinterDecoder

    adapter = SinterDecoder(cls, num_threads=2)
    assert SinterDecoder.from_configuration(json.loads(json.dumps(adapter.configuration()))) == adapter


def test_the_adapter_of_the_sector_route_takes_a_window_and_one_limit_for_each_pass(dem) -> None:
    from ldpc.sinter_decoder import SinterDecoder, sinter_decoders

    adapter = SinterDecoder(ldpc.Vibe, method="sector_passing", window=2, max_iterations=5)
    assert adapter.compile_decoder_for_dem(dem=dem)._decoder.pass_plan(0, window=0)["iterations_per_pass"] == [5] * 4
    assert SinterDecoder(ldpc.Vibe, method="sector_passing").name == "ldpc_vibe_sector"
    single = SinterDecoder(ldpc.BpLsdDecoder)
    assert sinter_decoders(single) == {"ldpc_bp_lsd": single}
    with pytest.raises(TypeError, match="time_coordinate"):
        SinterDecoder(ldpc.Vibe, window=2, time_coordinate=2)
    with pytest.raises(ValueError, match="keywords mapping"):
        SinterDecoder.from_configuration({"decoder_class": "BpDecoder", "keywords": [5]})
