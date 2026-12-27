"""``configuration()`` and ``from_configuration``: the keywords of a decoder as a JSON record, and the decoder again.

``CASES`` holds one decoder of ``Vibe`` a route. Its record is the keywords as they were given, without the problem;
``Vibe`` and ``SinterDecoder(Vibe)`` write one record and load each other's. What no record can hold is refused, and so
is a record of another decoder. ``tests/sinter_adapter`` holds the records of ``SinterDecoder``'s every route.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import pickle

import numpy as np
import pytest

import ldpc
from ldpc.sector import SectorModel
from _circuits import circuit as packaged_circuit, circuit_syndromes, cycle_circuit, unclassified_circuit
from _helpers import (
    int16_store_available, patch_sector_decoder, SectorDecoder)

pytest.importorskip("stim")
sinter_decoder = pytest.importorskip("ldpc.sinter_decoder", reason="sinter is not installed", exc_type=ImportError)
SinterDecoder = sinter_decoder.SinterDecoder

SUPERDENSE = packaged_circuit("superdense_uniform_d3_p3e-3")
#: ``Vibe`` finds no sectors in ``unclassified`` and decodes its matrix; ``cycle`` has three rounds.
PROBLEMS = {"superdense": SUPERDENSE, "unclassified": unclassified_circuit("greedy"), "cycle": cycle_circuit(3)}
FULL, SECTOR = dict(method="full"), dict(method="sector_passing")
ROUNDS = {name: ldpc.window.detector_rounds_from_coordinates(circuit, time_coordinate=2).tolist()
          for name, circuit in PROBLEMS.items()}
CASES = {
    "matrix": ("unclassified", {}),
    "matrix settings": ("unclassified", dict(max_iterations=7, refinement=8, seed=3)),
    "matrix osd": ("unclassified", dict(**FULL, repair="osd", ensemble_size=3, seed=5, max_iterations=5)),
    "matrix without repair": ("unclassified", dict(**FULL, repair=None)),
    "matrix layered": ("unclassified", dict(**FULL, layered=True, ensemble_size=3)),
    "one member": ("unclassified", dict(**FULL, ensemble_size=1, max_iterations=5)),
    "f32": ("unclassified", dict(**FULL, precision="f32", ensemble_size=2)),
    "f64": ("unclassified", dict(**FULL, precision="f64", min_sum_normalization=0.75)),
    "i16": ("unclassified", dict(**FULL, precision="i16", fractional_bits=6, _simd_mode="Force")),
    "i8": ("unclassified", dict(**FULL, precision="i8", ensemble_size=2)),
    "words": ("unclassified", dict(
        **FULL, ensemble_size=2, _convergence_check="EveryLayer", _layered_colouring="Dsatur", _simd_mode="Off",
        _execution_policy="ShotParallel", llr_history="final", _node_lane_mode="Off", _vertical_wave_mode="Off",
        _score_arithmetic="Double", _tail_solver="Serial")),
    "sector": ("superdense", {}),
    "sector osd": ("superdense", dict(repair="osd")),
    "sector without repair": ("superdense", dict(repair=None)),
    "sector limits": ("superdense", dict(**SECTOR, iterations_per_pass=[2, 3, 1], ensemble_size=4)),
    "window": ("superdense", dict(detector_rounds=ROUNDS["superdense"], window=2, commit=1)),
    "matrix window": ("cycle", dict(**FULL, detector_rounds=ROUNDS["cycle"], window=2, commit=1)),
}


def _decoder(case: str):
    name, keywords = CASES[case]
    if keywords.get("precision") == "i16" and not int16_store_available():
        pytest.skip("the matrix ensemble's int16 store is not in this build or CPU")
    return PROBLEMS[name], keywords, ldpc.Vibe(PROBLEMS[name], **keywords)


@pytest.mark.parametrize("case", CASES)
def test_a_record_is_the_keywords_and_builds_the_decoder_again(case, tmp_path) -> None:
    problem, keywords, decoder = _decoder(case)
    record = decoder.configuration()
    assert record == keywords
    assert "fractional_bits" not in record or record["precision"] in ("i16", "i8")  # a floating format takes no count
    for key in record.keys() & {"ensemble_size", "max_iterations", "seed", "precision", "repair", "fractional_bits"}:
        assert getattr(decoder, key, record[key]) == record[key]  # and what the decoder reads back
    (tmp_path / "decoder.json").write_text(json.dumps(record, allow_nan=False))
    shots = circuit_syndromes(problem, 60, seed=7)
    for given in (json.loads(json.dumps(record)), tmp_path / "decoder.json", str(tmp_path / "decoder.json")):
        again = ldpc.Vibe.from_configuration(problem, given)
        assert again.configuration() == record
        np.testing.assert_array_equal(again.batch_decode(shots), decoder.batch_decode(shots))


@pytest.mark.parametrize("case", CASES)
def test_vibe_and_its_sinter_adapter_load_each_others_record(case) -> None:
    """Sinter's names the decoder beside the keywords, and a registry adds an alias."""
    problem, keywords, decoder = _decoder(case)
    adapter, record = SinterDecoder(ldpc.Vibe, **keywords), decoder.configuration()
    own = adapter.configuration()
    assert own == {**({} if adapter.name is None else {"decoder": adapter.name}), **record}
    filed = dict(own, decoder="mine", decoder_family=adapter.name or "Vibe", profile="mine")
    for given in (record, own, filed):
        assert SinterDecoder.from_configuration(given) == adapter
        assert ldpc.Vibe.from_configuration(problem, given).configuration() == record


def test_values_are_recorded_as_plain_data() -> None:
    decoder = ldpc.Vibe(PROBLEMS["cycle"], **FULL, max_iterations=np.int64(5), axes=("horizontal", "vertical"), window=2,
                        detector_rounds=np.array(ROUNDS["cycle"]), min_sum_normalization=np.float64(0.75))
    record = decoder.configuration()
    assert record == dict(**FULL, max_iterations=5, axes=["horizontal", "vertical"], window=2,
                          detector_rounds=ROUNDS["cycle"], min_sum_normalization=0.75)
    assert json.loads(json.dumps(record)) == record
    record["axes"].append("horizontal")  # a copy, not what the decoder keeps
    assert decoder.configuration()["axes"] == ["horizontal", "vertical"]


NONE = dict.fromkeys(("seed", "precision", "layered", "member_cutoff", "window", "commit", "rounds", "detector_rounds",
                      "_window_chunk_shots", "ensemble_size"))


@pytest.mark.parametrize("problem,keywords", [("superdense", {}), ("unclassified", {}), ("unclassified", FULL),
                                              ("unclassified", dict(**FULL, repair=None))], ids=str)
def test_a_keyword_named_as_its_default_none_is_left_out(problem, keywords) -> None:
    """``repair=None`` is a decoder without one, and stays."""
    decoder = ldpc.Vibe(PROBLEMS[problem], **keywords, **NONE)
    assert decoder.configuration() == keywords
    assert SinterDecoder(ldpc.Vibe, **keywords, **NONE, partition=None, circuit=None) == SinterDecoder(ldpc.Vibe, **keywords)


@pytest.mark.parametrize("cls,keywords", [
    (ldpc.BpDecoder, dict(max_iterations=5)), (ldpc.OsdDecoder, {}), (ldpc.LsdDecoder, dict(precision="f64")),
    (ldpc.BpLsdDecoder, dict(max_iterations=5, window=2, detector_rounds=ROUNDS["superdense"])), (ldpc.BpOsdDecoder, {})])
def test_the_record_of_a_single_class_names_it_and_loads_in_sinter_alone(cls, keywords) -> None:
    record = json.loads(json.dumps(cls(SUPERDENSE, **keywords).configuration()))
    assert record == {"decoder_class": cls.__name__, **keywords}
    adapter = SinterDecoder(cls, **keywords)
    assert SinterDecoder.from_configuration(record) == SinterDecoder.from_configuration(adapter.configuration()) == adapter
    with pytest.raises(ValueError, match=f"^the record is for the decoder '{cls.__name__}', not for Vibe"):
        ldpc.Vibe.from_configuration(SUPERDENSE, record)


def test_the_priors_of_a_matrix_are_given_again_beside_the_record(tmp_path) -> None:
    matrices = ldpc.dem.compile_dem(PROBLEMS["unclassified"].detector_error_model())
    priors = dict(channel_probs=matrices.channel_probs, logical_observables=matrices.logical_observables)
    decoder = ldpc.Vibe(matrices.check_matrix, **priors, max_iterations=5)
    assert decoder.configuration() == {"max_iterations": 5}
    (tmp_path / "matrix.json").write_text('{"max_iterations": 5}')
    shots = circuit_syndromes(PROBLEMS["unclassified"], 40, seed=2)
    for given in ({"max_iterations": 5}, tmp_path / "matrix.json"):
        again = ldpc.Vibe.from_configuration(matrices.check_matrix, given, **priors)
        np.testing.assert_array_equal(again.batch_decode(shots), decoder.batch_decode(shots))
    with pytest.raises(TypeError, match=r"^Vibe\.from_configuration: max_iterations= is not a problem keyword"):
        ldpc.Vibe.from_configuration(matrices.check_matrix, {"max_iterations": 5}, max_iterations=7, **priors)


def _parity(detector, coordinates):
    return int(coordinates[0]) // 2 % 2


class _Parity:
    """A rule that is an object, which pickles by its class."""

    def __call__(self, detector, coordinates):
        return _parity(detector, coordinates)


LABELS = [detector % 2 for detector in range(SUPERDENSE.num_detectors)]


@pytest.mark.parametrize("key,split,named", [
    ("partition", LABELS, "sha256:" + hashlib.sha256(bytes(LABELS)).hexdigest()),
    ("partition", _parity, f"rule:{__name__}._parity"),
    ("partition", functools.partial(_parity), f"rule:{__name__}._parity"),
    ("partition", _Parity(), f"rule:{__name__}._Parity"),
    ("circuit", SUPERDENSE, "sha256:" + hashlib.sha256(str(SUPERDENSE).encode()).hexdigest()),
], ids=["labels", "function", "partial", "object", "circuit"])
def test_a_split_is_recorded_by_a_digest_or_a_name_which_does_not_load(key, split, named) -> None:
    crossed = dict(**SECTOR, proof="syndrome", prior_policy="feedback")
    adapters = [SinterDecoder(ldpc.Vibe, **crossed, **{key: split}), SinterDecoder(ldpc.BpLsdDecoder, **SECTOR, **{key: split})]
    assert [adapter.configuration()[key] for adapter in adapters] == [named, named]
    refused = rf"the record names its {key}= by a (digest|function name) \('.*'\), which does not hold the split"
    for record in (adapters[0].configuration(), adapters[1].configuration()):
        with pytest.raises(ValueError, match=refused):
            SinterDecoder.from_configuration(record)
    if key == "partition":
        decoder = ldpc.Vibe(SUPERDENSE, **crossed, partition=split)
        assert decoder.configuration()["partition"] == named
        if callable(split):
            assert "rule:" + decoder.explain()["partition"]["evidence"]["rule"] == named
        with pytest.raises(ValueError, match=refused):
            ldpc.Vibe.from_configuration(SUPERDENSE, decoder.configuration())


def _load(record):
    return ldpc.Vibe.from_configuration(SUPERDENSE, record)


@pytest.mark.parametrize("load,record,error,sentence", [
    *((load, given, TypeError, "a configuration is a dict of keyword names, or the path of a JSON file")
      for load in (_load, SinterDecoder.from_configuration) for given in (3, ["max_iterations", 5], {1: 2})),
    *((load, dict(max_iteratons=5), TypeError, r"^Vibe\(\) got an unexpected keyword 'max_iteratons'$")
      for load in (_load, SinterDecoder.from_configuration)),
    *((_load, SinterDecoder(ldpc.Vibe, **keywords, **{key: 2}).configuration(), TypeError,
       rf"^Vibe\.from_configuration: {key}=") for keywords, key in (
        ({}, "num_threads"), (SECTOR, "_max_batch_shots"), (FULL, "_process_count"), (FULL, "_total_budget_bytes"))),
    (SinterDecoder.from_configuration, dict(**FULL, decoder="ldpc_vibe_osd"), ValueError,
     "names the decoder 'ldpc_vibe_osd', but its keywords build 'ldpc_vibe_full'"),
    (SinterDecoder.from_configuration, dict(decoder_class="Other"), ValueError, "unknown decoder_class 'Other'"),
    (SinterDecoder.from_configuration, dict(decoder_class="BpDecoder", keywords=[5]), ValueError, "needs a keywords mapping"),
    (SinterDecoder.from_configuration, dict(decoder_class="BpDecoder", keywords=dict(window=2), window=2), ValueError,
     "duplicate configuration keyword 'window'"),
], ids=lambda value: getattr(value, "__name__", str(value)))
def test_a_record_that_builds_no_decoder_is_refused(load, record, error, sentence) -> None:
    with pytest.raises(error, match=sentence):
        load(record)


def test_a_file_that_holds_no_record_is_refused(tmp_path) -> None:
    (tmp_path / "list.json").write_text("[1, 2]")
    with pytest.raises(TypeError, match="a configuration is a dict of keyword names"):
        _load(tmp_path / "list.json")
    with pytest.raises(FileNotFoundError):
        _load(tmp_path / "missing.json")


def test_a_decoder_that_cannot_be_recorded_says_why() -> None:
    decoder = ldpc.Vibe(np.eye(3, dtype=np.uint8), channel_probs=0.1, _members=[ldpc.Vibe._Member("horizontal", [2, 0, 1])])
    with pytest.raises(ValueError, match=r"^Vibe: _members= holds a list, which is not plain data"):
        decoder.configuration()
    with pytest.raises(ValueError, match="was not built by Vibe, so it records no Vibe keywords"):
        SectorDecoder(SectorModel.from_circuit(SUPERDENSE)).configuration()


# The object that carries the record ------------------------------------------------------------------------------------


def test_a_decoder_reads_as_the_class_it_stands_for() -> None:
    decoder = _decoder("matrix osd")[2]
    native = ldpc._core._EnsembleBpOsdDecoderF32
    assert isinstance(decoder, ldpc.Vibe) and isinstance(decoder, native)
    assert (type(decoder).__module__, type(decoder).__name__) == (native.__module__, native.__name__)
    assert repr(decoder).startswith("<ldpc._core._EnsembleBpOsdDecoderF32 object at ")
    assert type(decoder).__doc__ == native.__doc__ and type(decoder).__init__.__doc__ == native.__init__.__doc__
    noted = ldpc.Vibe(PROBLEMS["unclassified"].detector_error_model())
    assert noted.explain()["note"].startswith("whole matrix: ")
    for held in (decoder, noted):
        assert all("oted" not in repr(method) for method in (held.configuration, held.explain, held.update_channel_probs))


def test_a_copy_keeps_the_record_and_a_native_decoder_has_no_copy() -> None:
    for case in ("sector", "window"):
        decoder = _decoder(case)[2]
        clone = copy.copy(decoder)
        assert type(clone) is type(decoder) and clone.configuration() == decoder.configuration()
    for operation in (copy.copy, copy.deepcopy, pickle.dumps):
        with pytest.raises(TypeError, match="cannot pickle"):
            operation(_decoder("matrix osd")[2])


# What a CUDA record adds; a stand-in takes the owner's keywords, so no device is touched ------------------------------


def test_sinters_record_names_the_cutoff_that_it_fixes_on_cuda() -> None:
    """There ``'arrival'`` is the class's default; on the CPU both have one, and the record is Vibe's."""
    for given, recorded in ((dict(backend="cuda"), "complete_round"), (dict(backend="cuda", member_cutoff=None),
                            "complete_round"), (dict(backend="cuda", member_cutoff="arrival"), "arrival"),
                            (dict(backend="auto"), None)):
        assert SinterDecoder(ldpc.Vibe, **SECTOR, **given).configuration().get("member_cutoff") == recorded


def test_a_cuda_record_names_the_refinement_that_ran(monkeypatch) -> None:
    """The recipe's 32 where the call names none, or 0 where the owner refuses it, so that the record builds that
    decoder. The CPU's names what the call named."""
    refusal = ("CUDA LSD: refinement runs on the ordinary, wide and wider kernels only: bits_per_step=1, no "
               "lsd_local_columns, no more checks than bits and at most 22,528 checks (8,192 above 512 "
               "cooperative_threads, 2,048 at 32)")

    class Owner:
        refuses = False

        def __init__(self, model, **keywords) -> None:
            if self.refuses and keywords.get("refinement"):
                raise ValueError(refusal)
            self.keywords = keywords

        def explain(self, shots=0, entry_point="batch", num_threads=0) -> dict:
            return {}

        def configuration(self) -> dict:
            return ldpc._decoders.records._configuration(self)

    def built(**keywords):
        """The decoder, once its record has built the same one."""
        decoder = ldpc.Vibe(model, **keywords)
        again = ldpc.Vibe.from_configuration(model, json.loads(json.dumps(decoder.configuration())))
        assert again.keywords == decoder.keywords and again.configuration() == decoder.configuration()
        return decoder

    model = SectorModel.from_circuit(SUPERDENSE)
    patch_sector_decoder(monkeypatch, Owner)
    for keywords, ran in (({}, {"refinement": 32}), (dict(refinement=16), {"refinement": 16}), (dict(repair="osd"), {})):
        decoder = built(backend="cuda", **keywords)
        assert decoder.keywords.get("refinement") == ran.get("refinement")
        assert decoder.configuration() == {**keywords, "backend": "cuda", **ran}
    assert built(backend="cuda", refinement=None).configuration()["refinement"] == 32
    assert built().configuration() == {}
    monkeypatch.setattr(Owner, "refuses", True)
    decoder = built(backend="cuda")
    assert "refinement" not in decoder.keywords
    assert decoder.explain()["note"] == f"refinement resolved to 0: {refusal}"
    assert decoder.configuration() == {"backend": "cuda", "refinement": 0}


@pytest.mark.skipif("cuda" not in ldpc._decoder_support_matrix()["BpDecoder"], reason="optional CUDA build is disabled")
def test_a_cuda_matrix_ensemble_records_its_keywords_and_explains_its_resolved_values() -> None:
    matrix = np.array([[1, 1, 0, 0, 1], [0, 1, 1, 1, 0], [1, 0, 1, 1, 1]], dtype=np.uint8)
    priors, keywords = [0.1, 0.05, 0.08, 0.2, 0.12], dict(max_iterations=3, ensemble_size=2, backend="cuda")
    decoder = ldpc.Vibe(matrix, channel_probs=priors, **keywords)
    assert decoder.configuration() == keywords
    np.testing.assert_allclose(decoder.explain()["channel_probs"], priors, rtol=1e-6)
    assert ldpc.Vibe.from_configuration(matrix, keywords, channel_probs=priors).configuration() == keywords
