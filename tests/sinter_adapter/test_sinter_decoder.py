"""``SinterDecoder(Cls, **keywords)`` before any task: what is one decoder, the registry of names, what the parent of
Sinter's workers refuses, and the call a worker makes. ``test_sinter_class_adapter.py`` holds the decoders on a task."""
from __future__ import annotations

import numpy as np
import pytest

sinter = pytest.importorskip("sinter")
stim = pytest.importorskip("stim")

import ldpc  # noqa: E402
from ldpc._sinter.compiled import _CompiledEnsembleDecoder  # noqa: E402
from ldpc.dem import compile_dem  # noqa: E402
from ldpc.sinter_decoder import SinterDecoder, sinter_decoders  # noqa: E402
from ldpc.window import detector_rounds_from_coordinates  # noqa: E402
from _circuits import circuit as packaged_circuit  # noqa: E402
from _helpers import ensemble_native, raised  # noqa: E402

FULL, SECTOR = dict(method="full"), dict(method="sector_passing")


def _decoder(cls: str, keywords: dict) -> SinterDecoder:
    return SinterDecoder(getattr(ldpc, cls), **keywords)


@pytest.mark.parametrize("cls,one,other", [
    ("Vibe", dict(partition=None, window=None, seed=None), {}),
    ("Vibe", dict(backend="cpu"), dict(backend="auto")),
    ("Vibe", dict(**SECTOR, passes=np.int64(3), axes=("vertical",)), dict(**SECTOR, passes=3, axes=["vertical"])),
    ("Vibe", dict(**FULL, _node_lane_mode=ensemble_native.SerialEnsembleNodeLaneMode.Off),
     dict(**FULL, _node_lane_mode="Off")),
    ("BpLsdDecoder", dict(layered=None, schedule=None, precision=None, lsd_order=0), {}),
    ("BpLsdDecoder", dict(schedule=ldpc.BpSchedule.Flooding, check_update=ldpc.BpCheckUpdate.ProductSum),
     dict(schedule="Flooding", check_update="ProductSum")),
], ids=str)
def test_two_spellings_are_one_decoder(cls, one, other) -> None:
    one, other = _decoder(cls, one), _decoder(cls, other)
    assert one == other and hash(one) == hash(other) and one.name == other.name
    assert one.configuration() == other.configuration()


@pytest.mark.parametrize("cls,one,other", [
    ("Vibe", {}, dict(member_cutoff="complete_round")), ("Vibe", FULL, SECTOR), ("Vibe", {}, dict(num_threads=2)),
    ("Vibe", FULL, dict(**FULL, layered=True)), ("Vibe", dict(repair=None), {}),
    ("Vibe", dict(circuit=packaged_circuit("superdense_uniform_d3_p3e-3")), dict(circuit=stim.Circuit())),
    ("BpLsdDecoder", dict(max_iterations=12), dict(max_iterations=13)),
    ("BpLsdDecoder", {}, dict(_merge_duplicate_mechanisms=False)),
], ids=lambda value: ",".join(value) if isinstance(value, dict) else value)
def test_another_keyword_is_another_decoder(cls, one, other) -> None:
    """Also where it names the value that Sinter's workers use without it."""
    one, other = _decoder(cls, one), _decoder(cls, other)
    assert one != other and one.configuration() != other.configuration()


def test_the_registry_holds_one_decoder_a_name() -> None:
    vibe, full, osd = SinterDecoder(ldpc.Vibe), SinterDecoder(ldpc.Vibe, **FULL), SinterDecoder(ldpc.BpOsdDecoder)
    registry = sinter_decoders(vibe, full, aliases={"mine": osd, "ldpc_bp_osd": osd})
    assert registry == {"ldpc_vibe": vibe, "ldpc_vibe_full": full, "mine": osd, "ldpc_bp_osd": osd}


@pytest.mark.parametrize("error,sentence,decoders,aliases", [
    (ValueError, "two decoders were given", [{}, dict(seed=5)], {}),
    (ValueError, "two decoders were given", [{}], {"ldpc_vibe": {}}),
    (ValueError, r"registered name 'ldpc_vibe' cannot alias SinterDecoder\(Vibe, \.\.\.\), registered as "
                 "'ldpc_vibe_full'", [], {"ldpc_vibe": FULL}),
    (ValueError, r"registered name 'ldpc_bp_osd' cannot alias SinterDecoder\(Vibe, \.\.\.\)", [],
     {"ldpc_bp_osd": dict(window=2)}),
    (ValueError, "must be a non-empty trimmed string", [], {" mine ": {}}),
], ids=str)
def test_the_registry_refuses_names_that_mislead(error, sentence, decoders, aliases) -> None:
    with pytest.raises(error, match=sentence):
        sinter_decoders(*(SinterDecoder(ldpc.Vibe, **keywords) for keywords in decoders),
                        aliases={name: SinterDecoder(ldpc.Vibe, **keywords) for name, keywords in aliases.items()})


def test_the_registry_takes_decoders_alone() -> None:
    for call in (lambda: sinter_decoders("ldpc_vibe"), lambda: sinter_decoders(aliases={"mine": object()})):
        with pytest.raises(TypeError, match="expected an ldpc sinter decoder"):
            call()
    with pytest.raises(TypeError, match="aliases must be a mapping"):
        sinter_decoders(aliases=[("mine", SinterDecoder(ldpc.Vibe))])


#: The class's own refusals of what no problem can change, which the parent raises before any worker starts.
AS_THE_CLASS = [
    ("BpDecoder", dict(max_iteration=4)), ("BpLsdDecoder", dict(max_iteration=None)),
    ("BpDecoder", dict(iterations_per_pass=[1, 2, 4])), ("BpLsdDecoder", dict(iterations_per_pass=[3, 6, 3])),
    ("BpLsdDecoder", dict(method="nonsense")), ("BpLsdDecoder", dict(**SECTOR, osd_order=0)),
    ("BpLsdDecoder", dict(**SECTOR, max_iterations=4, iterations_per_pass=[3, 6, 3])),
    ("BpLsdDecoder", dict(**SECTOR, ensemble_size=2)), ("BpLsdDecoder", dict(window=2, osd_order=0)),
    ("BpLsdDecoder", dict(window=2, commit=1, refinement=True)),
    ("BpOsdDecoder", dict(**SECTOR, nonsense=1)), ("BpOsdDecoder", dict(**SECTOR, osd_order=1)),
    ("BpOsdDecoder", dict(**SECTOR, schedule="Flooding")), ("BpOsdDecoder", dict(window=2, lsd_order=1)),
    ("LsdDecoder", dict(layered=True)), ("OsdDecoder", dict(window=2, lsd_order=0)),
    ("Vibe", dict(nonsense=1)), ("Vibe", dict(pipeline="bp_lsd")), ("Vibe", dict(lsd_refine=4)),
    ("Vibe", dict(message_precision="i16")), ("Vibe", dict(explicit_orders=[[0]])), ("Vibe", dict(members=[])),
    ("Vibe", dict(max_iter=5, iterations_per_pass=[1, 2, 4])), ("Vibe", dict(axes="flooding")),
    ("Vibe", dict(passes=2)), ("Vibe", dict(channel_probs=0.001)), ("Vibe", dict(channel_llrs=[1.0])),
    ("Vibe", dict(logical_observables=[[1]])), ("Vibe", dict(error_rate=0.001)),
    ("Vibe", dict(**SECTOR, nonsense=1)), ("Vibe", dict(**SECTOR, path_visit_options=3)),
    ("Vibe", dict(**SECTOR, passes=2)), ("Vibe", dict(**SECTOR, axes="flooding")),
    ("Vibe", dict(**SECTOR, max_iterations=5, iterations_per_pass=[2, 4, 2])), ("Vibe", dict(**SECTOR, _simd_mode="Off")),
    ("Vibe", dict(**FULL, passes=3)), ("Vibe", dict(**FULL, prior_policy="feedback")),
    ("Vibe", dict(**FULL, _simd_mode=ensemble_native.SerialEnsembleSimdMode.Force)),
]


@pytest.mark.parametrize("cls,keywords", AS_THE_CLASS, ids=str)
def test_the_parent_refuses_in_the_words_of_the_class(cls, keywords) -> None:
    """A window's rounds count as given, since a worker reads them from its task."""
    dem = packaged_circuit("superdense_uniform_d3_p3e-3").detector_error_model()
    problem = compile_dem(dem).check_matrix if keywords.get("method") == "full" else dem
    rounds = {"detector_rounds": detector_rounds_from_coordinates(dem, time_coordinate=2)} if "window" in keywords else {}
    refused = raised(lambda: getattr(ldpc, cls)(problem, **keywords, **rounds))
    assert refused is not None and raised(lambda: _decoder(cls, keywords)) == refused


@pytest.mark.parametrize("error,sentence,cls,keywords", [
    (TypeError, "error_rate", "BpLsdDecoder", dict(error_rate=0.01)),
    (TypeError, "error_channel", "Vibe", dict(**FULL, error_channel=[0.01] * 3)),
    (ValueError, "each task's detector error model supplies its matrix's priors", "Vibe", dict(**FULL, channel_probs=0.1)),
    (TypeError, "takes detector_rounds= for window labels, got time_coordinate=", "BpLsdDecoder",
     dict(window=2, time_coordinate=2)),
    (ValueError, "detector_rounds= labels a window's rounds, so name window=", "OsdDecoder", dict(detector_rounds=[0])),
    (TypeError, "detector_rounds takes a list with one round per detector, in detector order; got a dict", "Vibe",
     dict(window=2, detector_rounds={0: 0})),
    (ValueError, "partition= and circuit= split a sector model, and this route takes the task's matrix", "Vibe",
     dict(**FULL, partition=[0, 1])),
    (ValueError, "a partition rule must pickle for the sinter workers: pass a module-level function", "Vibe",
     dict(**SECTOR, partition=lambda detector, coordinates: 0)),
    (ValueError, "a partition mapping must cover exactly the detector ids", "Vibe", dict(partition={0: 0, 2: 1})),
    (ValueError, "travels to the sinter workers as plain data", "BpLsdDecoder", dict(window=2, layers=object())),
    *((ValueError, "num_threads must be a positive integer", "BpLsdDecoder", dict(num_threads=count))
      for count in (0, 1.5, "member_team")),
    (ValueError, "_max_batch_shots must be at least 1", "Vibe", dict(_max_batch_shots=0)),
    (ValueError, "_max_batch_shots must be an integer", "Vibe", dict(_max_batch_shots=1.5)),
    (TypeError, "unexpected keyword 'max_batch_shots'", "Vibe", dict(**FULL, max_batch_shots=8)),
    (ValueError, "_merge_duplicate_mechanisms must be a boolean", "BpLsdDecoder", dict(_merge_duplicate_mechanisms=1)),
    (ValueError, "_process_count must be a positive integer", "Vibe", dict(**FULL, _process_count=0)),
    (ValueError, "this decoder has no repair", "BpDecoder", dict(_process_count=2)),
    (ValueError, "this decoder has no repair", "Vibe", dict(**FULL, repair=None, _total_budget_bytes=1 << 30)),
    *((ValueError, r"^SinterDecoder\(\w+\): _merge_duplicate_mechanisms= configure a matrix route's transport", cls,
       dict(keywords, _merge_duplicate_mechanisms=True)) for cls, keywords in (
        ("Vibe", {}), ("Vibe", SECTOR), ("Vibe", dict(**FULL, backend="auto")), ("OsdDecoder", {}),
        ("BpLsdDecoder", dict(window=2)))),
], ids=lambda value: "" if isinstance(value, type) else str(value)[:40])
def test_the_parent_refuses_what_the_workers_cannot_use(error, sentence, cls, keywords) -> None:
    with pytest.raises(error, match=sentence):
        _decoder(cls, keywords)


def test_only_the_classes_of_the_package_are_taken() -> None:
    with pytest.raises(TypeError, match=r"one of the package's decoder classes \(BpDecoder, .*Vibe\)"):
        SinterDecoder(lambda pcm: None)


def test_a_worker_hands_the_rows_of_sinter_to_the_decoder_as_they_are() -> None:
    """The bytes are neither copied nor unpacked, in as many calls as ``_max_batch_shots`` asks for."""
    calls = []

    class Recorder:
        def batch_decode(self, rows, **keywords):
            assert keywords == {"num_threads": 3, "bit_packed": True}
            calls.append(rows)
            return np.full((len(rows), 1), len(calls), dtype=np.uint8)

    rows = np.zeros((5, 6), dtype=np.uint8)[:, :3]
    for limit, given in ((None, [1] * 5), (2, [1, 1, 2, 2, 3])):
        calls.clear()
        compiled = _CompiledEnsembleDecoder(decoder=Recorder(), num_threads=3, max_batch_shots=limit)
        assert compiled.decode_shots_bit_packed(bit_packed_detection_event_data=rows).ravel().tolist() == given
        assert all(np.shares_memory(seen, rows) and seen.strides == (6, 1) for seen in calls)


@pytest.mark.parametrize("rows,sentence", [
    (np.zeros((4, 3), dtype=np.int8), "two-dimensional uint8 array"), (np.zeros(4, dtype=np.uint8), "two-dimensional"),
    ([[0, 0, 0]], "two-dimensional uint8 array"), (np.zeros((4, 9), dtype=np.uint8), "3 bytes a shot, not 9")],
    ids=["bytes with a sign", "one row", "a list", "too wide"])
def test_rows_of_another_form_are_refused(rows, sentence) -> None:
    dem = packaged_circuit("superdense_uniform_d3_p3e-3").detector_error_model()
    with pytest.raises((TypeError, ValueError), match=sentence):
        SinterDecoder(ldpc.Vibe, **FULL).compile_decoder_for_dem(dem=dem).decode_shots_bit_packed(
            bit_packed_detection_event_data=rows)


@pytest.mark.parametrize("rows,sentence", [
    (np.ones((4, 1), dtype=np.uint8), "2 bytes a shot, not 1"), (np.ones((4, 3), dtype=np.uint8), "2 bytes a shot, not 3"),
    (np.ones((4, 2), dtype=bool), "two-dimensional uint8 array"), ([[1, 1]], "two-dimensional uint8 array"),
    ([[np.uint8(1)] * 2], "two-dimensional uint8 array"), (b"\1\1", "two-dimensional uint8 array")],
    ids=["too narrow", "too wide", "Booleans", "a list", "a list of bytes", "bytes"])
def test_rows_of_another_form_are_refused_beside_an_error_above_one_half(rows, sentence) -> None:
    """The flips of such an error neither spread a row to the right width nor convert its type."""
    dem = stim.DetectorErrorModel("error(0.9) D0 L0\n" + "\n".join(f"error(0.1) D{k} L{k}" for k in range(1, 9)))
    compiled = SinterDecoder(ldpc.BpOsdDecoder).compile_decoder_for_dem(dem=dem)
    shot = np.array([[1, 0]], dtype=np.uint8)
    for data in (shot, memoryview(shot)):
        assert compiled.decode_shots_bit_packed(bit_packed_detection_event_data=data).tolist() == [[1, 0]]
    with pytest.raises(ValueError, match=sentence):
        compiled.decode_shots_bit_packed(bit_packed_detection_event_data=rows)
