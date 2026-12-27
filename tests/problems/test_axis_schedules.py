"""``AxisScheduleSpec``: the order of one matrix's checks or bits, its layers and waves, its JSON record, and the orders that
a decoder runs."""
from dataclasses import FrozenInstanceError
import json
import math

import numpy as np
import pytest

import ldpc
from _circuits import circuit as packaged_circuit, four_detector_model
from _helpers import dsatur_layers
from ldpc.schedules import AxisScheduleSpec
from ldpc.sector import SectorModel
from ldpc.utils import colouring


def graph():
    # Non-natural incidence order, conflict 0--2, isolated row and column.
    return ldpc.PCM(4, 5, [0, 2, 3, 5, 5], [3, 1, 0, 1, 2])


@pytest.mark.parametrize("kwargs", [
    {}, {"order": [], "layers": []}, {"order": [0, 0, 2, 3]},
    {"order": [0, 1, 2]}, {"order": [0, 1, 2, 4]}, {"order": [0, 1, 2, -1]},
    {"order": [0., 1., 2., 3.]}, {"order": [False, 1, 2, 3]},
    {"layers": [[0, 1], [], [2, 3]], "layer_order": [0, 1, 2]},
    {"layers": [[0, 1], [1, 2, 3]], "layer_order": [0, 1]},
    {"layers": [[0, 1], [2, 3]]},
    {"layers": [[0, 1], [2, 3]], "layer_order": [1, 1]},
    {"layers": [[0, 1], [2, 3]], "layer_order": [0, 2]},
    {"order": [0, 1, 2, 3], "layer_order": [0]},
])
def test_invalid_sources_reject(kwargs):
    with pytest.raises((ValueError, TypeError)):
        AxisScheduleSpec(graph(), **kwargs)


def test_ordered_conflicting_blocks_and_detached_inspection():
    blocks = [[2, 0], [3, 1]]
    schedule = AxisScheduleSpec(graph(), layers=blocks, layer_order=[0, 1])
    blocks[0][0] = 99
    assert schedule.order == (2, 0, 3, 1)
    assert schedule.waves == ((2, 3, 1), (0,))
    inspection = schedule.inspect()
    inspection["order"][:] = 9
    inspection["layers"][0][:] = 9
    assert schedule.order == (2, 0, 3, 1)
    with pytest.raises(FrozenInstanceError):
        schedule.order = (0,)
    with pytest.raises(ValueError, match="independence"):
        AxisScheduleSpec(graph(), layers=[[2, 0], [3, 1]], layer_order=[0, 1],
                         strict_independence=True)


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
def test_empty_isolated_axes_and_generation_prefix(axis):
    empty = ldpc.PCM(0, 0, [0], [])
    assert AxisScheduleSpec(empty, axis=axis, order=[]).waves == ()
    assert AxisScheduleSpec(empty, axis=axis, layers=[], layer_order=[]).order == ()
    for layered in (False, True):
        a = AxisScheduleSpec.generated(graph(), count=3, seed=19, axis=axis, layered=layered)
        b = AxisScheduleSpec.generated(graph(), count=7, seed=19, axis=axis, layered=layered)
        assert a == b[:3]
        for item in a:
            assert sorted(item.order) == list(range(4 if axis == "horizontal" else 5))


def test_generation_refusals_name_the_keyword_and_the_value():
    h = graph()
    with pytest.raises(ValueError, match=r"^count must be positive; got 0$"):
        AxisScheduleSpec.generated(h, count=0, seed=1)
    with pytest.raises(ValueError, match=r"^colouring strategy must name .*got 'Nope'$"):
        AxisScheduleSpec.generated(h, count=1, seed=1, colouring="Nope")
    record = json.loads(AxisScheduleSpec.coloured(h).to_json())
    for generation, message in ((7, r"^generation must be an object or null; got 7$"),
                                (dict(record["generation"], kind="other"),
                                 r"^generation kind must be 'colouring' or 'axis_orders'; got 'other'$")):
        with pytest.raises(ValueError, match=message):
            AxisScheduleSpec.from_json(h, json.dumps(dict(record, generation=generation)))


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
@pytest.mark.parametrize("strategy", ["Dsatur"])
@pytest.mark.parametrize("balance", ["none", "nodes", "degree"])
def test_native_groups_metrics_and_replay(axis, strategy, balance, tmp_path):
    pcm = graph()
    spec = AxisScheduleSpec.coloured(pcm, axis=axis, strategy=strategy, balance=balance)
    assert spec.layers == colouring(pcm, axis=axis, strategy=strategy, balance=balance)
    inspection = spec.inspect()
    expected = [2, 1, 2, 0] if axis == "horizontal" else [1, 2, 1, 1, 0]
    assert inspection["node_degrees"] == expected
    assert inspection["total_edges"] == 5
    assert inspection["total_work"] == 6
    assert sum(inspection["layer_edge_counts"]) == 5
    assert sum(inspection["layer_work"]) == 6
    for position, layer in enumerate(spec.layer_order):
        start, end = inspection["layer_boundaries"][position:position + 2]
        assert spec.order[start:end] == spec.layers[layer]
    record = json.loads(spec.to_json())
    assert record["generation"] == dict(kind="colouring", strategy=strategy,
                                        colouring_seed=0, balance=balance)
    assert AxisScheduleSpec.from_json(pcm, spec.to_json()) == spec
    assert AxisScheduleSpec.from_json(pcm, spec.to_json()).to_json() == spec.to_json()
    assert "matrix-local" in spec.describe() and "dependency waves" in spec.describe()
    inspection["node_degrees"][0] = 999
    inspection["layer_boundaries"][0] = 99
    assert spec.node_degrees == tuple(expected)


def test_supplied_layers_are_distinct_from_waves_and_preserve_order():
    pcm = graph()
    spec = AxisScheduleSpec(pcm, layers=[[3, 1], [2, 0]], layer_order=[1, 0])
    assert spec.order == (2, 0, 3, 1)
    assert spec.waves == ((2, 3, 1), (0,))
    record = json.loads(spec.to_json())
    assert record["layers"] != record["waves"]
    assert record["layer_boundaries"] == [0, 2, 4]
    assert record["layer_edge_counts"] == [4, 1]
    assert record["layer_work"] == [4, 2]
    assert record["layer_max_degree"] == [2, 1]
    assert record["wave_edge_counts"] == [3, 2]
    assert record["wave_work"] == [4, 2]
    assert record["wave_max_degree"] == [2, 2]
    assert AxisScheduleSpec.from_json(pcm, spec.to_json()) == spec
    record["strict_independence"] = True
    with pytest.raises(ValueError, match="independence"):
        AxisScheduleSpec.from_json(pcm, json.dumps(record))


@pytest.mark.parametrize("axis", ["horizontal", "vertical"])
def test_empty_and_generated_order_records(axis):
    pcm = ldpc.PCM(0, 0, [0], [])
    empty = AxisScheduleSpec.coloured(pcm, axis=axis)
    assert empty.inspect()["total_work"] == 0
    assert empty.inspect()["layer_boundaries"] == [0]
    assert AxisScheduleSpec.from_json(pcm, empty.to_json()) == empty
    for spec in AxisScheduleSpec.generated(graph(), count=2, seed=17, axis=axis,
                                           layered=True, colouring="Dsatur"):
        assert spec.layers is None  # An order generator does not retain colour blocks.
        assert AxisScheduleSpec.from_json(graph(), spec.to_json()) == spec
    explicit = AxisScheduleSpec(graph(), axis=axis, order=range(4 if axis == "horizontal" else 5))
    assert AxisScheduleSpec.from_json(graph(), explicit.to_json()) == explicit


@pytest.mark.parametrize("field,value", [
    ("schema", "other"), ("version", 2), ("version", True),
    ("coordinates", "global"), ("node_degrees", [True, 1, 2, 0]),
    ("total_edges", 5.0), ("total_work", float("nan")),
    ("layer_boundaries", [0, 99]), ("waves", [[0, 1, 2, 3]]),
    ("wave_work", [0]), ("layer_max_degree", [False]),
    ("order", [True, 1, 2, 3]), ("layers", [[0, 0, 2, 3]]),
    ("layer_order", [0, 0]), ("strict_independence", 1),
    ("fingerprint", "changed"), ("unknown", 0),
])
def test_invalid_or_tampered_record(field, value):
    record = json.loads(AxisScheduleSpec.coloured(graph()).to_json())
    record[field] = value
    with pytest.raises(ValueError):
        AxisScheduleSpec.from_json(graph(), json.dumps(record))


def test_generation_validation_and_duplicate_fields():
    text = AxisScheduleSpec.coloured(graph()).to_json()
    for key, value in (("colouring_seed", True), ("colouring_seed", -1),
                       ("strategy", "unknown"), ("balance", "unknown"), ("unknown", 0)):
        record = json.loads(text)
        record["generation"][key] = value
        with pytest.raises(ValueError):
            AxisScheduleSpec.from_json(graph(), json.dumps(record))
    with pytest.raises(ValueError, match="duplicate"):
        AxisScheduleSpec.from_json(graph(), text.replace('"version": 1', '"version": 1, "version": 1'))


@pytest.mark.parametrize("other", [(3, 5, [0, 2, 3, 5], [3, 1, 0, 1, 2]), (4, 5, [0, 2, 3, 5, 5], [3, 2, 0, 1, 2]),
                                   (4, 5, [0, 2, 3, 5, 5], [1, 3, 0, 1, 2])], ids=["shape", "edges", "order of the edges"])
def test_a_record_belongs_to_the_edges_of_one_matrix_in_their_order(other):
    text = AxisScheduleSpec.coloured(graph()).to_json()
    with pytest.raises(ValueError, match="identity"):
        AxisScheduleSpec.from_json(ldpc.PCM(*other), text)


def test_a_scipy_matrix_has_the_schedule_of_its_pcm():
    sparse = pytest.importorskip("scipy.sparse")
    pcm = ldpc.PCM(4, 5, [0, 2, 3, 5, 5], [1, 3, 0, 1, 2])
    matrix = sparse.csr_matrix((np.ones(5, np.uint8), [1, 3, 0, 1, 2], [0, 2, 3, 5, 5]), shape=(4, 5))
    assert AxisScheduleSpec(matrix, order=range(4)) == AxisScheduleSpec(pcm, order=range(4))


@pytest.mark.parametrize("strategy", ["Dsatur", "WeightAscending"])
@pytest.mark.parametrize("windowed", [False, True])
def test_vibe_schedule_uses_the_prepared_local_graph(strategy, windowed):
    from test_sector_window_ensembles import problem

    model, rounds, shots = problem()
    window = dict(window=2, detector_rounds=rounds) if windowed else {}
    axes = ["horizontal", "vertical", "horizontal", "vertical"]
    decoder = ldpc.Vibe(model, proof="syndrome", prior_policy="feedback", axes=axes,
                         _layered_colouring=strategy, **window)
    before = decoder.batch_decode(shots, details=True)
    inners = decoder._decoder._inners if windowed else [decoder]
    for i, inner in enumerate(inners):
        for s in (0, 1):
            matrix = inner.model._sector_matrix(s, rewritten=True, format="pcm")
            for p, axis in enumerate(axes):
                spec = AxisScheduleSpec.from_sector(decoder, s, path=p, window=i if windowed else None)
                assert spec.axis == axis and spec.order == tuple(inner.path_order(p, s))
                assert spec.layers == colouring(matrix, axis=axis, strategy=strategy)
                assert spec.strict_independence
                assert AxisScheduleSpec.from_json(matrix, spec.to_json()) == spec
                spec.inspect()["order"][:] = 0
    after = decoder.batch_decode(shots, details=True)
    assert before[0].tobytes() == after[0].tobytes()
    assert before[1].converged.tobytes() == after[1].converged.tobytes()


def test_vibe_schedule_keeps_lead_order_and_distinguishes_waves():
    from test_sector_rewrites import _model

    model = _model("compact", 1)
    decoder = ldpc.Vibe(model, proof="syndrome", prior_policy="feedback")
    lead, reverse = (AxisScheduleSpec.from_sector(decoder, 0, path=p) for p in (0, 1))
    assert lead.layers == reverse.layers
    assert lead.layer_order == reverse.layer_order[::-1]
    assert lead.order == tuple(decoder.path_order(0, 0))
    assert lead.layer_order != tuple(range(len(lead.layers)))
    assert reverse.waves != tuple(reverse.layers[i] for i in reverse.layer_order)
    with pytest.raises(ValueError, match="identity"):  # of the matrix that the passes run on, not of the sector's own
        AxisScheduleSpec.from_json(model.sector_matrix(0, dense=True), lead.to_json())


def test_vibe_layers_fill_sixteen_checks_on_bb72():
    # A search finds as few layers of at most sixteen checks as there can be; a named DSATUR keeps its own colouring,
    # and so does every window that cuts the circuit.
    circuit = packaged_circuit("bb72_uniform_d6_p1e-3_xz")
    lanes, dsatur = ([AxisScheduleSpec.from_sector(decoder, s, path=p) for s in (0, 1) for p in (0, 2)]
                     for decoder in (ldpc.Vibe(circuit), ldpc.Vibe(circuit, _layered_colouring="Dsatur")))
    matrices = [SectorModel.from_circuit(circuit).sector_matrix(s, dense=True) for s in (0, 0, 1, 1)]
    assert [len(spec.layers) for spec in lanes] == [math.ceil(len(matrix) / 16) for matrix in matrices]
    assert max(len(layer) for spec in lanes for layer in spec.layers) == 16
    assert [len(spec.layers) for spec in dsatur] == [len(dsatur_layers(matrix)) for matrix in matrices]
    rounds = (np.arange(circuit.num_detectors) + 36) // 72   # 36 checks of the memory's basis open and close the circuit
    lanes, dsatur = ([AxisScheduleSpec.from_sector(decoder, s, window=w) for w in (0, 1) for s in (0, 1)]
                     for decoder in (ldpc.Vibe(circuit, detector_rounds=rounds, window=5),
                                     ldpc.Vibe(circuit, detector_rounds=rounds, window=5, _layered_colouring="Dsatur")))
    assert lanes == dsatur


def test_vibe_schedule_unlayered_and_refusals():
    prepared = four_detector_model([1, 0, 1, 0])
    options = dict(proof="syndrome", prior_policy="feedback")
    plain = ldpc.Vibe(prepared, layered=False, **options)
    order = AxisScheduleSpec.from_sector(plain, 1, path=2)
    assert order.layers is None and order.order == tuple(plain.path_order(2, 1))
    window = ldpc.Vibe(prepared, detector_rounds=[0, 0, 1, 1], window=2, **options)
    flooding = ldpc.Vibe(prepared, axes="flooding", iterations_per_pass=[1, 2, 1], ensemble_size=1, **options)
    for decoder, s, kwargs, reason in [
        (flooding, 0, {}, "flooding"),
        (plain, 2, {}, "sector"), (plain, True, {}, "sector"),
        (plain, 0, {"path": False}, "path"), (plain, 0, {"path": 8}, "path"),
        (plain, 0, {"window": 0}, "window"), (window, 0, {}, "window"),
        (window, 0, {"window": 2}, "window"), (prepared, 0, {}, "sector route"),
    ]:
        with pytest.raises(ValueError, match=reason):
            AxisScheduleSpec.from_sector(decoder, s, **kwargs)
