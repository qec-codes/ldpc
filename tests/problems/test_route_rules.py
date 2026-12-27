"""The automatic split's three rules (docs/sector_passing.md, "Assigning detectors to sectors"), held to their cases: for each problem no schema classifies, the route ``Vibe`` takes with no route word and with
``method='sector_passing'``, and the route a bare ``SinterDecoder(Vibe)`` task takes."""
from __future__ import annotations


import pytest

stim = pytest.importorskip("stim")

import ldpc  # noqa: E402
from ldpc._sector import split as sector  # noqa: E402
from ldpc.sector import find_partition  # noqa: E402

from _circuits import circuit as packaged_circuit, colour_only, cycle_circuit, unclassified_circuit, with_colour_coordinate  # noqa: E402


def _late_checks() -> stim.Circuit:
    """Check 0 at time 0 and checks 1 to 6 at time 1; every fault that flips L0 flips check 0 and one later check. The
    faults join all the checks in one class, and the boundary between the two times leaves L0 to one sector."""
    pairs = range(1, 7)
    return stim.Circuit("RY 0 1 2 3 4 5 6\nX_ERROR(0.01) 0 1 2 3 4 5 6\nMY 0 1 2 3 4 5 6\n"
                        "DETECTOR(0, 0, 0) " + " ".join(f"rec[{q - 7}]" for q in range(7)) + "\n"
                        + "\n".join(f"DETECTOR({q}, 0, 1) rec[{q - 7}]" for q in pairs)
                        + "\nOBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{q - 7}]" for q in pairs))


def _colour_only_dem(name: str) -> stim.DetectorErrorModel:
    """The circuit's detector error model with each detector's fourth coordinate (basis times 3 plus colour) reduced
    to the colour: no schema reads a basis from it, and no circuit is beside it."""
    return colour_only(packaged_circuit(name)).detector_error_model(decompose_errors=False)


def _without_coordinates(circuit: stim.Circuit) -> stim.Circuit:
    out = stim.Circuit()
    for op in circuit.flattened():
        out.append("DETECTOR", op.targets_copy(), []) if op.name == "DETECTOR" else out.append(op)
    return out


#: Each case: the problem, and its route with no route word, with method='sector_passing' and in a
#: bare SinterDecoder(Vibe) task. 'matrix' is the whole matrix, 'refused' a refusal naming the search; the others are
#: the automatic split's source.
CASES = {
    "twin faults in three rounds": (lambda: cycle_circuit(3, twins=True), "one_sector", "one_sector", "one_sector"),
    "a cycle in five rounds": (lambda: cycle_circuit(5), "periodic_split", "periodic_split", "periodic_split"),
    "a cycle in seven rounds": (lambda: cycle_circuit(7), "periodic_split", "periodic_split", "periodic_split"),
    "twin faults in three rounds without coordinates": (
        lambda: _without_coordinates(cycle_circuit(3, twins=True)), "matrix", "one_sector", "matrix"),
    "a cycle in five rounds without coordinates": (
        lambda: _without_coordinates(cycle_circuit(5)), "matrix", "refused", "matrix"),
    "a cycle cut at three rounds": (lambda: cycle_circuit(3), "matrix", "refused", "matrix"),
    "late checks": (_late_checks, "matrix", "time_split", "matrix"),
    "late checks, colour-coordinate detector error model": (
        lambda: with_colour_coordinate(_late_checks()).detector_error_model(),
        "colour_only_refused", "time_split", "colour_only_refused"),
    "colour-only superdense d5 detector error model": (
        lambda: _colour_only_dem("superdense_uniform_d5_p1e-3"),
        "colour_only_refused", "classes", "colour_only_refused"),
    "D0, D0 L0, D1 without coordinates": (
        lambda: stim.DetectorErrorModel("error(0.01) D0\nerror(0.02) D0 L0\nerror(0.01) D1"),
        "matrix", "one_sector", "matrix"),
    "non-CSS twin mechanisms without coordinates": (
        lambda: stim.Circuit("RY 0 1 2\nX_ERROR(0.01) 0 1 2\nMY 0 1 2\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-1]\n"
                             "OBSERVABLE_INCLUDE(0) rec[-3]"),
        "matrix", "one_sector", "matrix"),
    "time_split_three": (lambda: unclassified_circuit("time_split_three"), "matrix", "classes", "matrix"),
}

#: The evidence each automatic split's source writes (``split._automatic_split``).
_EVIDENCE = {"one sector": "one_sector", "automatic periodic split": "periodic_split",
             "automatic split from the mechanisms": "classes", "automatic time split": "time_split"}


def _route(decoder) -> str:
    partition = decoder.explain().get("partition")
    if not partition:
        assert decoder.explain()["route"].startswith("the whole detector error model"), decoder.explain()["route"]
        return "matrix"
    evidence = partition["evidence"].get(sector.AUTO_SPLIT_SCHEMA)
    if evidence is None:
        return "schema"
    return next(source for words, source in _EVIDENCE.items() if evidence.startswith(words))


def _refusal(error: ValueError) -> str:
    if "cannot be split into its sectors without the circuit or a partition" in str(error):
        return "colour_only_refused"
    assert "found no compatible detector annotations" in str(error), error
    return "refused"


def _built(problem, **keywords) -> str:
    try:
        decoder = ldpc.Vibe(problem, **keywords)
    except ValueError as error:
        return _refusal(error)
    return _route(decoder)


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_route_word_takes_the_route_the_rules_give(name) -> None:
    make, bare, sector_passing, _ = CASES[name]
    problem = make()
    assert _built(problem) == bare
    assert _built(problem, method="sector_passing") == sector_passing


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_bare_sinter_task_takes_the_route_of_its_detector_error_model(name) -> None:
    pytest.importorskip("sinter")
    from ldpc import sinter_decoder
    make, bare, _, task = CASES[name]
    problem = make()
    dem = problem if isinstance(problem, stim.DetectorErrorModel) else problem.detector_error_model(
        decompose_errors=False)
    try:
        route = _route(sinter_decoder.SinterDecoder(ldpc.Vibe).compile_decoder_for_dem(dem=dem)._decoder)
    except ValueError as error:
        route = _refusal(error)
    assert route == task
    assert task == (bare if isinstance(problem, stim.DetectorErrorModel) else _built(dem))


@pytest.mark.parametrize("name", sorted(name for name in CASES if "rounds" in name or name == "late checks"))
def test_a_time_or_periodic_split_is_taken_where_its_candidate_passes_the_logical_sector_screen(name) -> None:
    """Sector passing takes the time split where a time candidate has one logical sector, else the periodic split
    where a periodic candidate has one; where no candidate has one, no split is taken."""
    make, bare, sector_passing, _ = CASES[name]
    circuit = make()
    candidates = find_partition(circuit)["candidates"]
    times = [c for c in candidates if c["kind"] == "time_split" and c["logical_sector"] in (0, 1)]
    periodic = [c for c in candidates if c["kind"] == "periodic_split" and c["logical_sector"] in (0, 1)]
    if sector_passing == "time_split":
        assert times and bare == "matrix"
    elif sector_passing == "periodic_split":
        assert periodic and not times and bare == "periodic_split"
    elif any(c["kind"] == "time_split" for c in candidates):
        assert not periodic and not times
