"""The all-zero shifted syndrome on the sector decoder's single-shot entries.

``decode``, ``decode_correction`` and a one-row ``batch_decode`` answer that syndrome directly: no path starts and no
workspace is loaded. A decoder and its twin take the same calls, but for the all-zero ones, which the twin never
sees. An all-zero call publishes the fixed flips alone at cost zero, its counters name one shot on one worker and
nothing else, and every other call equals the twin's: a zero call leaves nothing that a later call reads. The cases
cover the logical and the physical row, one worker and a path team, both selection rules, a deterministic parent (a
syndrome shift, a fixed logical flip and fixed physical bits) and a negative prior, under which the all-zero syndrome
is an ordinary decode that the twin runs too.
"""
import numpy as np
import pytest

stim = pytest.importorskip("stim")
import ldpc
from ldpc.sector import SectorModel
from _circuits import circuit
from _helpers import SectorDecoder

# A probability-one mechanism (a deterministic parent: it shifts D0 and flips L0 on every shot), a probability-zero
# one (a fixed zero bit) and four stochastic ones: the zero answer is the shifted row [1, 0], whose logical row is
# the fixed flip and whose physical row holds the fixed bits.
SHIFTED_DEM = """
    error(1) D0 L0
    error(0) D1
    error(0.01) D0
    error(0.02) D1
    error(0.03) D0 D1
    error(0.01) D1 L0
    detector(0, 0, 0, 0) D0
    detector(1, 0, 0, 3) D1
"""
# A detector-silent p > 1/2 mechanism: f = 0 is a proof of the zero syndrome but not the cheapest one.
NEGATIVE_DEM = """
    error(0.01) D0
    error(0.01) D1
    error(0.9) L0
    detector(0, 0, 0, 0) D0
    detector(1, 0, 0, 3) D1
"""

#: Each case's rows as their set detectors: `zero` has the zero answer, `a` is a light and `b` a heavier row.
_D3 = dict(zero=[], a=[2], b=[3, 4, 5, 6])
_D5 = dict(zero=[], a=[43], b=[16, 35, 84, 89])
CASES = {"d3_vibe": _D3, "d5_vibe": _D5, "d3_cost": _D3, "d5_cost": _D5, "d3_first_valid": _D3,
         "shifted": dict(zero=[0], a=[], b=[0, 1]), "negative": dict(zero=[], a=[0], b=[0, 1])}
STEPS = (("zero", "logical"), ("zero", "logical"), ("a", "logical"), ("zero", "logical"), ("b", "logical"),
         ("zero", "physical"), ("a", "physical"), ("zero", "physical"), ("zero", "batch"), ("b", "batch"),
         ("zero", "logical"))
#: The single-shot kernel, which every single-shot call of a decoder names alike.
TABLE = ("kernel", "lane_width")


def build(case: str):
    """The case's decoder: ``Vibe``, cost selection, first-valid selection or a small model."""
    if case == "shifted":
        model = SectorModel.from_dem(stim.DetectorErrorModel(SHIFTED_DEM), partition=[0, 1])
        return SectorDecoder(model, ensemble_size=2, stop_at_first_valid_path=False)
    if case == "negative":
        model = SectorModel.from_dem(stim.DetectorErrorModel(NEGATIVE_DEM))
        return SectorDecoder(model, ensemble_size=2, stop_at_first_valid_path=False, backend="scalar")
    distance, form = case.split("_", 1)
    problem = circuit(f"superdense_uniform_{distance}_p1e-3")
    if form == "vibe":  # four paths: the times of earlier shots set a wider team's width on Apple silicon
        return ldpc.Vibe(problem, ensemble_size=4, stop_at_first_valid_path=False)
    model = SectorModel.from_circuit(problem)
    if form == "cost":
        return SectorDecoder(model, ensemble_size=4, stop_at_first_valid_path=False)
    return SectorDecoder(model, ensemble_size=4)


def call(decoder, entry: str, row: np.ndarray, threads: int) -> dict:
    """One single-shot call and everything a caller reads back after it."""
    route = error = out = None
    try:
        if entry == "logical":
            out = decoder.decode(row, num_threads=threads)
        elif entry == "physical":
            out = decoder.decode_correction(row, num_threads=threads)
        else:
            rows, details = decoder.batch_decode(row[None, :], num_threads=threads, details=True)
            out, route = rows[0], int(details.route[0])
    except ValueError as exc:
        error = str(exc)
    return dict(row=None if out is None else np.flatnonzero(out).tolist(),
                width=None if out is None else int(np.asarray(out).size), route=route, error=error,
                last_result=dict(decoder.last_result), counters=dict(decoder.counters),
                terminal_pool_size=int(decoder.terminal_pool_size), workspace_bytes=int(decoder.workspace_bytes))


@pytest.mark.parametrize("threads", (1, 0, 2))
@pytest.mark.parametrize("case", CASES)
def test_a_zero_shot_publishes_the_fixed_flips_and_leaves_nothing_behind(case, threads):
    decoder, twin = build(case), build(case)
    detectors, paths = decoder.model.detector_count, decoder.ensemble_size
    flips = [0] if case == "shifted" else []  # the first mechanism, whose observable is L0
    rows = {name: np.isin(np.arange(detectors), fired).astype(np.uint8) for name, fired in CASES[case].items()}
    tables = set()
    for step, (name, entry) in enumerate(STEPS):
        cell = (case, threads, step)
        got = call(decoder, entry, rows[name], threads)
        if got["error"] is None:
            tables.add(tuple(got["counters"][key] for key in TABLE))
        if name != "zero" or case == "negative":
            assert got == call(twin, entry, rows[name], threads), cell
            continue
        # Retained state reads as the twin's, which has run every non-zero call so far and no zero one.
        assert got["terminal_pool_size"] == twin.terminal_pool_size, cell
        assert got["workspace_bytes"] == twin.workspace_bytes, cell
        counters, capacity = got["counters"], got["counters"].pop("path_capacity")
        assert got["error"] is None and got["row"] == flips, cell
        assert got["width"] == (len(decoder.model.parents) if entry == "physical" else 1), cell
        assert got["route"] == (0 if entry == "batch" else None), cell
        assert got["last_result"] == dict(route="zero_syndrome", valid=True, cost=0.0, path=-1, cycle=-1), cell
        assert capacity == dict(available=0, paths=paths, requested=paths, rounds=0, task_threads=0, unit="threads"), cell
        ran = {key: value for key, value in counters.items() if key not in TABLE and np.any(value)}
        assert ran == dict(shots=1, tiles=1, workers_used=1, zero_syndrome=1), cell
    assert len(tables) == 1, (case, threads, tables)
