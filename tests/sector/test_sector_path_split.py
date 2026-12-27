"""The sector path team's visit-pair split at batch one.

An explicit ``num_threads`` of at least twice the path team's workers, on a process holding that many physical
cores, brings one more thread a worker. These threads run visit 1 of a path's initial marginal pair while its worker
runs visit 0, as does a worker with no path left to start. The two visits read nothing from each other, so the payload
is the unsplit team's: every cell compares the split call with the one-worker route and the unsplit team byte for byte,
``last_result`` included, and reads the adoption back from ``workers_used`` (the workers plus their helpers). The
exception paths of the hand-off are reached by ``tests/cpp/sector_early_end.cpp`` through its split seam.
"""


import numpy as np
import pytest

import ldpc
from ldpc.sector import SectorModel
from _circuits import surface_circuit
from _helpers import SectorDecoder, l3_domain_core_counts, openmp_runtime

stim = pytest.importorskip("stim")

PATHS = 2
# A build without OpenMP runs every single-shot path on one worker.
OPENMP = hasattr(openmp_runtime(), "omp_get_max_threads")


def physical_cores():
    return int(ldpc._core._runtime_cpu_budget()[1])


def expected_team(decoder, threads, paths=PATHS):
    """(workers, helper counts): the path team a call asking for ``threads`` gets, and the helper counts its split
    may add: the split needs every worker pair in the calling thread's L3 domain, so a mask across domains of
    different sizes admits both answers."""
    if not OPENMP or threads <= 1:
        return 1, {0}
    workers = min(threads, decoder.worker_cap, paths, physical_cores())  # one worker a physical core
    split = workers > 1 and threads >= 2 * workers and min(physical_cores(), decoder.worker_cap) >= 2 * workers
    domains = l3_domain_core_counts() or [2 * workers]
    return workers, {workers if split and domain >= 2 * workers else 0 for domain in domains}


@pytest.fixture(scope="module")
def noisy():
    circuit = surface_circuit(p=0.03)
    shots = circuit.compile_detector_sampler(seed=5).sample(200).astype(np.uint8)
    return SectorModel.from_circuit(circuit), shots[shots.any(axis=1)][:40]


def outputs(decoder, shots, threads, logical):
    call = decoder.decode if logical else decoder.decode_correction
    rows, results, used = [], [], set()
    for syndrome in shots:
        rows.append(bytes(call(syndrome, num_threads=threads)))
        result = decoder.last_result
        results.append(tuple(result[key] for key in ("route", "valid", "cost", "path", "cycle")))
        used.add(decoder.counters["workers_used"])
    return rows, results, used


RECIPES = {
    "default": dict(ensemble_size=PATHS),
    "first_valid": dict(ensemble_size=PATHS, stop_at_first_valid=True, stop_at_first_valid_path=True),
    "k1": dict(ensemble_size=PATHS, stop_at_first_valid=True, stop_at_first_valid_path=False, correction_limit=1),
    "minsum": dict(ensemble_size=PATHS, interface_rule="minsum"),
    "vertical": dict(ensemble_size=PATHS, axes="vertical"),
    "f64": dict(ensemble_size=PATHS, precision="f64"),
    "i16": dict(ensemble_size=PATHS, precision="i16"),
    "i8": dict(ensemble_size=PATHS, precision="i8"),
    "logical": dict(ensemble_size=PATHS, proof="logical_sector"),
}


@pytest.mark.parametrize("recipe", list(RECIPES))
def test_the_split_team_publishes_the_unsplit_payload(noisy, recipe):
    model, shots = noisy
    options = RECIPES[recipe]
    logical = options.get("proof") == "logical_sector"
    decoder = SectorDecoder(model, **options)
    serial = outputs(decoder, shots, 1, logical)
    team = outputs(decoder, shots, PATHS, logical)
    split = outputs(decoder, shots, 2 * PATHS, logical)
    assert serial[:2] == team[:2] == split[:2]
    workers, options = expected_team(decoder, 2 * PATHS)
    # The all-zero shifted syndrome takes no team, so a call reads either one worker or the whole split team.
    assert split[2] <= {1} | {workers + helpers for helpers in options}
    assert any(workers + helpers in split[2] for helpers in options) or workers == 1


def test_the_split_adopts_on_physical_cores(noisy):
    """Non-vacuity: on a host with the cores, the call runs every helper."""
    if not OPENMP:
        pytest.skip("the path team needs an OpenMP build")
    model, shots = noisy
    decoder = SectorDecoder(model, ensemble_size=PATHS)
    if min(physical_cores(), decoder.worker_cap) < 2 * PATHS or min(l3_domain_core_counts() or [2 * PATHS]) < 2 * PATHS:
        pytest.skip(f"thread-budget: the split needs {2 * PATHS} physical cores in every L3 domain of this process's "
                    f"affinity")
    decoder.decode_correction(shots[0], num_threads=2 * PATHS)
    assert decoder.counters["workers_used"] == 2 * PATHS


#: An unspecified request keeps one thread a worker, and the other is one thread short of a helper for every worker.
@pytest.mark.parametrize("threads", (0, 2 * PATHS - 1))
def test_the_split_declines(noisy, threads):
    model, shots = noisy
    decoder, reference = (SectorDecoder(model, ensemble_size=PATHS) for _ in range(2))
    rows, results, used = outputs(decoder, shots, threads, False)
    assert (rows, results) == outputs(reference, shots, 1, False)[:2]
    resolved = decoder.worker_cap if threads == 0 else threads
    workers = min(resolved, decoder.worker_cap, PATHS) if OPENMP else 1
    assert used <= {1, workers}
