"""The circuit files under ``stim_circuits/`` are the circuits that their names state."""

import re

import pytest

stim = pytest.importorskip("stim")

from _circuits import ROOT  # noqa: E402

BICYCLE = [f"bb_uniform/bb{name}.stim" for name in (
    "72_uniform_d6_p1e-3_x", "72_uniform_d6_p1e-3_xz", "90_uniform_d10_p1e-3_x", "90_uniform_d10_p1e-3_xz",
    "144_uniform_d12_p1e-3_x", "144_uniform_d12_p1e-3_xz")]
FILES = [f"superdense_uniform/superdense_uniform_d{distance}_p1e-3.stim" for distance in range(3, 22, 2)] + BICYCLE
Z_MEMORY = "bb_uniform/bb72_uniform_d6_p1e-3_xz.stim"   # every other circuit is an X memory
BASIS = {"M": "Z", "MR": "Z", "MX": "X", "MRX": "X"}


def test_the_folder_holds_these_circuits():
    folder = ROOT / "stim_circuits"
    assert {path.relative_to(folder).as_posix() for path in folder.rglob("*.stim")} == set(FILES)


@pytest.mark.parametrize("name", FILES)
def test_a_circuit_has_the_distance_rounds_and_noise_of_its_name_and_the_basis_of_its_memory(name):
    """The checks of a round and the rounds give the number of detectors, every channel has the rate in the name, and
    the observables read measurements in the basis of the memory."""
    code, distance, rate, kept = re.search(r"/(\w+)_uniform_d(\d+)_p(\de-\d)_?(x|xz|)\.stim", name).groups()
    circuit, distance = stim.Circuit.from_file(ROOT / "stim_circuits" / name), int(distance)
    qubits, observables = {"superdense": ((3 * distance ** 2 + 1) // 4, 1), "bb72": (72, 12), "bb90": (90, 8),
                           "bb144": (144, 12)}[code]
    checks = qubits - observables if code == "superdense" else qubits
    one_type = code != "superdense" and kept == "x"   # half the checks, and once more at the end
    assert circuit.num_detectors == (checks // 2 * (distance + 1) if one_type else checks * distance)
    assert circuit.num_observables == observables
    measured, observed, noise = [], set(), set()
    for step in circuit.flattened():
        if step.name in BASIS:
            measured += [BASIS[step.name]] * len(step.targets_copy())
        if step.name == "OBSERVABLE_INCLUDE":
            observed |= {measured[target.value] for target in step.targets_copy()}
        elif step.name not in ("DETECTOR", "SHIFT_COORDS", "QUBIT_COORDS"):
            noise |= set(step.gate_args_copy())
    assert noise == {float(rate)}
    assert observed == {"Z" if name == Z_MEMORY else "X"}


@pytest.mark.parametrize("name", [name for name in BICYCLE if name != "bb_uniform/bb72_uniform_d6_p1e-3_x.stim"])
def test_the_first_lines_of_a_bicycle_circuit_state_its_code_and_memory(name):
    circuit, text = stim.Circuit.from_file(ROOT / "stim_circuits" / name), open(ROOT / "stim_circuits" / name).read()
    size, distance, rate = re.search(r"bb(\d+)_uniform_d(\d+)_p(\de-\d)", name).groups()
    assert f"[[{size},{circuit.num_observables},{distance}]]" in text.split("\n")[0]
    basis = "Z" if name == Z_MEMORY else "X"
    assert f"memory basis: {basis}, rounds: {distance}, uniform circuit-level noise p = {float(rate)}" in text.split("\n")[1]
