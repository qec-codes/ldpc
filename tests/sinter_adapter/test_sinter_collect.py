"""Sinter's own command and ``sinter.collect`` on tasks without a detector error model.

Sinter then makes the model itself and splits its errors for matching decoders wherever Stim can. The adapter joins the
parts again, without a warning: the user has nothing to mend.
"""

from __future__ import annotations

import re
import subprocess
import sys
import warnings

import numpy as np
import pytest

sinter = pytest.importorskip("sinter")
stim = pytest.importorskip("stim")

from _circuits import circuit as packaged_circuit  # noqa: E402
from _subprocess import package_environment  # noqa: E402
import ldpc  # noqa: E402
from ldpc._sinter.join import join_errors  # noqa: E402
from ldpc.dem import compile_dem, iter_mechanisms  # noqa: E402
from ldpc.sinter_decoder import SinterDecoder, SinterSampler, sinter_decoders  # noqa: E402

NOISE = {"after_clifford_depolarization": 0.005, "before_measure_flip_probability": 0.004}


def surface(distance: int = 3, rounds: int = 3) -> stim.Circuit:
    return stim.Circuit.generated("surface_code:rotated_memory_x", distance=distance, rounds=rounds, **NOISE)


def split(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """The model Sinter makes of a circuit whose errors Stim can split."""
    dem = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    assert "^" in str(dem)
    return dem


@pytest.mark.parametrize("cls, keywords", [
    (ldpc.Vibe, {}), (ldpc.Vibe, {"method": "sector_passing"}), (ldpc.Vibe, {"method": "full", "max_iterations": 5}),
    (ldpc.Vibe, {"window": 4, "commit": 2}), (ldpc.BpLsdDecoder, {}), (ldpc.BpLsdDecoder, {"method": "sector_passing"}),
    (ldpc.BpOsdDecoder, {}), (ldpc.BpOsdDecoder, {"window": 4}), (ldpc.BpDecoder, {}),
])
def test_a_split_model_gives_the_predictions_of_the_whole_one(cls, keywords) -> None:
    circuit = surface(rounds=8)
    shots = circuit.compile_detector_sampler(seed=7).sample(2000, bit_packed=True)
    decoder = SinterDecoder(cls, **keywords)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*split into parts")
        whole, joined = (decoder.compile_decoder_for_dem(dem=dem).decode_shots_bit_packed(
            bit_packed_detection_event_data=shots) for dem in (circuit.detector_error_model(), split(circuit)))
    np.testing.assert_array_equal(joined, whole)


@pytest.mark.parametrize("adapter", [SinterDecoder, SinterSampler])
def test_collect_takes_a_task_without_a_model(adapter) -> None:
    stats, = sinter.collect(num_workers=1, tasks=[sinter.Task(circuit=surface())], max_shots=2000,
                            decoders=["ldpc_vibe"], custom_decoders=sinter_decoders(adapter(ldpc.Vibe)))
    assert stats.shots >= 2000 and 0 < stats.errors < stats.shots / 10


def middle_round(detector, coordinates):
    """A split of one's own, which a worker imports from this module."""
    return int(coordinates[2]) == 1


def test_workers_make_no_mistake_where_the_answer_is_certain() -> None:
    """The observable is the parity of three measured detectors. Sinter's processes build each decoder from its pickle:
    a window of an integer sector route, a split given as a function, a cohort drawn from a seed and a single class."""
    circuit = stim.Circuit("".join(f"R 0\nX_ERROR(0.2) 0\nM 0\nDETECTOR(0, 0, {time}) rec[-1]\n"
                                   "OBSERVABLE_INCLUDE(0) rec[-1]\n" for time in range(3)))
    crossed = dict(method="sector_passing", proof="syndrome", prior_policy="feedback")
    decoders = sinter_decoders(SinterDecoder(ldpc.BpOsdDecoder), aliases={
        "window": SinterDecoder(ldpc.Vibe, **crossed, partition=[0, 1, 0], precision="i16", fractional_bits=8,
                                ensemble_size=2, window=2, _window_chunk_shots=3, _max_batch_shots=5),
        "split": SinterDecoder(ldpc.Vibe, **crossed, partition=middle_round),
        "cohort": SinterDecoder(ldpc.Vibe, method="full", ensemble_size=4, seed=5, _max_batch_shots=100)})
    stats = sinter.collect(num_workers=2, tasks=[sinter.Task(circuit=circuit)], max_shots=1000, decoders=list(decoders),
                           custom_decoders=decoders)
    assert sorted(stat.decoder for stat in stats) == sorted(decoders)
    assert all(stat.shots >= 1000 and stat.errors == stat.discards == 0 for stat in stats)


def test_the_registry_without_arguments_holds_the_three_decoders() -> None:
    registry = sinter_decoders()
    assert {name: decoder.decoder_class for name, decoder in registry.items()} == {
        "ldpc_vibe": "Vibe", "ldpc_bp_lsd": "BpLsdDecoder", "ldpc_bp_osd": "BpOsdDecoder"}
    assert registry["ldpc_vibe"] == SinterDecoder(ldpc.Vibe)


@pytest.mark.parametrize("circuit", [
    surface(), surface(rounds=20), surface(5, 5), packaged_circuit("superdense_uniform_d3_p3e-3"),
    stim.Circuit(re.sub(r"DEPOLARIZE1\([^)]*\)", "PAULI_CHANNEL_1(0.002, 0.001, 0.003)", str(surface(3, 4)))),
], ids=["d3", "repeated rounds", "d5", "superdense", "pauli channel"])
def test_the_joined_model_is_the_whole_one(circuit) -> None:
    whole = circuit.detector_error_model(approximate_disjoint_errors=True)
    joined = join_errors(split(circuit))
    lines, expected = (re.sub(r"error\([^)]*\)", "error", str(dem)) for dem in (joined, whole))
    assert lines == expected
    np.testing.assert_allclose(compile_dem(joined).channel_probs, compile_dem(whole).channel_probs, rtol=1e-13)
    assert join_errors(whole) is whole


def test_targets_named_twice_cancel_and_equal_errors_merge() -> None:
    dem = stim.DetectorErrorModel("""
        error(0.1) D1 L0 ^ D0 D1
        error(0.2) D0 L0
        detector(1, 2) D0
        repeat 2 {
            error(0.3) D2 ^ D1
            shift_detectors(0, 0, 1) 1
        }
    """)
    assert join_errors(dem) == stim.DetectorErrorModel(f"""
        error({0.1 + 0.2 - 2 * 0.1 * 0.2}) D0 L0
        detector(1, 2) D0
        repeat 2 {{
            error(0.3) D1 D2
            shift_detectors(0, 0, 1) 1
        }}
    """)
    whole = join_errors(stim.DetectorErrorModel("shift_detectors 2\nerror(0.1) D0 D7 L3 ^ D7 L3"))
    assert (whole.num_detectors, whole.num_observables) == (10, 4)
    assert [mechanism.detectors for mechanism in iter_mechanisms(whole)] == [(2,)]


def test_the_command_of_sinter_finds_the_decoders(tmp_path) -> None:
    surface().to_file(tmp_path / "surface.stim")
    packaged_circuit("superdense_uniform_d5_p3e-3").to_file(tmp_path / "superdense.stim")
    names = sorted(sinter_decoders())
    done = subprocess.run(
        [sys.executable, "-c", "import os, sys, ldpc; assert os.path.samefile(ldpc.__file__, sys.argv.pop(1)); "
         "from sinter._command._main import main; sys.exit(main())", ldpc.__file__, "collect",
         "--circuits", "surface.stim", "superdense.stim", "--decoders", *names, "--processes", "2", "--max_shots",
         "2000", "--custom_decoders_module_function", "ldpc.sinter_decoder:sinter_decoders", "--save_resume_filepath",
         "stats.csv", "--quiet"], cwd=tmp_path, env=package_environment(), capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    stats = sinter.read_stats_from_csv_files(tmp_path / "stats.csv")
    assert sorted(stat.decoder for stat in stats) == sorted(names * 2)
    assert all(stat.shots >= 2000 and 0 < stat.errors < stat.shots / 10 for stat in stats)
