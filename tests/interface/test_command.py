"""The command ``ldpc`` on files that Stim wrote: the predictions and the count are those of ``batch_decode`` on the same
shots, and a mistake ends with one sentence and exit code 2.

``call`` runs the command in this process; ``run`` starts one of its own, as a user does, where that is what is tested.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import warnings
from importlib.metadata import entry_points
from pathlib import Path

import numpy as np
import pytest

stim = pytest.importorskip("stim")

import ldpc  # noqa: E402
from ldpc import __main__ as command  # noqa: E402

from _circuits import surface_circuit  # noqa: E402
from _helpers import skip_without_cuda  # noqa: E402
from _subprocess import package_environment  # noqa: E402

CLASSES = {"vibe": ldpc.Vibe, "bp_lsd": ldpc.BpLsdDecoder, "bp_osd": ldpc.BpOsdDecoder, "bp": ldpc.BpDecoder}
SHOTS = 3000
SHELL = package_environment()
#: The system's words for a file to read that is not there.
MISSING = "The system cannot find the file" if os.name == "nt" else "No such file"
#: The options that name the module's circuit and shots.
SHOTS_OF = ("--circuit", "circuit.stim", "--in", "shots.b8")


def run(folder: Path, *words: str, **options) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "ldpc", *words], cwd=folder, timeout=120,
                          **{"env": SHELL, "capture_output": True, "text": True, **options})


@pytest.fixture
def call(files, monkeypatch, capfdbinary):
    """``call(*words)``: the exit code, the standard output and the standard error of the command in the folder of ``files``."""
    monkeypatch.chdir(files)
    monkeypatch.setattr(warnings, "formatwarning", warnings.formatwarning)  # the command sets it, this puts it back

    def called(*words: str) -> tuple[int, str, str]:
        monkeypatch.setattr(sys, "argv", ["ldpc", *words])
        code = 0
        try:
            command.main()
        except SystemExit as end:
            code = end.code
        out, err = capfdbinary.readouterr()
        return code, out.decode(), err.decode()

    return called


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> Path:
    """A folder with a circuit, its model, and shots with their flips in several formats."""
    folder = tmp_path_factory.mktemp("command")
    seen = subprocess.run([sys.executable, "-c", "import ldpc; print(ldpc.__file__)"], cwd=folder, env=SHELL,
                          capture_output=True, text=True, check=True).stdout.strip()
    assert os.path.samefile(seen, ldpc.__file__)
    circuit = surface_circuit(3, 9, "x", 3e-3)
    circuit.to_file(folder / "circuit.stim")
    circuit.detector_error_model().to_file(folder / "model.dem")
    circuit.detector_error_model(decompose_errors=True).to_file(folder / "split.dem")
    events, flips = circuit.compile_detector_sampler(seed=3).sample(SHOTS, separate_observables=True)
    np.savez(folder / "shots.npz", events=events, flips=flips)
    for form in command.FORMATS:
        stim.write_shot_data_file(data=events, path=folder / f"shots.{form}", format=form, num_detectors=72)
        stim.write_shot_data_file(data=flips, path=folder / f"flips.{form}", format=form, num_observables=1)
        stim.write_shot_data_file(data=np.hstack([events, flips]), path=folder / f"both.{form}", format=form,
                                  num_detectors=72, num_observables=1)
    return folder


def expected(files: Path, decoder: str, **keywords) -> tuple[np.ndarray, int]:
    """The predictions of ``batch_decode`` and its mistakes."""
    circuit, shots = stim.Circuit.from_file(files / "circuit.stim"), np.load(files / "shots.npz")
    rows = CLASSES[decoder](circuit, **keywords).batch_decode(shots["events"]).astype(bool)
    return rows, int((rows != shots["flips"]).any(axis=1).sum())


def text(rows: np.ndarray) -> str:
    """Predictions of one observable in the format 01."""
    return "".join(f"{int(row[0])}\n" for row in rows)


@pytest.mark.parametrize("problem", [("--circuit", "circuit.stim"), ("--dem", "model.dem")])
@pytest.mark.parametrize("decoder, words, keywords", [
    *((name, "", {}) for name in CLASSES),
    *((name, "--window 4 --commit=3", {"window": 4, "commit": 3}) for name in ("vibe", "bp_lsd", "bp_osd")),
    ("vibe", "--method sector_passing --layered --iterations_per_pass 4,8,16 --refinement 64",
     {"method": "sector_passing", "layered": True, "iterations_per_pass": (4, 8, 16), "refinement": 64}),
])
def test_the_predictions_and_the_count_are_those_of_batch_decode(files, call, tmp_path, problem, decoder, words,
                                                                 keywords) -> None:
    given = (*words.split(), *problem, "--in", "shots.b8", "--decoder", decoder)
    rows, mistakes = expected(files, decoder, **keywords)
    assert not keywords or (rows != expected(files, decoder)[0]).any()  # so a keyword that is lost shows
    out = tmp_path / "predictions.b8"
    assert call("predict", *given, "--out", str(out)) == (0, "", "")
    np.testing.assert_array_equal(stim.read_shot_data_file(path=out, format="b8", num_observables=1), rows)
    code, printed, said = call("count_mistakes", *given, "--obs_in", "flips.01")
    assert (code, printed) == (0, f"{mistakes} / 3000\n") and mistakes > 0
    line = re.fullmatch(r"error rate (\S+) \(exact 95 % interval (\S+) to (\S+)\), [\d,]+ shots per second\n", said)
    assert line is not None and float(line[2]) < float(line[1]) < float(line[3])


@pytest.mark.parametrize("form", command.FORMATS)
def test_every_format_goes_in_and_out(files, call, tmp_path, form) -> None:
    """By the file's ending, and by name where the ending says nothing."""
    rows, mistakes = expected(files, "bp_lsd")
    (tmp_path / "shots").write_bytes((files / f"shots.{form}").read_bytes())
    for shots, out, names in ((f"shots.{form}", f"rows.{form}", ()),
                              (str(tmp_path / "shots"), "rows", ("--in_format", form, "--out_format", form))):
        assert call("predict", "--circuit", "circuit.stim", "--in", shots, "--out", str(tmp_path / out),
                    "--decoder", "bp_lsd", *names) == (0, "", "")
        np.testing.assert_array_equal(
            stim.read_shot_data_file(path=tmp_path / out, format=form, num_observables=1), rows)
    # With the true flips behind the detection events. A dets file names them, so predict needs no option there.
    both, option = ("--circuit", "circuit.stim", "--in", f"both.{form}"), "--in_includes_appended_observables"
    assert call("predict", *both, "--decoder", "bp_lsd", *[option] * (form != "dets")) == (0, text(rows), "")
    assert call("count_mistakes", *both, "--decoder", "bp_lsd", option)[:2] == (0, f"{mistakes} / 3000\n")


def test_the_installed_program_ldpc_is_this_command() -> None:
    programs = entry_points(group="console_scripts", name="ldpc")
    if not programs:
        pytest.skip("this package was not installed from a wheel")
    assert {program.load() for program in programs} == {command.main}


def test_standard_input_and_output_carry_bytes_and_leave_no_file(files, tmp_path_factory) -> None:
    """Every byte value passes the pipes, and the temporary folder, whose name may have any letters, is empty again."""
    folder = tmp_path_factory.mktemp("données λ")
    rows = np.arange(256 * 9, dtype=np.uint8).reshape(256, 9)
    dense = ldpc.Vibe(stim.Circuit.from_file(files / "circuit.stim")).batch_decode(rows, bit_packed=True)
    for words, shots, printed, sentence in (
            ("", (files / "shots.01").read_bytes(), text(expected(files, "vibe")[0]), ""),
            ("--in_format b8", rows.tobytes(), text(dense), ""),
            ("--in_format b8 --out_format b8", rows.tobytes(), dense.tobytes().decode(), ""),
            ("--in_format b8", bytes(10), "", "standard input: b8 data ended in middle of record"),
            ("--in_format b8 --num_threads -1", rows.tobytes(), "", "num_threads must be non-negative")):
        done = run(files, "predict", "--circuit", "circuit.stim", *words.split(), input=shots, text=False,
                   env={**SHELL, "TMPDIR": str(folder)})
        assert (done.returncode, done.stdout) == (2 if sentence else 0, printed.encode())
        assert re.match(f"ldpc predict: error: {sentence}" if sentence else "$", done.stderr.decode())
        assert not os.listdir(folder)


def test_a_file_decoded_in_parts_gives_the_same_result(files, call, monkeypatch) -> None:
    rows, mistakes = expected(files, "vibe")
    monkeypatch.setattr(command, "PART_BYTES", 72 * 700)
    assert call("predict", *SHOTS_OF) == (0, text(rows), "")
    assert call("count_mistakes", *SHOTS_OF, "--obs_in", "flips.b8")[:2] == (0, f"{mistakes} / 3000\n")


def test_a_split_model_decodes_after_one_line_of_warning(files) -> None:
    done = run(files, "predict", "--dem", "split.dem", "--in", "shots.b8")
    with pytest.warns(UserWarning, match="split into parts"):
        decoder = ldpc.Vibe(stim.DetectorErrorModel.from_file(files / "split.dem"))
    assert (done.returncode, done.stdout) == (0, text(decoder.batch_decode(np.load(files / "shots.npz")["events"])))
    assert done.stderr.startswith("ldpc predict: warning: this detector error model has its errors split")
    assert done.stderr.count("\n") == 1


def test_a_reader_that_leaves_ends_the_command_quietly(files) -> None:
    reader, writer = os.pipe()
    os.close(reader)
    try:
        done = run(files, "predict", *SHOTS_OF, capture_output=False, stdout=writer, stderr=subprocess.PIPE)
    finally:
        os.close(writer)
    assert (done.returncode, done.stderr) == (1, "")


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="this system has no /dev/full")
def test_a_full_device_ends_the_command_with_one_sentence(files) -> None:
    named = run(files, "predict", *SHOTS_OF, "--out", "/dev/full")
    with open("/dev/full", "wb") as full:
        printed = run(files, "predict", *SHOTS_OF, capture_output=False, stdout=full, stderr=subprocess.PIPE)
    for done in (named, printed):
        assert done.returncode == 2
        assert re.fullmatch(r"ldpc predict: error: .*No space left on device\n", done.stderr)


@pytest.mark.parametrize("words, sentence", [
    (("--circuit", "none.stim", "--in", "shots.b8"), "none.stim: Failed to open"),
    (("--circuit", "shots.01", "--in", "shots.b8"), "shots.01: "),
    (("--dem", "circuit.stim", "--in", "shots.b8"), "circuit.stim: "),
    (("--circuit", "circuit.stim", "--in", "none.b8"), f"none.b8: {MISSING}"),
    ((*SHOTS_OF, "--obs_in", "none"), f"none: {MISSING}"),
    ((*SHOTS_OF, "--out", "none/rows.01"), "none/rows.01: No such file"),
    ((*SHOTS_OF, "--out", "shots.b8"), "shots.b8 is one of the files to read"),
    ((*SHOTS_OF, "--out", "few.01", "--num_threads", "-1"), "num_threads must be non-negative"),
    ((*SHOTS_OF, "--out", "few.01", "--num_threads", "-1", "--obs_in", "flips.b8"), "num_threads must be non-negative"),
    (("--circuit", "circuit.stim", "--in", "flips.01"), "flips.01: 01 data ended in middle of record"),
    ((*SHOTS_OF, "--obs_in", "few.01"), "shots.b8 holds 3000 shots and few.01 2"),
    (("--circuit", "circuit.stim", "--in", "empty.b8"), "empty.b8 holds no shots"),
    (("--circuit", "bare.stim", "--in", "shots.b8"), "bare.stim has 1 detectors and 0 observables"),
    ((*SHOTS_OF, "--commit", "2"), "Vibe: commit given without detector_rounds and window"),
    (("--circuit", "timeless.stim", "--in", "flips.01", "--window", "2"), "Vibe: window=2 with no detector_rounds"),
    ((*SHOTS_OF, "--refinment", "128"), "Vibe() got an unexpected keyword 'refinment'"),
    ((*SHOTS_OF, "--channel_probs", "0.01"), "Vibe: channel_probs: the circuit or detector error model carries its priors"),
    ((*SHOTS_OF, "--decoder", "bp", "--logical_observables", "[[0]]"), "logical_observables: the circuit or detector error model carries"),
    ((*SHOTS_OF, "--layered", "False", "more"), "unrecognized arguments: more"),
])
def test_a_mistake_ends_with_one_sentence(files, call, words, sentence) -> None:
    (files / "few.01").write_text("0\n1\n")
    (files / "empty.b8").write_bytes(b"")
    (files / "bare.stim").write_text("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\n")
    (files / "timeless.stim").write_text("X_ERROR(0.1) 0\nM 0\nDETECTOR(1, 0) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    before, name = (files / "shots.b8").read_bytes(), "count_mistakes" if "--obs_in" in words else "predict"
    code, printed, said = call(name, *words)
    assert (code, printed) == (2, "")
    assert said.startswith(f"ldpc {name}: error: {sentence}") and said.count("\n") == 1
    assert (files / "shots.b8").read_bytes() == before and (files / "few.01").read_text() == "0\n1\n"


def test_export_writes_the_decoder_with_its_record(call, files) -> None:
    """The file holds the keywords and the value of every option. ``--config`` builds the decoder of a saved record."""
    code, held, err = call("export", "--circuit", "circuit.stim", "--refinement", "64")
    assert (code, err) == (0, "")
    fields = json.loads(held)
    assert fields["configuration"] == {"refinement": 64} and fields["options"][0]["refinement"] == 64
    assert fields["options"][0].keys() >= {"vote_lead", "joint_repair"}
    assert len(fields["probabilities"]) == len(fields["fault_detectors"]) == len(fields["fault_observables"])
    (files / "saved.json").write_text(json.dumps(fields["configuration"]))
    assert call("export", "--circuit", "circuit.stim", "--config", "saved.json", "--out", "decoder.json") == (0, "", "")
    assert (files / "decoder.json").read_text() == held
    (files / "saved.json").write_text(json.dumps(ldpc.BpOsdDecoder(stim.Circuit.from_file(files / "circuit.stim"), max_iterations=7).configuration()))
    assert call("predict", *SHOTS_OF, "--config", "saved.json") == call("predict", *SHOTS_OF, "--decoder", "bp_osd", "--max_iterations", "7")
    (files / "list.json").write_text("[1]")
    (files / "own.json").write_text(json.dumps({"decoder_class": "BpLsdDecoder", "logical_observables": [[0]]}))
    (files / "named.json").write_text(json.dumps({"decoder_class": "BpLsdDecoder", "method": "sector_passing", "partition": "sha256:0"}))
    for words, sentence in ((("--window", "4", "--commit", "2"), "decoders with windows"), (("--method", "full"), "Vibe on the whole check matrix"),
                            (("--precision", "f64"), "precision='f64'"), (("--decoder", "bp_lsd", "--precision", "i16"), "precision='i16' on the whole"),
                            (("--_cuda_twin",), "the private option _cuda_twin"),
                            (("--config", "saved.json", "--decoder", "bp"), "--config holds the decoder"), (("--config", "circuit.stim"), "circuit.stim: "),
                            (("--config", "list.json"), "list.json: "), (("--config", "named.json"), "partition= by a digest"),
                            (("--config", "own.json"), "logical_observables: the circuit")):
        code, out, err = call("export", "--circuit", "circuit.stim", *words)
        assert (code, out) == (2, "") and err.startswith("ldpc export: error: ") and sentence in err and err.count("\n") == 1


def test_without_stim_the_command_names_what_to_install(files, tmp_path) -> None:
    (tmp_path / "stim.py").write_text("raise ImportError('no stim')\n")
    shell = {**SHELL, "PYTHONPATH": os.pathsep.join([str(tmp_path), SHELL["PYTHONPATH"]])}
    done = run(files, "predict", *SHOTS_OF, env=shell)
    assert (done.returncode, done.stdout) == (2, "")
    assert done.stderr == "ldpc predict: error: the files are read with Stim: pip install stim\n"
    assert run(files, "predict", "--help", env=shell).returncode == 0


def test_the_printed_example_runs_from_an_empty_folder(tmp_path) -> None:
    lines = command.EPILOG.partition("example:\n")[2].replace("\\\n", "").splitlines()
    assert [line.split()[0] for line in lines] == ["stim", "stim", "ldpc", "ldpc", "ldpc"]
    for line in lines:
        program, *words = line.split()
        if program == "stim":
            stims = "import stim, sys; sys.exit(stim.main(command_line_args=sys.argv[1:]))"
            subprocess.run([sys.executable, "-c", stims, *words], cwd=tmp_path, check=True, timeout=120)
        else:
            done = run(tmp_path, *words)
            assert done.returncode == 0, done.stderr
    assert len((tmp_path / "predictions.01").read_text().splitlines()) == 100_000
    assert done.stdout.endswith(" / 100000\n")


def test_the_gpu_decodes_the_same_file(files) -> None:
    skip_without_cuda()
    for words, keywords in (((), {}), (("--window", "4", "--commit", "3"), {"window": 4, "commit": 3})):
        done = run(files, "predict", *SHOTS_OF, "--backend", "cuda", *words)
        assert (done.returncode, done.stderr) == (0, "")
        assert done.stdout == text(expected(files, "vibe", backend="cuda", **keywords)[0])
