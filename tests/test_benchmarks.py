"""The benchmark runs, its rows have the columns of ``benchmarks/data/results.csv``, and every call in that table builds.

A run whose clock is the C++ program builds it with CMake and is marked slow. The other runs take calls that the program
does not know, so Python holds the clock.
"""

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import subprocess
import sys

import numpy as np
import pytest

stim = pytest.importorskip("stim")

import ldpc  # noqa: E402
from ldpc import __main__ as command  # noqa: E402

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
TABLES = sorted((BENCHMARKS / "data").glob("*.csv"))
sys.path.insert(0, str(BENCHMARKS))
import run  # noqa: E402
from _circuits import both_sides_dem  # noqa: E402
from _helpers import cuda_unavailable  # noqa: E402

ROWS = [(table.name, row) for table in TABLES for row in run.read(table)]
# Each call of the tables with a circuit of the fewest rounds that it stands with.
CALLS = {row["decoder"]: row["circuit"] for _, row in sorted(ROWS, key=lambda each: -int(each[1]["rounds"]))
         if row["decoder"].startswith("ldpc.")}
BP = "ldpc.BpDecoder(circuit, max_iterations=4, precision='f64')"


@pytest.fixture(scope="module")
def builds(tmp_path_factory):
    return tmp_path_factory.mktemp("runner")


def rows_of(path):
    with open(path, newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    assert tuple(reader.fieldnames) == run.COLUMNS
    return rows


@pytest.mark.parametrize("table", TABLES, ids=lambda path: path.stem)
def test_a_table_has_the_columns_and_consistent_numbers(table):
    rows = rows_of(table)
    assert rows and len({tuple(row[name] for name in run.KEY) for row in rows}) == len(rows)
    for row in rows:
        assert row["shots"] or row["shot_us_round"]
        if row["shot_us_round"]:
            assert float(row["shot_low"]) <= float(row["shot_us_round"]) <= float(row["shot_high"])
        if row["shot_p99"]:
            assert float(row["shot_median"]) <= float(row["shot_p99"])
        if row["shots"]:
            low, high = run.clopper_pearson(int(row["failures"]), int(row["shots"]))
            assert [float(row["rate_low"]), float(row["rate_high"])] == pytest.approx([low, high], rel=0.01)
        if row["batch_rounds_s"]:
            assert float(row["batch_low"]) <= float(row["batch_rounds_s"]) <= float(row["batch_high"])


def test_every_circuit_is_a_superdense_a_surface_or_a_bicycle_code_with_uniform_noise_at_a_thousandth():
    names = {row["circuit"] for _, row in ROWS} | {name for family in run.FAMILIES.values() for name in family.values()}
    for name in names:
        assert re.match(r"superdense_uniform_d|stim\.Circuit\.generated\('surface_code:rotated_memory_x'|bb(72|90|144)_uniform_d", Path(name).name)
        noise = {number for step in run.packaged(name)[1].flattened() if step.name.startswith(("DEPOLARIZE", "X_ERROR", "Z_ERROR", "M"))
                 for number in step.gate_args_copy()}
        assert noise == {0.001}, name


def test_the_circuits_of_the_tables_are_the_packaged_ones():
    for name, digest in {(row["circuit"], row["circuit_sha256"]) for _, row in ROWS}:
        assert hashlib.sha256(str(run.packaged(name)[1]).encode()).hexdigest()[:16] == digest, name


@pytest.mark.parametrize("call", sorted(CALLS))
def test_a_call_of_the_tables_builds(call):
    if "cuda" in call and "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"]:
        pytest.skip("CUDA build required")
    named = re.search(r"backend='(avx512|avx2|neon)'", call)
    if named and named[1] not in {row["isa"] for row in ldpc.capabilities() if row["runtime_available"]}:
        pytest.skip(f"{named[1]} is unavailable on this CPU")
    circuit = run.packaged(CALLS[call])[1]
    decoder = eval(call, {"ldpc": ldpc, "circuit": circuit})
    assert decoder.batch_decode(circuit.compile_detector_sampler(seed=1).sample(2)).shape == (2, circuit.num_observables)


def decoder_file(path, predict):
    """A decoder file whose function answers with ``predict``, an expression of the shots ``rows`` and of ``decoder``."""
    path.write_text(f"import ldpc, numpy as np\nNAME, VERSION = 'Other', '1'\n\ndef build(circuit):\n    decoder, held = {BP}, np.zeros((20000, 1), int)\n"
                    f"    def decode(rows):\n        held[:len(rows)] = decoder.batch_decode(rows)\n        return {predict}\n    return decode\n")
    return str(path)


SHORT = ["--circuits", "surface", "--quick", "--shots", "2000"]


def test_a_run_keeps_its_rows_and_agrees_with_its_own_table(tmp_path, capsys):
    """One call of the package and one decoder file, which answers in one array of its own, then the same shots again with ``--check``."""
    file, table = decoder_file(tmp_path / "other.py", "held[:len(rows)]"), tmp_path / "rows.csv"
    assert run.main([*SHORT, "--call", BP, "--decoder", file, "--out", str(table)]) == 0
    rows = rows_of(table)
    assert [(row["decoder"], row["version"], row["clock"]) for row in rows] == [
        (BP, ldpc.__version__, "Python call"), ("Other", "1", "Python call")]
    assert len({(row["shots_sha256"], row["failures"], row["circuit_sha256"]) for row in rows}) == 1
    again = ["--check", str(table), "--seconds", "0.1"]
    assert run.main([*again, "--decoder", file]) == 0
    said = capsys.readouterr().out
    assert said.count("the same shots and the same failures") == said.count("times the time of the table") == 2 and "Compared 2 of 2 rows" in said
    table.write_text(table.read_text().replace(f",{rows[0]['failures']},2000,", ",1999,2000,").replace(",Python call,", ",compiled,"))
    assert run.main(again) == 1 and "times the time" not in capsys.readouterr().out


def test_a_circuit_file_of_your_own(tmp_path, capsys):
    circuit = tmp_path / "mine.stim"
    circuit.write_text("R 0 1 2\nX_ERROR(0.1) 0 1 2\nM 0 1 2\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-2] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    wrong = "ldpc.BpDecoder(circuit, max_iterations=-1)"
    assert run.main(["--circuit", str(circuit), "--rounds", "2", "--quick", "--shots", "1000", "--call", BP, "--call", wrong]) == 0
    said = capsys.readouterr().out
    assert "mine.stim, 2 rounds" in said and "max_iterations=-1) is not available" in said
    assert run.main(["--circuit", str(circuit), "--quick", "--shots", "1000", "--call", wrong]) == 1


@pytest.mark.parametrize("lacking", ["DETECTOR", "OBSERVABLE_INCLUDE(0)"])
def test_a_circuit_with_nothing_to_decode_is_refused(lacking, tmp_path, capsys):
    circuit = tmp_path / "mine.stim"
    circuit.write_text("\n".join(line for line in ("R 0", "X_ERROR(0.1) 0", "M 0", "DETECTOR rec[-1]", "OBSERVABLE_INCLUDE(0) rec[-1]")
                                 if not line.startswith(lacking)))
    assert run.main(["--circuit", str(circuit), "--quick", "--call", BP]) == 1
    assert "nothing to decode" in capsys.readouterr().out


def test_the_digest_of_the_shots_holds_their_flips(tmp_path, monkeypatch):
    """Two draws of a detector that never fires and an observable that flips by chance."""
    circuit, table = tmp_path / "mine.stim", tmp_path / "rows.csv"
    circuit.write_text("R 0 1\nX_ERROR(0.1) 1\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n")
    seen = set()
    for seed in (1, 2):
        monkeypatch.setattr(run, "SEED", seed)
        assert run.main(["--circuit", str(circuit), "--quick", "--shots", "1000", "--call", BP, "--out", str(table)]) == 0
        seen.add((row := rows_of(table)[0])["shots_sha256"])
        assert row["seed"] == str(seed)
    assert len(seen) == 2


def test_predictions_of_another_shape_or_value_give_no_row(tmp_path, capsys):
    table, answers = tmp_path / "rows.csv", ("np.zeros((1, 1), np.uint8)", "held[:len(rows) - 1]", "held[:len(rows), 0]",
                                             "held[:len(rows)].repeat(2, 1)", "held[:len(rows)] + 256")
    files = [f"--decoder={decoder_file(tmp_path / f'other{k}.py', answer)}" for k, answer in enumerate(answers)]
    assert run.main([*SHORT, "--call", BP, *files, "--out", str(table)]) == 1
    assert capsys.readouterr().out.count("OtherFlips: expected predictions of 0 and 1") == len(answers)
    assert [row["decoder"] for row in rows_of(table)] == [BP]


def test_a_clock_that_predicts_another_flip_gives_no_row(tmp_path, monkeypatch, capsys):
    clock, table = run.Decoder._timed_from_python, tmp_path / "rows.csv"

    def other(self, *argv):
        seconds, middle, flips = clock(self, *argv)
        flips[len(flips) // 2] ^= 1
        return seconds, middle, flips

    monkeypatch.setattr(run.Decoder, "_timed_from_python", other)
    assert run.main([*SHORT, "--call", BP, "--out", str(table)]) == 1
    assert "OtherFlips" in capsys.readouterr().out and not rows_of(table)


def test_a_program_gives_a_time_for_each_repeat_and_its_predictions(tmp_path, capsys):
    """The COMMAND of a decoder file, as README.md describes it: these programs predict the first detection event of a shot. The
    first one is right; each of the others leaves out a time, gives one that is no time, or writes no predictions."""
    table, files = tmp_path / "rows.csv", []
    for k, (times, calls, stop) in enumerate([
            ("[2.0, 4.0, 3.0][:R]", "5.0, 7.0", ""), ("[1.0] * 2 * R", "1.0, 1.0", ""), ("[1.0] * R", "1.0, 1.0", "if options['--mode'] == 'one': sys.exit()"),
            *((seconds, "1.0, 1.0", "") for seconds in ("[-1.0] * R", "[math.inf] * R", "[1.0] + [math.nan] * (R - 1)", "[True] * R")),
            *(("[1.0] * R", middle, "") for middle in ("-1.0, 1.0", "2.0, 1.0", "1.0, math.nan", "1.0, math.inf", "False, True"))]):
        program, file = tmp_path / f"program{k}.py", tmp_path / f"other{k}.py"
        program.write_text(f"""import json, math, stim, sys
options = dict(zip(sys.argv[1::2], sys.argv[2::2]))
R = int(options["--repeats"])
circuit = stim.Circuit.from_file(options["--circuit"])
shots = stim.read_shot_data_file(path=options["--in"], format="b8", num_detectors=circuit.num_detectors)
print(json.dumps(dict(zip(("seconds", "median_us", "p99_us"), ({times}, {calls})))))
{stop}
stim.write_shot_data_file(data=shots[:, :1], path=options["--out"], format="b8", num_observables=1)
""")
        command = f"'{sys.executable}' \"{program}\""   # as a user writes it: on Windows with backslashes, in quotes of both kinds
        file.write_text(f"COMMAND = {command!r}\n")
        files.append(f"--decoder={file}")
    assert run.main([*SHORT, "--call", BP, *files, "--out", str(table)]) == 0
    said, (one, right) = capsys.readouterr().out, rows_of(table)
    assert [f"other{k}.py is not available" in said for k in range(len(files))] == [False] + [True] * 11
    assert (one["decoder"], one["clock"], right["decoder"], right["clock"]) == (BP, "Python call", "other0", "compiled")
    dets, flips = run.packaged(right["circuit"])[1].compile_detector_sampler(seed=run.SEED).sample(2000, separate_observables=True)
    assert int(right["failures"]) == (dets[:, 0] ^ flips[:, 0]).sum() != flips.sum()
    read = [float(right[f"shot_{name}"]) * int(right["rounds"]) for name in ("us_round", "low", "high", "median")]
    assert read == pytest.approx([3e6 / 200, 2e6 / 200, 4e6 / 200, 5], rel=1e-3)   # 200 single shots a time


def test_intervals_are_compared_before_they_are_rounded(capsys):
    row = dict(circuit_sha256="", decoder="", threads="1", hardware="", rounds="1", clock="", shot_us_round="", shots="1000")
    for failures, meet in ((56, False), (55, True)):
        assert run.check(row | dict(failures="30", shots_sha256="a"), [row | dict(failures=str(failures), shots_sha256="b")])[1] == meet


@pytest.mark.parametrize("other, said", [({"hardware": "Other"}, "one processor and one card"), ({"batch_threads": "4"}, "batches on 4 cores")])
def test_a_figure_of_two_processors_or_of_other_cores_than_it_names_is_refused(other, said, tmp_path):
    table, rows = tmp_path / "rows.csv", rows_of(BENCHMARKS / "data/results.csv")
    run.keep(table, [*rows, next(row for row in rows if row["batch_threads"]) | other])
    done = subprocess.run([sys.executable, BENCHMARKS / "plot.py", table, tmp_path / "times.svg"], capture_output=True, text=True)
    assert done.returncode == 1 and said in done.stderr and not (tmp_path / "times.svg").exists()


def test_the_figure_and_the_tables_of_the_page_are_those_of_the_table(tmp_path):
    figure, page, docs = tmp_path / "times.svg", tmp_path / "benchmarks.md", BENCHMARKS.parent / "docs"
    text = (docs / "benchmarks.md").read_text(encoding="utf-8")
    page.write_text(re.sub(r"(?s)(<!-- results.csv -->).*(<!-- end -->)", r"\1\n\2", text), encoding="utf-8")
    subprocess.run([sys.executable, BENCHMARKS / "plot.py", BENCHMARKS / "data/results.csv", figure, page], check=True)
    assert figure.read_text() == (docs / "figures/benchmarks.svg").read_text()
    assert page.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("script", [
    pytest.param("osd_lsd.py", marks=pytest.mark.slow), pytest.param("simd.py", marks=pytest.mark.slow), "mod2.py"])
def test_a_small_benchmark_prints_its_table(script, monkeypatch, capsys, builds):
    few = [] if script == "mod2.py" else ["--circuits", "superdense", "--shots", "1000", "--builds", str(builds)]
    monkeypatch.setattr(sys, "argv", [script, "--quick", *few])
    try:
        runpy.run_path(str(BENCHMARKS / "mini" / script), run_name="__main__")
    except SystemExit as done:
        assert done.code == 0
    said = capsys.readouterr().out
    assert "not available" not in said and re.search(r"rank, ms.*\nBB72, X checks" if script == "mod2.py" else r"failures / shots.*\nldpc\.", said)


def test_choices_that_leave_no_decoder_are_refused(capsys):
    lacking = next(isa for isa in ("neon", "avx2") if isa not in {row["isa"] for row in ldpc.capabilities() if row["runtime_available"]})
    for choices in (["--backend", lacking], ["--decoders", "bp", "--methods", "sector_passing", "--schedules", "single_scan_flooding"]):
        with pytest.raises(SystemExit) as refusal:
            run.main(["--quick", *choices])
        assert refusal.value.code == 2 and "these choices leave no decoder" in capsys.readouterr().err
    with pytest.raises(SystemExit) as refusal:
        run.main(["--circuits", "bb", "--distances", "5"])
    assert refusal.value.code == 2 and "no circuit has these distances" in capsys.readouterr().err


@pytest.mark.parametrize("call", ["ldpc.Vibe(circuit, precision='f64')", "ldpc.BpLsdDecoder(circuit, method='sector_passing', precision='f64')",
                                  "ldpc.BpDecoder(circuit, _check_syndrome=False)", "ldpc.BpDecoder(circuit, _syndrome_check_interval=3)",
                                  "ldpc.BpDecoder(circuit, check_update='ProductSum', _product_sum_normalization=0.8)",
                                  "ldpc.Vibe(circuit, _layered_colouring='WeightAscending')",
                                  "(lambda d: (d.update_channel_probs(0.2), d)[1])(ldpc.BpDecoder(circuit))"])
def test_an_option_that_the_program_does_not_hold_leaves_the_clock_to_python(call, tmp_path):
    assert run.Decoder(call, run.packaged(run.FAMILIES["surface"][3])[1], tmp_path, tmp_path).command is None


def test_every_named_choice_builds_and_is_written_for_the_program(capsys):
    circuit = run.packaged(run.FAMILIES["surface"][3])[1]
    sector = run.SectorModel.from_circuit(circuit).sector_problem()
    calls = run.named(list(run.DECODERS), list(run.SCHEDULES), list(run.METHODS), ["auto", "scalar"])
    assert "no single_scan_flooding" in capsys.readouterr().out and len(calls) == 2 * (1 + 3 * (4 + 3 + 4))
    if not cuda_unavailable():
        calls += run.named(list(run.DECODERS), ["horizontal", "vertical"], list(run.METHODS), ["cuda"])
    for call in calls:
        decoder = eval(call, {"ldpc": ldpc, "circuit": circuit, "sector": sector})
        assert run.exported(decoder, sector if "sector." in call else circuit), call


def test_the_program_gets_the_probabilities_that_an_update_left():
    circuit = run.packaged(run.FAMILIES["surface"][3])[1]
    decoder = ldpc.Vibe(circuit)
    decoder.update_llrs(3.0)
    held = json.loads(run.exported(decoder, circuit))
    assert held["probabilities"] == pytest.approx([1 / (1 + math.exp(3))] * len(decoder.model.parents))


def test_a_circuit_without_an_exact_model_is_written_for_the_program():
    pairs = ", ".join(["0.001"] * 14 + ["0.02"])
    circuit = stim.Circuit(f"R 0 1\nPAULI_CHANNEL_2({pairs}) 0 1\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    with pytest.raises(ValueError, match="approximate_disjoint_errors"):
        circuit.detector_error_model()
    assert run.exported(ldpc.BpDecoder(circuit), circuit)


@pytest.mark.slow
def test_the_program_that_holds_the_clock_predicts_what_the_package_does(tmp_path, builds):
    """Every call of the list has its rows on every circuit, so ldpc-decode predicts the flips of the Python call."""
    table = tmp_path / "rows.csv"
    calls = [*run.named(list(run.DECODERS), list(run.SCHEDULES), list(run.METHODS)), *run.named(backends=["scalar"]),
             "ldpc.BpDecoder(circuit, layers=[[i] for i in reversed(range(circuit.num_detectors))])",
             "ldpc.BpLsdDecoder(circuit, layers=[[i] for i in reversed(range(circuit.num_detectors))])",
             "ldpc.BpDecoder(circuit, schedule='SerialVerticalBitwise', layered=True)",
             "ldpc.BpOsdDecoder(circuit, max_iterations=1, osd_method='OSD_CS', osd_order=5)",
             "ldpc.BpLsdDecoder(circuit, max_iterations=1, lsd_method='LSD_E', lsd_order=5, refinement=32)"]
    assert run.main(["--quick", "--shots", "2000", "--out", str(table), "--builds", str(builds), *[f"--call={call}" for call in calls]]) == 0
    rows = rows_of(table)
    circuits = [run.packaged(run.FAMILIES[family][d])[0] for family, d in (("superdense", 3), ("surface", 3), ("bb", 6))]
    expected = {(name, call, 1) for name in circuits for call in calls}
    expected |= {(name, call, min(8, len(run.cores()))) for name, call, _ in expected if call.startswith("ldpc.Vibe(")}
    assert {(row["circuit"], row["decoder"], int(row["threads"])) for row in rows} == expected
    assert {row["clock"] for row in rows} == {"compiled"}


@pytest.mark.slow
def test_ldpc_decode_predicts_what_ldpc_predict_does(tmp_path, builds, monkeypatch):
    """From files, from a pipe and one shot at a time. A mistake ends with one sentence and exit code 2, and an output file
    that was there before stays as it was."""
    program = run.native(False, builds)
    monkeypatch.chdir(tmp_path)

    def python(*words):
        monkeypatch.setattr(sys, "argv", ["ldpc", *words])
        command.main()

    def decode(*words, shots=None):
        done = subprocess.run([program, *words], input=shots, capture_output=True, timeout=300)
        return done.returncode, done.stdout, done.stderr.decode().replace("\r\n", "\n")

    superdense, bb = (run.packaged(run.FAMILIES[family][d])[1] for family, d in (("superdense", 5), ("bb", 6)))
    for problem, words in ((superdense, ()), (bb, ()), (both_sides_dem(4e-3, distance=5), ("--ensemble_size", "5")),
                           (superdense, ("--decoder", "bp_lsd", "--method", "full", "--repair_memory", "100000000"))):
        circuit = isinstance(problem, stim.Circuit)
        dets, flips = problem.compile_detector_sampler(seed=3).sample(3000, separate_observables=True) if circuit else problem.compile_sampler(seed=3).sample(3000)[:2]
        problem.to_file("problem")
        given = ("--circuit" if circuit else "--dem", "problem", *words)
        python("export", *given, "--out", "decoder.json")
        stim.write_shot_data_file(data=flips, path="flips.01", format="01", num_observables=flips.shape[1])
        for form, named in (("01", ()), ("b8", ("--in_format", "b8", "--out_format", "b8"))):  # a pipe is 01 if it is not named
            stim.write_shot_data_file(data=dets, path=f"shots.{form}", format=form, num_detectors=dets.shape[1])
            stim.write_shot_data_file(data=np.hstack([dets, flips]), path=f"both.{form}", format=form, num_detectors=dets.shape[1] + flips.shape[1])
            python("predict", *given, "--in", f"shots.{form}", "--out", f"want.{form}")
            want = Path(f"want.{form}").read_bytes()
            wrong = (stim.read_shot_data_file(path=f"want.{form}", format=form, num_observables=flips.shape[1]) != flips).any(axis=1).sum()
            assert decode("decoder.json", "--in", f"shots.{form}", "--obs_in", "flips.01")[1].decode() == f"{wrong} / 3000\n"
            for name, option, counted in (("shots", (), ""), ("both", ("--in_includes_appended_observables",), f"{wrong} mistakes, ")):
                code, out, said = decode("decoder.json", "--in", f"{name}.{form}", *option, "--out", f"got.{form}")
                assert (code, out, Path(f"got.{form}").read_bytes()) == (0, b"", want) and said.startswith(f"3000 shots, {counted}")
                shots = Path(f"{name}.{form}").read_bytes()
                code, out, said = decode("decoder.json", "--one_by_one", "--num_threads", "1", *option, *named, shots=shots)
                assert (code, out) == (0, want) and said.startswith(f"ready\n3000 shots, {counted}median ")

    Path("pair.dem").write_text("error(0.1) D0 D1 L0\n")
    Path("pair.01").write_text("10\n11\n")  # no fault explains the first shot, and the batch still ends
    for name in ("bp_osd", "bp_lsd"):
        python("export", "--dem", "pair.dem", "--decoder", name, "--out", "pair.json")
        python("predict", "--dem", "pair.dem", "--decoder", name, "--in", "pair.01", "--out", "want.01")
        assert decode("pair.json", "--in", "pair.01", "--out_format", "01")[1] == Path("want.01").read_bytes()

    shots, decoder = Path("shots.b8").read_bytes(), Path("decoder.json").read_text()
    Path("cut.b8").write_bytes(shots[:-1])
    Path("none.b8").write_bytes(b"")
    Path("cut.01").write_text(Path("shots.01").read_text()[:-2])
    Path("cut.json").write_text(decoder[:len(decoder) // 2])
    Path("newer.json").write_text(decoder.replace('"refinement"', '"added": 1, "refinement"'))
    Path("many.01").write_text(Path("flips.01").read_text() + "0\n")
    Path("old.b8").write_bytes(b"old")
    for words, sentence in ((("decoder.json", "--in", "cut.b8"), "ends within a shot"), (("decoder.json", "--in", "none.b8"), "no shots"),
                            (("decoder.json", "--in", "cut.01"), "digits 0 or 1"), (("decoder.json", "--in", "missing.b8"), "missing.b8"),
                            (("cut.json", "--in", "shots.b8"), "ends too early"), (("newer.json", "--in", "shots.b8"), "does not know the option added"),
                            (("decoder.json", "--in", "shots.b8", "--window", "4"), "unknown option --window"),
                            (("decoder.json", "--in", "shots.b8", "--num_threads", "two"), "a whole number from 0"),
                            (("decoder.json", "--in", "shots.b8", "--obs_in", "many.01"), "holds more shots than shots.b8"),
                            (("decoder.json", "--in", "both.b8", "--in_includes_appended_observables", "--obs_in", "flips.01"), "so omit one")):
        code, out, said = decode(*words, "--out", "old.b8")
        assert (code, out) == (2, b"") and sentence in said and said.count("\n") == 1 and Path("old.b8").read_bytes() == b"old", said
