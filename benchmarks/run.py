#!/usr/bin/env python3
"""The benchmark of ldpc: the time of one shot, the speed of a batch and the failures of its decoders.

    python benchmarks/run.py --quick                                    # the smallest circuits, a minute or two
    python benchmarks/run.py                                            # the table of data/results.csv
    python benchmarks/run.py --circuits superdense --distances 13 15    # one family, other distances
    python benchmarks/run.py --circuit my_code.stim --rounds 8          # any circuit, the same decoders
    python benchmarks/run.py --decoders bp_lsd --methods uncorrelated   # decoders by name
    python benchmarks/run.py --call "ldpc.Vibe(circuit, refinement=0)"  # any other call, on the same shots
    python benchmarks/run.py --decoder my_decoder.py                    # your decoder beside them
    python benchmarks/run.py --out mine.csv                             # keep the rows, in the format of data/
    python benchmarks/run.py --check benchmarks/data/results.csv        # does this machine give the rows of a table?

The circuits have uniform noise at p = 0.001. The decoders of a circuit decode the same shots, drawn by Stim with a fixed
seed, and the failures are the shots with a wrong logical flip. The C++ program ldpc-decode holds the clock (cli/, built
with CMake at the first run). It warms the decoder on shots that are not timed, then times single shots one after another,
or batches. A batch is one call on all shots of the row. A row stands only if the program predicts what the Python call
predicts. A call that the program does not know is timed from Python, and its row says so.

One shot is timed on one thread, for Vibe also on eight. A batch runs on every core this process may use, or on the whole
card. Leave the machine alone until the run ends: other work spoils the times.
"""
from __future__ import annotations

import argparse
import csv
import functools
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import stim

import ldpc
from ldpc._decoders.export import exported
from ldpc._recommend.stats import clopper_pearson
from ldpc.sector import SectorModel

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {   # distance, which is also the number of rounds: file in stim_circuits/
    "superdense": {d: f"superdense_uniform/superdense_uniform_d{d}_p1e-3.stim" for d in range(3, 22, 2)},
    "surface": {d: "stim.Circuit.generated('surface_code:rotated_memory_x', distance={d}, rounds={d}, after_clifford_depolarization="
                   "0.001, before_round_data_depolarization=0.001, before_measure_flip_probability=0.001, "
                   "after_reset_flip_probability=0.001)".replace("{d}", str(d)) for d in range(3, 22, 2)},
    "bb": {6: "bb_uniform/bb72_uniform_d6_p1e-3_xz.stim", 10: "bb_uniform/bb90_uniform_d10_p1e-3_xz.stim",
           12: "bb_uniform/bb144_uniform_d12_p1e-3_xz.stim"},
}
DISTANCES = {"superdense": (5, 7, 9, 11), "surface": (5, 7, 9), "bb": (6, 10, 12)}   # of a run without --distances
DECODERS = {"bp_osd": "BpOsdDecoder", "bp_lsd": "BpLsdDecoder", "bp": "BpDecoder", "vibe": "Vibe"}
SCHEDULES = {"horizontal": "", "vertical": ", schedule='SerialVerticalBitwise'", "flooding": ", schedule='Flooding'",
             "single_scan_flooding": ", schedule='SingleScanFlooding'"}
METHODS = {"whole_matrix": "circuit", "sector_passing": "circuit, method='sector_passing'",   # uncorrelated: one sector, docs/sector_passing.md
           "uncorrelated": "sector.check_matrix, channel_probs=sector.channel_probs, logical_observables=sector.logical_observables"}
BACKENDS = ("auto", "cuda", "avx512", "avx2", "neon", "scalar")
COLUMNS = ("circuit", "circuit_sha256", "rounds", "decoder", "version", "threads", "clock", "shot_us_round", "shot_low",
           "shot_high", "shot_median", "shot_p99", "batch_threads", "batch_rounds_s", "batch_low", "batch_high", "failures", "shots", "rate_low",
           "rate_high", "seed", "shots_sha256", "hardware")
SEED = 20261223


def named(decoders: list | None = None, schedules: list | None = None, methods: list | None = None, backends: list | None = None) -> list[str]:
    """The calls of ldpc that the named choices stand for."""
    here = {row["isa"] for row in ldpc.capabilities() if row["runtime_available"]} | {"auto", "cuda", "scalar"}
    calls, left_out = [], []
    for decoder, method, schedule, backend in itertools.product(decoders or ("bp_osd", "bp_lsd", "vibe"), methods or ("whole_matrix", "sector_passing"),
                                                                schedules or ("horizontal",), backends or ("auto",)):
        end = ")" if backend == "auto" else f", backend={backend!r})"
        if backend not in here:
            left_out.append(f"this processor has no {backend}")
        elif decoder == "vibe":
            calls.append(f"ldpc.Vibe(circuit{end}")
        elif (method, schedule) == ("sector_passing", "single_scan_flooding"):
            left_out.append("sector passing has no single_scan_flooding")
        else:
            limit = ", max_iterations=20" if (method, schedule) == ("sector_passing", "flooding") else ""   # flooding has no default there
            calls.append(f"ldpc.{DECODERS[decoder]}({METHODS[method]}{SCHEDULES[schedule]}{limit}{end}")
    for reason in dict.fromkeys(left_out):
        print(f"Left out: {reason}.")
    return list(dict.fromkeys(calls))


CALLS = (*named(), "ldpc.Vibe(circuit, backend='cuda')")


# ---- this machine ------------------------------------------------------------------------------------------------------
def cores() -> list[int]:
    """One CPU for each physical core this process may use."""
    try:
        first = {}
        for cpu in sorted(os.sched_getaffinity(0)):
            first.setdefault(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text(), cpu)
        return list(first.values())
    except (AttributeError, OSError):
        return list(range(os.cpu_count() or 1))


def hardware(cuda: bool) -> str:
    """The name of the processor, or of the card: all names on a machine with cards of several models."""
    tool = ["sysctl", "machdep.cpu.brand_string"] if sys.platform == "darwin" else ["lscpu"]
    tool = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"] if cuda else tool
    said = run(*tool) if shutil.which(tool[0]) else ""
    if cuda:
        return " or ".join(dict.fromkeys(said.strip().splitlines())) or "NVIDIA GPU"
    named = re.search(r"^\s*(?:Model name|machdep\S*):\s*(\S.*[a-z].*)$", said, re.M)
    return re.sub(r" \d+-Core Processor$", "", named[1].strip()) if named else platform.machine()


def run(*argv: object) -> str:
    done = subprocess.run([str(x) for x in argv], capture_output=True, text=True)
    if done.returncode:
        raise ValueError(f"{Path(argv[0]).name} failed: {(done.stderr or done.stdout).strip()[-1500:]}")
    return done.stdout


@functools.cache
def native(cuda: bool, builds: Path) -> Path:
    """The program ldpc-decode, brought up to date by CMake."""
    folder = builds.resolve() / ("cuda" if cuda else "cpu")
    program = folder / ("ldpc-decode.exe" if os.name == "nt" else "ldpc-decode")
    if not program.exists():
        print(f"Building {program} once: this takes minutes.", flush=True)
    run("cmake", "-S", ROOT, "-B", folder, "-DCMAKE_BUILD_TYPE=Release", "-DLDPC_BUILD_CLI=ON", f"-DLDPC_ENABLE_CUDA={'ON' if cuda else 'OFF'}")
    run("cmake", "--build", folder, "-j", len(cores()), "--target", "ldpc-decode")
    return program


# ---- circuits and decoders ----------------------------------------------------------------------------------------------
class OtherFlips(ValueError):
    """The predictions are not one row of flips for each shot, or the program that holds the clock gives others than the Python call."""


def checked(predicted: object, shots: int, flips: int) -> np.ndarray:
    """A copy of the predictions, one byte a flip, if they are a 0 or a 1 for every shot and observable."""
    predicted = np.asarray(predicted)
    if predicted.shape != (shots, flips) or not ((predicted == 0) | (predicted == 1)).all():
        raise OtherFlips(f"expected predictions of 0 and 1 in the shape ({shots}, {flips}), got the shape {predicted.shape}")
    return predicted.astype(np.uint8)


def packaged(name: str) -> tuple[str, stim.Circuit]:
    """A circuit by its name in the table: a file of stim_circuits/ or a call of Stim's generator."""
    for path in (ROOT / "stim_circuits").rglob("*.stim"):
        if path.name == Path(name).name:
            return path.name, stim.Circuit.from_file(path)
    if not re.fullmatch(r"stim\.Circuit\.generated\([^()]*\)", name):
        raise ValueError("no circuit of this name; give its file with --circuit")
    return name, eval(name)


class Decoder:
    """A call of ldpc or a decoder file, ready for one circuit.

    ``decode`` takes the shots, one byte a detector, and returns the predicted flips; ``command`` is a program that decodes
    files of shots and holds its own clock. Either may be missing, not both.
    """

    def __init__(self, given: str, circuit: stim.Circuit, folder: Path, builds: Path):
        team, self.folder, self.flips, self.reads = len(cores()), folder, circuit.num_observables, None
        if not given.endswith(".py"):
            self.name, self.version = given, ldpc.__version__
            names, sector = {"ldpc": ldpc, "np": np, "circuit": circuit}, None
            if re.search(r"\bsector\.", given):   # as in docs/sector_passing.md: the decoder reads the detectors of this sector
                names["sector"] = sector = SectorModel.from_circuit(circuit).sector_problem()
                self.reads = sector.detectors
            decoder = eval(given, names)
            self.cuda = bool(re.search(r"backend\s*=\s*['\"]cuda", given))
            self.batch_threads = 1 if self.cuda else team
            self.shot_threads = (1, min(8, team)) if given.startswith("ldpc.Vibe(") and not self.cuda else (1,)
            self.decode = lambda dets, threads: decoder.batch_decode(dets, **({} if self.cuda else {"num_threads": threads}))
            self.command, self.native = None, True
            if ".update_" in given and not hasattr(decoder, "model"):   # it does not say which probabilities the update left
                return
            try:
                (folder / "decoder.json").write_text(exported(decoder, sector or circuit))
            except ValueError:   # ldpc-decode does not have this decoder
                return
            self.command = [native(self.cuda, builds), folder / "decoder.json"]
            return
        held = runpy.run_path(given)
        self.name, self.version, self.cuda = held.get("NAME", Path(given).stem), held.get("VERSION", ""), False
        self.batch_threads, self.shot_threads = held.get("THREADS", 1), (1,)
        self.command, self.native = None, False
        if "COMMAND" in held:   # split by the shell's rules, but a backslash of a Windows path is a backslash
            words = shlex.shlex(held["COMMAND"], posix=True)
            words.whitespace_split, words.commenters = True, ""
            words.escape = "" if os.name == "nt" else words.escape
            self.command = list(words)
        built = held["build"](circuit) if "build" in held else None
        self.decode = built and (lambda dets, threads: built(dets))

    def timed(self, one: bool, dets: np.ndarray, warm: np.ndarray, threads: int, repeats: int = 1) -> tuple[list, tuple, np.ndarray]:
        """Decode ``dets`` ``repeats`` times, one shot a call or in one call, after ``warm``: the seconds of each time, the
        median call and the 99th percentile in µs, and the predictions."""
        if not self.command:
            return self._timed_from_python(one, dets, warm, threads, repeats)
        names = [self.folder / name for name in ("in.b8", "warm.b8", "out.b8")]
        names[2].unlink(missing_ok=True)   # the answer of an earlier call
        for path, rows in zip(names, (dets, warm)):
            stim.write_shot_data_file(data=rows.view(np.bool_), path=path, format="b8", num_detectors=rows.shape[1])
        options = ["--circuit", self.folder / "circuit.stim", "--mode", "one" if one else "batch", "--warm", names[1], "--threads", threads]
        if self.native:   # it draws the shots of the warm-up itself
            options = ["--warm_up", len(warm), "--num_threads", threads, *(["--one_by_one"] if one else [])]
        said = json.loads(run(*self.command, *options, "--in", names[0], "--out", names[2], "--repeats", repeats).splitlines()[-1])
        times, middle = said["seconds"], (said["median_us"], said["p99_us"])
        numbers = all(type(t) in (int, float) for t in (*times, *middle))   # true and false are none
        if not numbers or len(times) != repeats or not all(0 < t < math.inf for t in times) or not 0 <= middle[0] <= middle[1] < math.inf:
            raise ValueError(f"the program printed {times} for the times of {repeats} repeats and {middle} for their percentiles")
        flips = stim.read_shot_data_file(path=names[2], format="b8", num_observables=self.flips)
        return times, middle, flips

    def _timed_from_python(self, one: bool, dets: np.ndarray, warm: np.ndarray, threads: int, repeats: int):
        def once(rows: np.ndarray) -> tuple[list, list]:
            calls, out = [], []
            for part in np.split(rows, len(rows)) if one else [rows]:
                begin = time.perf_counter()
                predicted = self.decode(part, threads)
                calls.append(time.perf_counter() - begin)
                out.append(np.array(predicted))   # a copy: the decoder may write its next answer into the same array
            return calls, out

        begin = time.perf_counter()
        while time.perf_counter() - begin < 0.5:
            once(warm)
        times = []
        for _ in range(repeats):
            calls, out = once(dets)
            times.append(calls)
        return [sum(calls) for calls in times], tuple(np.percentile(times, (50, 99)) * 1e6), np.concatenate(out)


# ---- a row -------------------------------------------------------------------------------------------------------------
def on(team: list[int], timed, *argv) -> tuple:
    """Call ``timed`` with this process, and the program that it starts, on the CPUs of ``team``."""
    if not hasattr(os, "sched_setaffinity"):
        return timed(*argv)
    held = os.sched_getaffinity(0)
    os.sched_setaffinity(0, team)
    try:
        return timed(*argv)
    finally:
        os.sched_setaffinity(0, held)


def decoder_rows(given: str, circuit: stim.Circuit, shots: tuple, folder: Path, rounds: int, a: argparse.Namespace) -> list[dict]:
    """Count the failures of one decoder, then time it: one row for each number of threads of a single shot."""
    (dets, flips, warm), team = shots, cores()
    decoder = Decoder(given, circuit, folder, a.builds)
    if decoder.reads is not None:
        dets, warm = (np.take(held, decoder.reads, axis=1) for held in (dets, warm))
    width, count = circuit.num_observables, len(dets)
    predicted = decoder.decode(dets, len(team)) if decoder.decode else on(team, decoder.timed, False, dets, warm, decoder.batch_threads)[2]
    predicted = checked(predicted, count, width)
    if decoder.command:   # the program takes the whole card
        decoder.decode = None
        gc.collect()

    def timed(one: bool, rows: np.ndarray, warm: np.ndarray, threads: int, repeats: int) -> tuple[np.ndarray, tuple]:
        took, middle, out = on(team if not one or decoder.cuda else team[:threads], decoder.timed, one, rows, warm, threads, repeats)
        if (checked(out, len(rows), width) != predicted[:len(rows)]).any():
            raise OtherFlips("the program that holds the clock predicts other flips than the Python call: install ldpc from this checkout")
        return np.reshape(took, (-1, repeats // 3 or 1)).sum(axis=1) if repeats > 1 else np.array(took), middle

    rate = clopper_pearson(failures := int((predicted != flips).any(axis=1).sum()), count)
    batch = timed(False, dets, warm, decoder.batch_threads, 1)[0].sum()
    repeats = 3 * math.ceil(a.seconds / 3 / batch)
    speeds = count * rounds * (repeats // 3) / timed(False, dets, warm, decoder.batch_threads, repeats)[0]
    rows = []
    for threads in dict.fromkeys(decoder.shot_threads):
        single = timed(True, dets[:100], warm[:100], threads, 1)[0].sum() / 100
        calls = int(min(count, max(200, a.seconds / 5 / single)))
        took, middle = timed(True, dets[:calls], warm[:1000], threads, 3)
        times = [took.mean() / calls * 1e6, took.min() / calls * 1e6, took.max() / calls * 1e6, *middle]
        row = dict(decoder=decoder.name, version=decoder.version, threads=threads, clock="compiled" if decoder.command else "Python call",
                   hardware=hardware(decoder.cuda))
        row.update(zip(("shot_us_round", "shot_low", "shot_high", "shot_median", "shot_p99"), (f"{t / rounds:.4g}" for t in times)))
        if calls < 1000:   # too few for a 99th percentile
            row["shot_p99"] = ""
        if not rows:   # the batch and the failures stand once, in the row of one thread
            row.update(batch_threads="" if decoder.cuda else decoder.batch_threads, failures=failures, shots=count, rate_low=f"{rate[0]:.3g}",
                       rate_high=f"{rate[1]:.3g}")
            row.update(zip(("batch_rounds_s", "batch_low", "batch_high"),
                           (f"{float(f'{x:.4g}'):.0f}" for x in (3 / (1 / speeds).sum(), speeds.min(), speeds.max()))))
        rows.append(row)
    return rows


# ---- tables ------------------------------------------------------------------------------------------------------------
KEY = ("circuit_sha256", "decoder", "threads", "hardware")


def table(rows: list[dict]) -> str:
    lines = [("decoder", "threads", "one shot, µs per round", "batch, rounds/s", "failures / shots", "95 % interval of the rate")]
    for row in rows:
        batch = ("", "", "") if not row.get("shots") else (
            f"{int(row['batch_rounds_s']):,}", f"{int(row['failures']):,} / {int(row['shots']):,}", f"{row['rate_low']} to {row['rate_high']}")
        lines.append((row["decoder"], str(row["threads"]), row["shot_us_round"] + ("" if row["clock"] == "compiled" else " (Python call)"), *batch))
    return columns(lines)


def columns(lines: list[tuple]) -> str:
    width = [max(map(len, column)) for column in zip(*lines)]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(line, width)).rstrip() for line in lines)


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def keep(path: Path, rows: list[dict]) -> None:
    """Write the rows into a CSV file; a row of the same circuit, decoder, threads and hardware is replaced, the others stay."""
    key = lambda row: tuple(str(row[name]) for name in KEY)  # noqa: E731
    held = {key(row): row for row in [*(read(path) if path.exists() else ()), *rows]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(held.values())


def check(row: dict, held: list[dict]) -> tuple[list[dict], bool]:
    """Compare a row with those of a table: the same failures on the same shots, else intervals that meet. Returns the rows of the
    table that could be compared, and whether they agree."""
    compared, agree = [], True
    for h in [h for h in held if all(str(row[name]) == h[name] for name in KEY[:3])]:
        text = []
        if row.get("shots") and h["shots"]:
            if row["shots_sha256"] == h["shots_sha256"]:
                same = str(row["failures"]) == h["failures"]
                text.append("the same shots and " + ("the same failures" if same else f"{row['failures']} FAILURES AGAINST {h['failures']}"))
            else:
                (low, high), (h_low, h_high) = (clopper_pearson(int(r["failures"]), int(r["shots"])) for r in (row, h))
                same = low <= h_high and h_low <= high
                text.append("other shots, intervals that " + ("meet" if same else "DO NOT MEET"))
            agree &= same
        if h["shot_us_round"] and all(str(row[name]) == h[name] for name in ("hardware", "rounds", "clock")):
            text.append(f"one shot {float(row['shot_us_round']) / float(h['shot_us_round']):.2f} times the time of the table")
        if text:
            compared.append(h)
            print(f"  {row['decoder']}, {row['threads']} thread(s): {'; '.join(text)}")
    return compared, agree


# ---- the command line -------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--circuits", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    ap.add_argument("--distances", type=int, nargs="+", help="code distances: superdense and surface 3 to 21, bb 6, 10 and 12")
    ap.add_argument("--circuit", type=Path, nargs="+", metavar="FILE", help="Stim circuit files, in place of the packaged ones")
    ap.add_argument("--rounds", type=int, default=1, help="the rounds of each FILE (default: 1, which gives times for a shot)")
    ap.add_argument("--decoders", nargs="+", choices=DECODERS, help="the decoders by name (default: those of data/results.csv)")
    ap.add_argument("--schedules", nargs="+", choices=SCHEDULES, help="the schedules of the BP decoders (default: horizontal)")
    ap.add_argument("--methods", nargs="+", choices=METHODS, help="how the BP decoders use the sectors (default: the first two)")
    ap.add_argument("--backend", nargs="+", choices=BACKENDS, help="CUDA, or the widest instruction set to use (default: auto)")
    ap.add_argument("--call", action="append", default=[], metavar="TEXT", help="a call of a decoder, in place of the list (repeatable)")
    ap.add_argument("--decoder", action="append", default=[], metavar="FILE", help="a decoder file (README), beside the list (repeatable)")
    ap.add_argument("--shots", type=int, help="shots of each row (default: 64 MiB of detectors, one byte each; with --check those of the table)")
    ap.add_argument("--seconds", type=float, default=5.0, help="the least time of a row's batches (default: 5)")
    ap.add_argument("--quick", action="store_true", help="the smallest circuit of each family, few shots, short times")
    ap.add_argument("--out", type=Path, metavar="FILE", help="write the rows to this CSV file; its other rows stay")
    ap.add_argument("--check", type=Path, metavar="FILE", help="run the circuits, shots and calls of this CSV file, which is code, and compare")
    ap.add_argument("--builds", type=Path, default=ROOT / "build-runner", metavar="FOLDER", help="where CMake builds the C++ program")
    a = ap.parse_args(argv)
    if a.quick:
        a.distances, a.seconds, a.shots = (3, 6), 0.2, a.shots or 20_000
    held = [row for row in read(a.check) if not a.distances or int(row["rounds"]) in a.distances] if a.check else []
    if a.circuit:
        draws = {(path, a.rounds, a.shots, SEED): [] for path in a.circuit}
    elif a.check:
        draws, call = {}, lambda row: (row["circuit"], row["decoder"], row["hardware"])
        counted = {call(row): row for row in held if row["shots"]}
        for row in held:   # a row of times alone has the shots of its call's first row; a row of several seeds is not drawn again
            shots, seed = (counted.get(call(row), row)[name] for name in ("shots", "seed"))
            draw = (a.shots or int(shots), int(seed)) if shots and seed.isdigit() else (a.shots, SEED)
            draws.setdefault((row["circuit"], int(row["rounds"]), *draw), []).append(row["decoder"])
    else:
        draws = {(name, d, a.shots, SEED): [] for family in a.circuits for d, name in FAMILIES[family].items() if d in (a.distances or DISTANCES[family])}
    if not draws:
        ap.error("no circuit has these distances")
    print(f"ldpc {ldpc.__version__}, {hardware(False)}, a batch on {(n := len(cores()))} core{'s' * (n > 1)}.", flush=True)
    choices = (a.decoders, a.schedules, a.methods, a.backend)
    chosen = a.call + (named(*choices) if any(choices) else [])
    if any(choices) and not chosen:
        ap.error("these choices leave no decoder")
    agree, kept, compared = True, False, []
    for (given, rounds, count, seed), listed in draws.items():
        try:
            name, circuit = (given.name, stim.Circuit.from_file(given)) if isinstance(given, Path) else packaged(given)
            if not circuit.num_detectors or not circuit.num_observables:
                raise ValueError("the circuit has no detectors or no observables, so there is nothing to decode")
        except ValueError as error:
            print(f"\n{given}: {error}")
            continue
        print(f"\n{name}, {'times for a shot' if rounds == 1 else f'{rounds} rounds'}", flush=True)
        digest, count = hashlib.sha256(str(circuit).encode()).hexdigest()[:16], count or max(1000, 2**26 // circuit.num_detectors // 1000 * 1000)
        dets, flips = circuit.compile_detector_sampler(seed=seed).sample(count, separate_observables=True)
        warm = circuit.compile_detector_sampler(seed=seed + 1).sample(count)
        drawn = hashlib.sha256(np.packbits(np.hstack((dets, flips)), axis=1, bitorder="little")).hexdigest()[:16]
        shots, rows = (dets.view(np.uint8), flips, warm.view(np.uint8)), []
        if a.check and not listed:
            listed = [row["decoder"] for row in held if row["circuit_sha256"] == digest]
        calls = [call for call in listed if call.startswith("ldpc.")] if a.check else CALLS
        for call in (*dict.fromkeys(chosen or calls), *a.decoder):
            with tempfile.TemporaryDirectory(prefix="ldpc-shots-") as folder:
                circuit.to_file(Path(folder) / "circuit.stim")
                try:
                    rows += decoder_rows(call, circuit, shots, Path(folder), rounds, a)
                except Exception as error:   # a decoder that does not run leaves the rows of the others
                    print(f"{call} is not available: {type(error).__name__}: {(str(error).strip().splitlines() or [''])[-1]}")
                    agree &= not isinstance(error, OtherFlips)
        for row in rows:
            row.update(circuit=name, circuit_sha256=digest, rounds=rounds, seed=seed, shots_sha256=drawn)
        print(table(rows), flush=True)
        for row in rows:
            seen, same = check(row, held)
            agree, kept, compared = agree and same, True, compared + seen
        if a.out:
            keep(a.out, rows)
    if a.check:
        missed = [f"{row['decoder']}, {row['threads']} thread(s), on {row['circuit']}" for row in held if row not in compared]
        print(f"\nCompared {len(held) - len(missed)} of {len(held)} rows.", *(["Not compared:", *dict.fromkeys(missed)] if missed else []), sep="\n  ")
    return 0 if agree and (compared if a.check else kept) else 1


if __name__ == "__main__":
    sys.exit(main())
