"""The ``ldpc`` command predicts the logical flips of recorded shots, counts wrong predictions or writes a decoder for the
C++ program ``ldpc-decode``.

``python -m ldpc`` is the same program. A b8 file is passed directly to ``batch_decode(..., bit_packed=True)`` in parts,
and Stim reads the other formats. Standard output receives only the result. Messages go to standard error.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import errno
import locale
import os
import shutil
import sys
import tempfile
import time
import warnings
from typing import Any

import numpy as np

from . import BpDecoder, BpLsdDecoder, BpOsdDecoder, Vibe
from ._decoders.export import exported
from ._decoders.records import load_configuration, refuse_named_split
from ._recommend.stats import clopper_pearson

DECODERS: dict[str, Any] = {"vibe": Vibe, "bp_lsd": BpLsdDecoder, "bp_osd": BpOsdDecoder, "bp": BpDecoder}
FORMATS = ("01", "b8", "r8", "hits", "dets")
PART_BYTES = 1 << 28  # detection events per batch_decode call (a matrix decoder uses one byte per event)

EPILOG = """\
Pass any decoder keyword as an option, such as --refinement 128, --iterations_per_pass 4,8,16 or
--backend cuda. An option without a value is True. The probabilities and observables come from the
circuit. In Python, help(ldpc.Vibe) lists the keywords.

example:
  stim gen --code surface_code --task rotated_memory_x --distance 5 --rounds 20 \\
      --after_clifford_depolarization 0.001 --out circuit.stim
  stim detect --in circuit.stim --shots 100000 --out shots.b8 --out_format b8 --obs_out flips.01
  ldpc predict --circuit circuit.stim --in shots.b8 --out predictions.01
  ldpc export --circuit circuit.stim --out decoder.json
  ldpc count_mistakes --circuit circuit.stim --in shots.b8 --obs_in flips.01 --window 8 --commit 5
"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ldpc", description="Decode shots recorded with Stim.", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    form: Any = dict(choices=FORMATS, help="Stim format of the file (defaults to the file extension, or 01)")
    for name, purpose in (("predict", "Predict the logical flips for each shot, one row per shot."),
                          ("count_mistakes", "Count the shots with a wrong prediction and print MISTAKES / SHOTS."),
                          ("export", "Write the decoder as JSON for the C++ program ldpc-decode.")):
        command = commands.add_parser(name, help=purpose, description=purpose, epilog=EPILOG, allow_abbrev=False,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
        add = truth = command.add_argument
        problem = command.add_mutually_exclusive_group(required=True).add_argument
        problem("--circuit", metavar="FILE", help="circuit (recommended, because the decoder finds the sectors from it)")
        problem("--dem", metavar="FILE", help="detector error model, if you do not have the circuit")
        add("--out", metavar="FILE", help="output file (defaults to standard output)")
        add("--decoder", choices=DECODERS, help="Vibe, BP+LSD, BP+OSD or BP (defaults to vibe)")
        add("--config", metavar="FILE", help="JSON file of a decoder.configuration(), instead of --decoder and keywords")
        if name == "export":
            continue
        add("--in", dest="shots", metavar="FILE", help="detection events (defaults to standard input)")
        add("--in_format", **form)
        if name == "predict":
            add("--out_format", **form)
        else:
            truth = command.add_mutually_exclusive_group(required=True).add_argument
            truth("--obs_in", metavar="FILE", help="true flips from 'stim detect --obs_out'")
            add("--obs_in_format", **form)
        truth("--in_includes_appended_observables", action="store_true", help="every shot ends with its true flips")
        add("--num_threads", type=int, default=0, metavar="N", help="CPU threads (the decoder chooses by default)")
    return parser


def _keywords(command: str, words: list[str]) -> dict[str, Any]:
    """Parse unrecognised options as decoder keywords."""
    parser = argparse.ArgumentParser(prog=f"ldpc {command}", usage=argparse.SUPPRESS, add_help=False)
    for option in {word.partition("=")[0] for word in words if word.startswith("--")}:
        parser.add_argument(option, nargs="?", const=True)
    keywords = vars(parser.parse_args(words))
    for name, word in keywords.items():
        with contextlib.suppress(SyntaxError, TypeError, ValueError):  # any other word is a string
            keywords[name] = ast.literal_eval(word)
    return keywords


def _decoder(args: argparse.Namespace, problem: Any, keywords: dict[str, Any]) -> Any:
    """Build the decoder from its keywords or from the record in ``--config``."""
    if args.config and (args.decoder or keywords):
        raise ValueError("--config holds the decoder and all its keywords, so give no others")
    try:
        record = load_configuration(args.config, sinter=True)[0] if args.config else keywords
    except (TypeError, ValueError) as error:
        raise ValueError(f"{args.config}: {error}") from None
    if "logical_observables" in record:
        raise ValueError("logical_observables: the circuit or detector error model carries its observables: omit it")
    if not args.config:
        return DECODERS[args.decoder or "vibe"](problem, **keywords)
    classes = {decoder.__name__: decoder for decoder in DECODERS.values()}
    named = record.pop("decoder_class", "Vibe")
    if named == "Vibe":
        return Vibe.from_configuration(problem, args.config)
    if named not in classes:
        raise ValueError(f"{args.config}: unknown decoder_class {named!r}")
    refuse_named_split(f"{args.config}: ", f"ldpc.{named}(circuit, ...) in Python", record, ("partition",))
    return classes[named](problem, **record)


def _format(path: str | None, named: str | None) -> str:
    """Return ``named``, the format from the file extension, or ``'01'``."""
    ending = os.path.splitext(path or "")[1][1:]
    return named or (ending if ending in FORMATS else "01")


def _rows(path: str, form: str, detectors: int, observables: int, copy_of: str = "") -> Any:
    """Load ``(detection events, logical flips)`` from a file, one bit-packed row per shot. A b8 file that has only
    detection events is mapped and read during decoding. A copy is read at once, so that Windows can delete it."""
    import stim

    size, width = os.path.getsize(path), (detectors + 7) // 8
    if form == "b8" and not observables and size and size % width == 0:
        return (np.fromfile(path, np.uint8) if copy_of else np.memmap(path, mode="r")).reshape(-1, width), None
    try:
        return stim.read_shot_data_file(path=path, format=form, bit_packed=True, separate_observables=True,
                                        num_detectors=detectors, num_observables=observables)
    except ValueError as error:
        raise ValueError(f"{copy_of or path}: {error}") from None


def _write(out: Any, flips: np.ndarray, observables: int, form: str, folder: str) -> None:
    """Append bit-packed predictions to an open file."""
    if form == "01":
        rows = np.unpackbits(flips, axis=1, count=observables, bitorder="little") + ord("0")
        flips = np.insert(rows, observables, ord("\n"), axis=1)
    elif form != "b8":
        import stim

        path = os.path.join(folder, "predictions")
        stim.write_shot_data_file(data=flips, path=path, format=form, num_observables=observables)
        flips = np.fromfile(path, np.uint8)
    out.write(flips)


def _refuse_input(out: str | None, files: list[str]) -> None:
    if out and os.path.exists(out) and any(os.path.samefile(out, file) for file in files):
        raise ValueError(f"{out} is one of the files to read: --out must name another")


def _run(args: argparse.Namespace, keywords: dict[str, Any], folder: str) -> None:
    """Decode the shots. The folder is for temporary files, because Stim reads and writes by path only."""
    import stim

    kind, source = (stim.Circuit, args.circuit) if args.circuit else (stim.DetectorErrorModel, args.dem)
    try:
        problem = kind.from_file(source)
    except (IndexError, ValueError) as error:
        raise ValueError(f"{source}: {error}") from None
    detectors, observables = problem.num_detectors, problem.num_observables
    if not (detectors and observables):
        raise ValueError(f"{source} has {detectors} detectors and {observables} observables, but decoding needs both")
    decoder, files = _decoder(args, problem, keywords), [source, *([args.config] if args.config else [])]
    if args.command == "export":
        text = exported(decoder, problem)
        _refuse_input(args.out, files)
        with open(args.out, "w", encoding="utf-8") if args.out else contextlib.nullcontext(sys.stdout) as out:
            out.write(text)
            out.flush()
        return
    name, path = args.shots or "standard input", args.shots or os.path.join(folder, "shots")
    if not args.shots:
        with open(path, "wb") as copy:
            shutil.copyfileobj(sys.stdin.buffer, copy)
    form = _format(args.shots, args.in_format)
    both = args.in_includes_appended_observables or form == "dets"  # 'stim detect' appends them to every dets file
    shots, actual = _rows(path, form, detectors, observables if both else 0, copy_of="" if args.shots else name)
    if not len(shots):
        raise ValueError(f"{name} holds no shots")
    files.append(path)
    counting = args.command == "count_mistakes"
    if counting and args.obs_in:
        files.append(args.obs_in)
        _, actual = _rows(args.obs_in, _format(args.obs_in, args.obs_in_format), 0, observables)
        if len(actual) != len(shots):
            raise ValueError(f"{name} holds {len(shots)} shots and {args.obs_in} {len(actual)}")
    _refuse_input(args.out, files)
    mistakes, part, begin = 0, max(1, PART_BYTES // detectors), time.perf_counter()

    def decoded(start: int) -> np.ndarray:
        return decoder.batch_decode(shots[start:start + part], num_threads=args.num_threads, bit_packed=True)

    flips = decoded(0)  # before the file is opened, so that a refused option leaves it as it was
    with open(args.out, "wb") if args.out else contextlib.nullcontext(sys.stdout.buffer) as out:
        for start in range(0, len(shots), part):
            flips = decoded(start) if start else flips
            if counting:
                mistakes += np.count_nonzero((flips ^ actual[start:start + part]).any(axis=1))
            else:
                _write(out, flips, observables, _format(args.out, args.out_format), folder)
        if counting:
            out.write(b"%d / %d\n" % (mistakes, len(shots)))
        out.flush()  # a full device raises its error here
    if counting:
        low, high = clopper_pearson(mistakes, len(shots))
        print(f"error rate {mistakes / len(shots):.3g} (exact 95 % interval {low:.3g} to {high:.3g}), "
              f"{len(shots) / (time.perf_counter() - begin):,.0f} shots per second", file=sys.stderr)


def main() -> None:
    """Run the command line of ``ldpc`` and ``python -m ldpc``."""
    args, words = _parser().parse_known_args()
    warnings.formatwarning = lambda message, *_: f"ldpc {args.command}: warning: {message}\n"
    if os.name == "nt":
        with contextlib.suppress(locale.Error):  # not available before Windows 10 version 1803
            locale.setlocale(locale.LC_CTYPE, ".UTF-8")  # lets Stim open paths with any letters
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            _run(args, _keywords(args.command, words), folder)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as error:
        text = "the files are read with Stim: pip install stim" if isinstance(error, ImportError) else str(error)
        if isinstance(error, OSError) and error.filename:
            text = f"{error.filename}: {error.strerror}"
        elif isinstance(error, OSError):
            # Standard output accepts no more data, so Python must not flush it at exit.
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
            if error.errno in (errno.EPIPE, errno.EINVAL):  # the reader closed the pipe (EINVAL on Windows)
                sys.exit(1)
        print(f"ldpc {args.command}: error:", *text.split(), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
