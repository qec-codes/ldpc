"""The accept-set table: what the public doors accept, and how they refuse, held to its record. ``BpLsdDecoder`` and
``OsdDecoder`` stand for ``BpOsdDecoder`` and ``LsdDecoder``, whose calls ``test_syndrome_input.py`` holds to one rule.

A cell is one ordinary input at one door: a syndrome form at ``decode`` or ``batch_decode``, bit-packed or not, a
``num_threads`` value, a ``backend`` word, an explicit ``None`` for a keyword of a constructor that takes a circuit, ldpc2's order
keywords, a ``member_cutoff`` word, a BP iteration budget (none, ``max_iterations``, and on the sector doors
``iterations_per_pass`` and both together), or a prior's form at a constructor
that takes a matrix. Its outcome is ``ok`` with the output's dtype and shape (or the type a constructor returns), or the exception's class and the
first line of its message. ``accept_set.json`` holds every outcome, and the package must give exactly those; a change
meant to move a cell rewrites the record with ``python tests/interface/test_accept_set.py --write`` and shows the moved cells
in its diff. The record is taken on a build without CUDA (a CUDA build's backend refusals also name ``'cuda'``) and
holds no word whose answer depends on the host's vector units. Its ``cuda | ...`` cells are the single-shot syndrome
forms at each door built with ``backend='cuda'``, the float32 and complex rows among them; they are taken on a CUDA
build with a device (``--write-cuda``), which checks them and only them. Sequences of float scalars are not cells here: their
refusal is held by ``tests/interface/test_syndrome_input.py``. An object's address in a refusal is recorded as ``0x...``.

A cell whose outcome is nanobind's integer caster's records one outcome for each caster, keyed by its name: nanobind
2.13 casts a non-integer argument through ``PyNumber_Long``, which reads ``'2'`` as 2, and 2.15 through
``PyNumber_Index``, which refuses it (``pyproject.toml`` admits both). The build's caster is read once from ``PCM``'s
constructor, and ``--write`` rewrites that caster's entry of such a cell and keeps the other's.
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pytest

import ldpc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # for a run as a script
from _circuits import circuit as packaged_circuit  # noqa: E402
from _helpers import cuda_unavailable, skip_without_cuda  # noqa: E402

stim = pytest.importorskip("stim")

_PATH = Path(__file__).with_name("accept_set.json")
_CIRCUIT = "surface_uniform_d3_x_p1e-3"
#: A ring of eight checks with two per column.
_RING = (np.eye(8, dtype=np.uint8) + np.roll(np.eye(8, dtype=np.uint8), 1, axis=0)) % 2
_PRIORS = [0.1] * 8


def _circuit() -> Any:
    return packaged_circuit(_CIRCUIT)


#: Each door: its name and its constructor, which takes the keywords a cell adds.
DOORS: dict[str, Callable[..., Any]] = {
    "BpDecoder": lambda **k: ldpc.BpDecoder(_RING, channel_probs=_PRIORS, max_iterations=4, **k),
    "BpDecoder i8": lambda **k: ldpc.BpDecoder(_RING, channel_probs=_PRIORS, max_iterations=4, precision="i8", **k),
    "BpLsdDecoder": lambda **k: ldpc.BpLsdDecoder(_RING, channel_probs=_PRIORS, max_iterations=4, **k),
    "OsdDecoder": lambda **k: ldpc.OsdDecoder(_RING, channel_probs=_PRIORS, **k),
    "Vibe(pcm)": lambda **k: ldpc.Vibe(_RING, channel_probs=_PRIORS, max_iterations=4, **k),
    "Vibe(circuit)": lambda **k: ldpc.Vibe(_circuit(), **k),
    "BpLsdDecoder(circuit)": lambda **k: ldpc.BpLsdDecoder(_circuit(), max_iterations=4, **k),
}

#: The doors that take a circuit, each with the keywords a ``None`` cell names (``backend`` is among ``BACKEND_WORDS``).
NONE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Vibe(circuit)": ("max_iterations", "ensemble_size", "layered", "precision",
                      "channel_probs", "seed", "repair", "refinement", "correction_limit"),
    "BpLsdDecoder(circuit)": ("channel_probs", "schedule", "layered", "precision",
                              "method", "partition", "refinement"),
}

#: Backend words whose answer is the same on every host and build without CUDA.
BACKEND_WORDS = ("auto", "cpu", "scalar", "Auto", "SCALAR", "off", "bogus", None, 1)
#: ldpc2's order keywords, each alone: a positive order needs its method.
ORDER_KEYWORDS = ({"osd_order": 0}, {"osd_order": 1}, {"lsd_order": 0}, {"lsd_order": 1})
#: The doors that take ``member_cutoff``, and its words (``'arrival'`` beside no ``correction_limit``
#: gives the complete-round result).
CUTOFF_DOORS = ("Vibe(pcm)", "Vibe(circuit)")
CUTOFF_WORDS = ("complete_round", "arrival", "Arrival", "bogus", None)
#: The matrix doors without their prior, which a prior cell adds.
PRIOR_DOORS: dict[str, Callable[..., Any]] = {
    "BpDecoder": lambda **k: ldpc.BpDecoder(_RING, max_iterations=4, **k),
    "BpLsdDecoder": lambda **k: ldpc.BpLsdDecoder(_RING, max_iterations=4, **k),
    "OsdDecoder": lambda **k: ldpc.OsdDecoder(_RING, **k),
    "Vibe(pcm)": lambda **k: ldpc.Vibe(_RING, max_iterations=4, **k),
}
#: Each prior form, made fresh for each cell (a generator is read once).
PRIOR_FORMS: dict[str, Callable[[float], Any]] = {
    "list": lambda v: [v] * 8, "tuple": lambda v: (v,) * 8, "float64": lambda v: np.full(8, v),
    "float32": lambda v: np.full(8, v, np.float32), "float": lambda v: v, "np.float64": lambda v: np.float64(v),
    "(1, 8)": lambda v: np.full((1, 8), v), "short list": lambda v: [v] * 7, "object array": lambda v: np.array(
        [v] * 8, dtype=object), "dict": lambda v: dict(enumerate([v] * 8)), "set": lambda v: {v},
    "generator": lambda v: (v for _ in range(8)), "str": lambda v: str(v), "list with str": lambda v: [str(v)] + [v] * 7,
    "list with None": lambda v: [None] + [v] * 7, "0.75": lambda v: 0.75, "1.0": lambda v: 1.0, "1.5": lambda v: 1.5,
    "-0.1": lambda v: -0.1, "nan": lambda v: float("nan"), "list with 1.5": lambda v: [1.5] + [v] * 7,
}
#: The doors built with ``backend='cuda'``: the matrix and circuit doors that take it, and the central classes' other
#: kinds (their CUDA lanes share one single-shot reader).
CUDA_DOORS: dict[str, Callable[..., Any]] = {
    **{door: DOORS[door] for door in ("BpDecoder", "BpDecoder i8", "BpLsdDecoder", "OsdDecoder", "Vibe(pcm)",
                                      "Vibe(circuit)", "BpLsdDecoder(circuit)")},
    "BpOsdDecoder": lambda **k: ldpc.BpOsdDecoder(_RING, channel_probs=_PRIORS, max_iterations=4, **k),
    "LsdDecoder": lambda **k: ldpc.LsdDecoder(_RING, channel_probs=_PRIORS, **k),
}
#: The doors that take a BP iteration budget, built without one: an iteration cell adds its keywords.
BUDGET_DOORS: dict[str, Callable[..., Any]] = {
    "BpDecoder": lambda **k: ldpc.BpDecoder(_RING, channel_probs=_PRIORS, **k),
    "BpOsdDecoder": lambda **k: ldpc.BpOsdDecoder(_RING, channel_probs=_PRIORS, **k),
    "BpLsdDecoder": lambda **k: ldpc.BpLsdDecoder(_RING, channel_probs=_PRIORS, **k),
    "Vibe(pcm)": lambda **k: ldpc.Vibe(_RING, channel_probs=_PRIORS, **k),
    "Vibe(circuit)": lambda **k: ldpc.Vibe(_circuit(), **k),
    "Vibe(circuit, method='full')": lambda **k: ldpc.Vibe(_circuit(), method="full", **k),
    "BpLsdDecoder(circuit)": lambda **k: ldpc.BpLsdDecoder(_circuit(), **k),
}
#: The sector doors, which take every budget form; the other doors take the omitted budget and ``max_iterations``.
SECTOR_BUDGET_DOORS = ("Vibe(circuit)",)
#: The budget forms: none, each keyword and both together.
BUDGET_FORMS: dict[str, dict[str, Any]] = {
    "no budget": {}, "max_iterations=6": {"max_iterations": 6},
    "iterations_per_pass=[2, 4, 8]": {"iterations_per_pass": [2, 4, 8]},
    "max_iterations=6, iterations_per_pass=[2, 4, 8]": {"max_iterations": 6, "iterations_per_pass": [2, 4, 8]},
}
NUM_THREADS = {"0": 0, "1": 1, "2": 2, "-1": -1, "None": None, "True": True, "1.5": 1.5, "'2'": "2",
               "np.int64(2)": np.int64(2)}


def _row(width: int, value: int = 0, *, index: int = 0) -> np.ndarray:
    row = np.zeros(width, np.uint8)
    row[index] = value
    return row


def _single(width: int) -> dict[str, Any]:
    """The syndrome forms a single shot is offered."""
    return {
        "list": [0] * width, "tuple": (0,) * width, "uint8": np.zeros(width, np.uint8),
        "int64": np.zeros(width, np.int64), "bool": np.zeros(width, np.bool_),
        "float64 zeros": np.zeros(width, np.float64), "uint16": np.zeros(width, np.uint16),
        "uint8 entry 2": _row(width, 2), "int8 entry -1": _row(width, 0).astype(np.int8) - np.int8(1),
        "list entry 2": [2] + [0] * (width - 1), "short": np.zeros(width - 1, np.uint8),
        "two-dimensional (1, width)": np.zeros((1, width), np.uint8), "None": None, "str": "0" * width,
        "strided": np.zeros(2 * width, np.uint8)[::2],
    }


def _batch(width: int) -> dict[str, Any]:
    """The syndrome batch forms a batch call is offered."""
    rows = np.zeros((2, width), np.uint8)
    rows[1, 0] = 1
    bad = rows.copy()
    bad[1, 1] = 2
    return {
        "uint8": rows, "list of lists": rows.tolist(), "list of tuples": [tuple(r) for r in rows.tolist()],
        "int64": rows.astype(np.int64), "bool": rows.astype(np.bool_), "float64": rows.astype(np.float64),
        "uint16": rows.astype(np.uint16), "entry 2": bad, "int8 entry -1": rows.astype(np.int8) - np.int8(1),
        "narrow": rows[:, 1:].copy(), "one-dimensional": rows[0].copy(), "empty list": [],
        "uint8 (0, width)": np.zeros((0, width), np.uint8), "float64 (0, width)": np.zeros((0, width), np.float64),
        "Fortran order": np.asfortranarray(rows), "strided": np.repeat(rows, 2, axis=1)[:, ::2],
    }


def _bit_packed(width: int) -> dict[str, Any]:
    """The forms a batch call with ``bit_packed=True`` is offered: rows of eight bits a byte, and rows of one."""
    rows = np.packbits(_batch(width)["uint8"], axis=1, bitorder="little")
    return {
        "uint8": rows, "strided": np.repeat(rows, 2, axis=1)[:, ::2], "uint8 (0, bytes)": rows[:0],
        "int64": rows.astype(np.int64),
        "bool": rows.astype(np.bool_), "list of lists": rows.tolist(), "one-dimensional": rows[0].copy(),
        "a byte a bit": _batch(width)["uint8"], "None": None,
    }


def _outcome(call: Callable[..., Any], *args: Any, constructor: bool = False, **keywords: Any) -> str:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = call(*args, **keywords)
    except Exception as error:  # noqa: BLE001 - the refusal is the outcome recorded
        text = str(error).splitlines()[0] if str(error) else ""
        return f"{type(error).__name__}: {re.sub(r' at 0x[0-9a-fA-F]+', ' at 0x...', text)}"  # an object's address
    if constructor:
        return f"ok {type(value).__name__}"
    value = value[0] if isinstance(value, tuple) else value
    array = np.asarray(value)
    return f"ok {array.dtype} {list(array.shape)}"


def cells() -> Iterator[tuple[str, str]]:
    """Every cell's key and outcome, in a fixed order."""
    width = {"circuit": int(_circuit().num_detectors), "matrix": int(_RING.shape[0])}
    for door, build in DOORS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the integer lanes' quantisation report
            decoder = build()
        rows = width["circuit" if "circuit" in door else "matrix"]
        for form, syndrome in _single(rows).items():
            yield f"{door} | decode | {form}", _outcome(decoder.decode, syndrome)
        for form, syndromes in _batch(rows).items():
            yield f"{door} | batch_decode | {form}", _outcome(decoder.batch_decode, syndromes)
        for form, syndromes in _bit_packed(rows).items():
            yield f"{door} | batch_decode | bit_packed, {form}", _outcome(decoder.batch_decode, syndromes,
                                                                          bit_packed=True)
        valid = _batch(rows)["uint8"]
        for flag in (0, None, "yes"):
            yield f"{door} | batch_decode | bit_packed={flag!r}", _outcome(decoder.batch_decode, valid, bit_packed=flag)
        for label, threads in NUM_THREADS.items():
            yield f"{door} | batch_decode | num_threads={label}", _outcome(decoder.batch_decode, valid,
                                                                          num_threads=threads)
        for word in BACKEND_WORDS:
            yield f"{door} | backend={word!r}", _outcome(build, backend=word, constructor=True)
        for keyword in NONE_KEYWORDS.get(door, ()):
            yield f"{door} | {keyword}=None", _outcome(build, **{keyword: None}, constructor=True)
        for order in ORDER_KEYWORDS:
            (keyword, value), = order.items()
            yield f"{door} | {keyword}={value}", _outcome(build, **order, constructor=True)
        for word in CUTOFF_WORDS if door in CUTOFF_DOORS else ():
            yield f"{door} | member_cutoff={word!r}", _outcome(build, member_cutoff=word, constructor=True)
    for door, build in BUDGET_DOORS.items():
        for form, keywords in BUDGET_FORMS.items():
            if door in SECTOR_BUDGET_DOORS or form in ("no budget", "max_iterations=6"):
                yield f"{door} | {form}", _outcome(build, **keywords, constructor=True)
    for door, build in PRIOR_DOORS.items():
        for keyword, value in (("channel_probs", 0.1), ("channel_llrs", 2.0)):
            for form, make in PRIOR_FORMS.items():
                yield f"{door} | {keyword}={form}", _outcome(build, **{keyword: make(value)}, constructor=True)


def cuda_cells() -> Iterator[tuple[str, str]]:
    """Every ``cuda | ...`` cell's key and outcome: the single-shot forms at each door on ``backend='cuda'``, with a
    float32 row whose ones read 0.75 and a complex row."""
    width = {"circuit": int(_circuit().num_detectors), "matrix": int(_RING.shape[0])}
    for door, build in CUDA_DOORS.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            decoder = build(backend="cuda")
        rows = width["circuit" if "circuit" in door else "matrix"]
        forms = {**_single(rows), "float32 entry 0.75": _row(rows, 1).astype(np.float32) * np.float32(0.75),
                 "complex64": _row(rows, 1).astype(np.complex64)}
        for form, syndrome in forms.items():
            yield f"cuda | {door} | decode | {form}", _outcome(decoder.decode, syndrome)


_CUDA_BUILD = hasattr(ldpc._core, "_EnsembleBpDecoderF32_cuda")


def _int_caster() -> str:
    """The integer caster the extension was built with, read from an integer argument given as text."""
    try:
        ldpc.PCM("3", 4, [0, 2, 4, 6], [0, 1, 1, 2, 2, 3])
    except TypeError:
        return "PyNumber_Index"
    return "PyNumber_Long"


_INT_CASTER = _int_caster()


def _expected(recorded: Any) -> Any:
    """A cell's recorded outcome under this build: its caster's entry where the record keeps one per caster."""
    return recorded[_INT_CASTER] if isinstance(recorded, dict) else recorded


def _live(cells: Iterator[tuple[str, str]]) -> dict[str, str]:
    """Each cell once: its key and its outcome."""
    live: dict[str, str] = {}
    for key, outcome in cells:
        assert key not in live, key
        live[key] = outcome
    return live


def _assert_as_recorded(cells: Iterator[tuple[str, str]], *, cuda: bool) -> None:
    recorded = {key: _expected(value) for key, value in json.loads(_PATH.read_text()).items()
                if key.startswith("cuda | ") == cuda}
    live = _live(cells)
    moved = {key: (recorded.get(key), live.get(key)) for key in recorded.keys() | live.keys()
             if recorded.get(key) != live.get(key)}
    assert not moved, "cells that moved (recorded, live):\n" + "\n".join(
        f"{key}: {pair}" for key, pair in sorted(moved.items()))


@pytest.mark.skipif(_CUDA_BUILD, reason="the record is taken on a build without CUDA")
def test_every_door_answers_as_recorded() -> None:
    _assert_as_recorded(cells(), cuda=False)


@pytest.mark.skipif(not _CUDA_BUILD, reason="the cuda cells are taken on a CUDA build")
def test_every_cuda_door_answers_as_recorded() -> None:
    skip_without_cuda()
    _assert_as_recorded(cuda_cells(), cuda=True)


if __name__ == "__main__":  # pragma: no cover - developer entry point
    cuda = sys.argv[1:] == ["--write-cuda"]
    if sys.argv[1:] not in (["--write"], ["--write-cuda"]) or _CUDA_BUILD != cuda or (cuda and cuda_unavailable()):
        sys.exit("usage: python tests/interface/test_accept_set.py --write        (on a build without CUDA)\n"
                 "       python tests/interface/test_accept_set.py --write-cuda   (on a CUDA build with a device)")
    kept = json.loads(_PATH.read_text())
    live = _live(cuda_cells() if cuda else cells())
    taken = {key: {**kept[key], _INT_CASTER: outcome} if isinstance(kept.get(key), dict) else outcome
             for key, outcome in live.items()}
    others = {key: value for key, value in kept.items() if key.startswith("cuda | ") != cuda}
    _PATH.write_text(json.dumps({**others, **taken} if cuda else {**taken, **others}, indent=1) + "\n")  # CPU first
    print(f"wrote the {'cuda' if cuda else 'CPU'} cells of {_PATH}")
