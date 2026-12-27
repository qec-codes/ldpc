"""Helpers and parameter lists that several test files share. The circuits, samples and matrices are in ``_circuits.py``.
"""
from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import os
from pathlib import Path
import platform
import re
import subprocess
from typing import Any

import numpy as np
import pytest

import ldpc

_ENGINES = ("EnsembleBpDecoder", "EnsembleBpLsdDecoder", "EnsembleBpOsdDecoder", "SectorDecoder")
#: The private plan layer's classes, which the class doors build through: the tests' one door to them.
_PLAN = ("DecodingPlan", "ExecutionProfile", "RepairOptions", "WindowOptions", "CompiledPlan")


def __getattr__(name: str) -> Any:
    """The engines that ``ldpc.Vibe`` returns and the private plan classes, which the package does not export.

    ``EnsembleBpLsdDecoder`` is the class that ``Vibe(pcm, ...)`` builds, ``SectorDecoder`` the one of ``Vibe(model,
    ...)``; each keeps its own defaults.
    """
    if name == "ensemble_native":
        return ldpc._core
    if name == "SectorDecoder":
        from ldpc.sector import _SectorDecoder

        return _SectorDecoder
    if name in _ENGINES:
        return getattr(ldpc, f"_{name}")
    if name in _PLAN:
        from ldpc._decoders import plan as _plan, plan_decoder as _plan_decoder, plan_options as _plan_options

        if name == "CompiledPlan":
            return _plan_decoder.ComposedDecoder
        return getattr(_plan if name == "DecodingPlan" else _plan_options, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def patch_sector_decoder(monkeypatch: Any, replacement: Any) -> None:
    """Bind the halves subclass to its real base before substituting the sector constructor."""
    from ldpc import sector  # noqa: F401
    from ldpc._sector import decoder as _sector_decoder, halves as _sector_halves  # noqa: F401

    monkeypatch.setattr(sector, "_SectorDecoder", replacement)
    monkeypatch.setattr(_sector_decoder, "_SectorDecoder", replacement)


class _BoundPrecision(functools.partial):
    """A decoder class with its ``precision`` chosen; it keeps ``__name__`` for the test IDs."""

    __slots__ = ()

    @property
    def __name__(self) -> str:
        return f"{self.func.__name__}@{self.keywords['precision']}"

    def __repr__(self) -> str:
        return f"<{self.__name__}>"

    # Tests compare a per-precision class with ``==`` or look it up in a
    # set. Binding it twice must therefore give two
    # equal things, or every membership test in the suite silently misses.
    def __eq__(self, other: Any) -> bool:
        return (
            isinstance(other, _BoundPrecision)
            and self.func is other.func
            and self.args == other.args
            and self.keywords == other.keywords
        )

    def __hash__(self) -> int:
        return hash((self.func, self.args, tuple(sorted(self.keywords.items()))))


def at_precision(decoder_class: Any, precision: str) -> Any:
    """Bind *decoder_class* to one ``precision``, as a callable with a name."""
    return _BoundPrecision(decoder_class, precision=precision)


def native_class(decoder_class: Any, precision: str = "f32") -> type:
    """The native class behind a central class, which holds the signature, the docstrings and the properties."""
    from ldpc._decoders import construct as _decoder_capabilities

    if isinstance(decoder_class, _BoundPrecision):
        precision = decoder_class.keywords["precision"]
        decoder_class = decoder_class.func
    if not hasattr(decoder_class, "_ldpc_spec"):
        return decoder_class  # a private engine, named directly
    return _decoder_capabilities.resolved_native_class(decoder_class, precision)


def constructor_keywords(cls: type) -> set[str]:
    """Read the native constructor overloads independently of the keyword registry."""
    signatures = getattr(cls.__init__, "__nb_signature__", ())
    assert signatures, f"{cls.__name__} has no native constructor signature"
    return {name for signature, *_ in signatures for name in re.findall(r"(\w+)\s*:", signature)}


class _NativeClasses:
    """The package with each registry ID as the native class of its lane, and the engines ``ldpc.Vibe`` returns under
    their names without the underscore."""

    def __init__(self, package: Any) -> None:
        self._package = package

    def __getattr__(self, name: str) -> Any:
        for row in ldpc._core._decoder_specs():
            if row["id"] == name:
                return getattr(ldpc._core, row["bound_name"])
        return getattr(self._package, f"_{name}" if name.startswith("EnsembleBp") else name)


def native_classes(package: Any) -> _NativeClasses:
    """``ldpc`` with the native classes beside the public ones: ``native_classes(ldpc).BpDecoderI8``."""
    return _NativeClasses(package)


def decoder_named(name: str) -> Any:
    """The decoder of a name: ``'BpDecoder@f64'`` is the class at that precision; a bare name is a registry ID or a name
    of the package.
    """
    central, marker, precision = name.partition("@")
    target = getattr(native_classes(ldpc), central)
    return at_precision(target, precision) if marker else target


def builder_named(name: str) -> Any:
    """``decoder_named`` called with the engines' keyword names on the public classes too, which take the CUDA execution
    controls and the research controls only with an underscore (``keywords._HOOKS``)."""
    from ldpc._decoders.keywords import with_hooks

    central, marker, precision = name.partition("@")
    build = with_hooks(decoder_named(central))
    return functools.partial(build, precision=precision) if marker else build


def vibe_order(options: dict[str, Any]) -> dict[str, Any]:
    """The options of a native ensemble with its serial schedule or axis members spelled as ``Vibe``'s ``axes`` words."""
    words = {"SerialHorizontalCheckwise": "horizontal", "SerialVerticalBitwise": "vertical",
             "HorizontalChecks": "horizontal", "VerticalBits": "vertical"}
    named = {key: value for key, value in options.items() if key not in ("schedule", "axes")}
    if "schedule" in options:
        named["axes"] = words[options["schedule"]]
    if "axes" in options:
        named["axes"] = [words[axis.name] for axis in options["axes"]]
    return named


#: The composed owner families and the ``(stage one, repair)`` a plan spells each as.
COMPOSED_FAMILIES = {"bp_lsd": ("bp", "lsd"), "bp_osd": ("bp", "osd"),
                     "ensemble_bp_lsd": ("ensemble_bp", "lsd"), "ensemble_bp_osd": ("ensemble_bp", "osd")}


def owner_plan(owner: str, *args: Any, **kwargs: Any) -> Any:
    """The ``DecodingPlan`` of a native owner. A repair owner (``'bp_lsd'``, ``'ensemble_bp_osd'``, ...) is its BP stage
    with ``RepairOptions``; ``'ensemble_bp'`` and ``'sector'`` are the two routes of ``'vibe'``.
    """
    from _helpers import DecodingPlan, RepairOptions

    composed = COMPOSED_FAMILIES.get(owner)
    if composed is not None and kwargs.get("repair") is None:
        owner, kwargs["repair"] = composed[0], RepairOptions(composed[1])
    if owner == "sector":
        args = list(args)
        if len(args) > 1:  # (precision, options, ...) given by position
            args[1] = {**(args[1] or {}), "method": "sector_passing"}
        else:
            kwargs["options"] = {**(kwargs.get("options") or {}), "method": "sector_passing"}
    return DecodingPlan("vibe" if owner in ("ensemble_bp", "sector") else owner, *args, **kwargs)


def hamming74_pcm() -> np.ndarray:
    """The Hamming(7, 4) parity-check matrix whose column ``c`` holds the binary digits of ``c + 1``, lowest first."""
    return np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8)


def syndrome_for(bits: Any, pcm: Any) -> np.ndarray:
    """The syndrome ``(bits @ pcm.T) & 1`` of one word, as ``uint8``."""
    return (
        (np.asarray(bits, dtype=np.uint8) @ np.asarray(pcm, dtype=np.uint8).T) & 1
    ).astype(np.uint8)


@contextlib.contextmanager
def quantization_outcomes() -> Any:
    """The classified outcome of each integer owner built in the block: what its ``QuantizationWarning`` lists, its native
    ``record`` and the count that ``'auto'`` resolves. Nothing warns."""
    from ldpc._decoders import quantization

    found: list[dict[str, Any]] = []
    with quantization.suppressed(), quantization.collecting() as items:
        yield found
    for item in items:
        item.finalise(tail=True)
        found.append({**item.as_dict(), "record": item.record})


def pack_rows(rows: Any) -> np.ndarray:
    """0/1 rows as Stim and Sinter pack them: eight to a byte, the first in the lowest bit."""
    return np.packbits(rows, axis=1, bitorder="little")


def unpack_rows(packed: np.ndarray, count: int) -> np.ndarray:
    """``count`` 0/1 entries of each row that ``pack_rows`` packed."""
    return np.unpackbits(packed, axis=1, count=count, bitorder="little")


def single_error_syndromes(pcm: Any) -> list[list[int]]:
    """The syndrome of each single-bit error, as a list a column."""
    pcm = np.asarray(pcm, dtype=np.uint8)
    syndromes: list[list[int]] = []
    for flipped in range(pcm.shape[1]):
        error = np.zeros(pcm.shape[1], dtype=np.uint8)
        error[flipped] = 1
        syndromes.append(syndrome_for(error, pcm).tolist())
    return syndromes


def conflict_neighbours(pcm: Any, *, horizontal: bool = True) -> np.ndarray:
    """Oracle: the dense conflict matrix of one axis. Two rows conflict when they share a bit, two bits when they share a
    row. The library walks the edges instead.
    """

    matrix = np.asarray(pcm, dtype=np.uint8)
    incidence = matrix if horizontal else matrix.T
    overlap = (
        incidence.astype(np.int64) @ incidence.T.astype(np.int64)
    ) != 0
    np.fill_diagonal(overlap, False)
    return overlap


def dsatur_colouring(overlap: Any) -> list[int]:
    """Oracle: the DSATUR colour of every vertex: most saturated, then highest degree, then lowest index, as the layered
    members are coloured.
    """

    overlap = np.asarray(overlap, dtype=bool)
    unit_count = overlap.shape[0]
    degree = overlap.sum(axis=1)
    colour = [-1] * unit_count
    saturation: list[set[int]] = [set() for _ in range(unit_count)]
    for _ in range(unit_count):
        best = min(
            (unit for unit in range(unit_count) if colour[unit] < 0),
            key=lambda unit: (
                -len(saturation[unit]),
                -int(degree[unit]),
                unit,
            ),
        )
        chosen = 0
        while chosen in saturation[best]:
            chosen += 1
        colour[best] = chosen
        for neighbour in np.flatnonzero(overlap[best]):
            saturation[int(neighbour)].add(chosen)
    return colour


def dsatur_layers(pcm: Any, *, horizontal: bool = True) -> list[list[int]]:
    """Oracle: the DSATUR classes of one axis, each ascending, ordered by their smallest unit. Every layered member is a
    sequence of them.
    """

    colour = dsatur_colouring(conflict_neighbours(pcm, horizontal=horizontal))
    classes: dict[int, list[int]] = {}
    for unit, assigned in enumerate(colour):
        classes.setdefault(assigned, []).append(unit)
    return sorted((sorted(units) for units in classes.values()), key=min)


def wave_decomposition(
    pcm: Any, order: Any, *, horizontal: bool = True
) -> list[list[int]]:
    """Oracle: the waves of ``order`` on one axis, for ``SerialScheduleWaves``.

    A unit's level is one more than the highest level of the earlier units it conflicts with; a wave is a level, in
    schedule order.
    """

    adjacency = conflict_neighbours(pcm, horizontal=horizontal)
    level = np.zeros(adjacency.shape[0], dtype=np.int64)
    for unit in np.asarray(order, dtype=np.int64):
        neighbours = level[adjacency[unit]]
        level[unit] = 1 + (int(neighbours.max()) if neighbours.size else 0)
    waves: dict[int, list[int]] = {}
    for unit in np.asarray(order, dtype=np.int64):
        waves.setdefault(int(level[unit]), []).append(int(unit))
    return [waves[key] for key in sorted(waves)]


def random_case(seed: Any, check_count: int, bit_count: int, density: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """A random matrix with no empty column, and a uniform prior of 0.1 a bit; ``seed`` may be a generator."""
    rng = np.random.default_rng(seed)
    pcm = (rng.random((check_count, bit_count)) < density).astype(np.uint8)
    for bit in range(bit_count):
        if pcm[:, bit].sum() == 0:
            pcm[rng.integers(0, check_count), bit] = 1
    return pcm, np.full(bit_count, 0.1)


def sampled_syndromes(pcm, shots, rate=0.05, seed=5):
    """The syndromes of ``shots`` random errors that flip each bit with probability ``rate``."""
    rng = np.random.default_rng(seed)
    errors = (rng.random((shots, pcm.shape[1])) < rate).astype(np.uint8)
    return ((errors @ pcm.T) % 2).astype(np.uint8)


def random_bit_rows(pcm, rows=3, seed=9):
    """``rows`` random binary rows over the columns of ``pcm``, each entry set with probability 0.3."""
    rng = np.random.default_rng(seed)
    return (rng.random((rows, pcm.shape[1])) < 0.3).astype(np.uint8)


def row_weight_four_pcm() -> np.ndarray:
    """A 24 x 48 matrix with rows of weight 4 and columns of weight 1 (even) or 3 (odd).

    Both axes colour to six classes, so there are 720 layer orders. BP solves some shots and fails on others.
    """
    bits = 48
    matrix = np.zeros((24, bits), dtype=np.uint8)
    for check in range(24):
        for offset in (0, 5, 13, 29):
            matrix[check, (check * 2 + offset) % bits] = 1
    return matrix


def raised(build) -> tuple[type, str] | None:
    """The type and sentence of the refusal ``build`` raises, or None where it builds."""
    try:
        build()
    except (TypeError, ValueError) as error:
        return type(error), str(error)
    return None


def counters_of(decoder):
    """A decoder's counters, whether ``counters`` is a method or a property."""
    counters = decoder.counters
    return counters() if callable(counters) else counters


def assert_int8_follows_float32(reference, lane, syndromes, observables, observed, nonzero) -> None:
    """Logical errors of an int8 decoder against float32's on the same shots: in all, and on the shots that int8 alone
    gets wrong, at most 20 % more than float32 makes.
    """
    f32, i8 = ((decoder.batch_decode(syndromes[nonzero]) @ observables.T % 2 != observed[nonzero]).any(axis=1)
               for decoder in (reference, lane))
    allowance = max(1, int(np.floor(1.2 * f32.sum())))
    alone = int(np.count_nonzero(i8 & ~f32))
    assert i8.sum() <= allowance and alone <= allowance, (
        f"{int(i8.sum())} of {nonzero.size} shots fail at int8, {alone} of them there alone, and {int(f32.sum())} at "
        f"float32; {allowance} are allowed")


def mixed_paths(model) -> dict[str, Any]:
    """The options of a sector decoder with three paths in reversed orders, their axes alternating by path and sector,
    that make five, four and three passes."""
    axes = [(path + sector) % 2 for path in range(3) for sector in (0, 1)]
    sizes = [model.sector_matrix(sector, rewritten=True, dense=True).shape for sector in (0, 1)]
    return dict(ensemble_size=3, _explicit_axes=axes, _path_visit_options=[[5, 6, 0], [4, 5, 1], [3, 4, 0]],
                _explicit_orders=[list(range(sizes[k % 2][axis]))[::-1] for k, axis in enumerate(axes)])


def published_state(decoder, correction, *rows: str) -> tuple:
    """What a single shot publishes: its correction, the selection's fields and the named posterior rows as bytes, so
    that ``-0.0`` and NaN payloads show.
    """
    return (
        np.asarray(correction, dtype=np.uint8).tobytes(), decoder.iter, decoder.converged,
        getattr(decoder, "bp_converged", None), decoder.last_selected_member, decoder.last_selected_axis,
        decoder.last_candidate_count, decoder.last_converged_member_mask,
        *(np.asarray(getattr(decoder, row), dtype=np.float32).tobytes() for row in rows))


def weighted_syndromes(pcm, shots: int, weight: Any, seed: Any):
    """The syndromes of ``shots`` errors of ``weight`` bits each (or of a weight a shot), with the errors; ``seed`` may
    be a generator."""
    rng = np.random.default_rng(seed)
    bit_count = pcm.shape[1]
    errors = np.zeros((shots, bit_count), dtype=np.uint8)
    for error, size in zip(errors, np.broadcast_to(weight, shots)):
        error[rng.choice(bit_count, size=size, replace=False)] = 1
    return ((errors @ pcm.T) & 1).astype(np.uint8), errors


def uniform_llrs(bit_count: int, shots: int, dtype, seed: int):
    """``shots`` rows of LLRs drawn uniformly from [-4, 4)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-4.0, 4.0, size=(shots, bit_count)).astype(dtype)


def parent_syndrome(model: Any, bits: np.ndarray) -> np.ndarray:
    """Independent syndrome of an input-space correction from the retained parents."""
    s = np.zeros(model.detector_count, dtype=np.uint8)
    for j in np.flatnonzero(bits):
        for d in model.parents[j].detectors:
            s[d] ^= 1
    return s


def tied_priors(bits: int, seed: int = 11) -> np.ndarray:
    """Tied and signed-zero LLRs among ordinary ones."""
    rng = np.random.default_rng(seed)
    llrs = rng.choice([0.75, 1.5, 1.5, 2.25, 3.0, 4.5], size=bits)
    llrs[::9] = 0.0
    llrs[4::9] = -0.0
    llrs[7::13] = -1.25
    return llrs.astype(np.float64)


def all_syndromes(checks: int = 4) -> np.ndarray:
    """Every syndrome of ``checks`` checks, a row each."""
    return ((np.arange(1 << checks)[:, None] >> np.arange(checks)) & 1).astype(np.uint8)


def mixed_syndromes(pcm: np.ndarray, shots: int, seed: int = 3,
                    in_image: bool = False) -> np.ndarray:
    """Sampled, random (unless ``in_image``) and all-zero syndrome rows."""
    rng = np.random.default_rng(seed)
    errors = (rng.random((shots, pcm.shape[1])) < 0.04).astype(np.uint8)
    rows = (errors @ pcm.T % 2).astype(np.uint8)
    if not in_image:
        rows[1::5] = rng.integers(0, 2, size=rows[1::5].shape, dtype=np.uint8)
    rows[2::3] = 0
    return np.ascontiguousarray(rows)


def bp_batch_outputs(decoder, rows, threads):
    """The corrections and the logical rows of one batch, each with its iteration counts."""
    bits, iters = decoder.batch_decode_correction(rows, num_threads=threads, details=True)
    iters = iters.iterations
    logical, logical_iters = decoder.batch_decode(rows, num_threads=threads, details=True)
    logical_iters = logical_iters.iterations
    return (np.asarray(bits).copy(), np.asarray(iters).copy(),
            np.asarray(logical).copy(), np.asarray(logical_iters).copy())


def assert_same_arrays(actual, expected):
    """Both tuples hold the same number of equal arrays."""
    for left, right in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(left, right)


def wide_wave_pcm(
    checks: int = 160, bits: int = 6144, strides: Any = (0, 5, 11)
) -> np.ndarray:
    """A matrix whose vertical layers are wide enough for the wave kernel, which asks for twice the vector width.

    The bits of a row need different layers, so a layer has about ``bits / max check degree`` bits; the banded support
    keeps the degrees equal.
    """
    pcm = np.zeros((checks, bits), dtype=np.uint8)
    for bit in range(bits):
        for stride in strides:
            pcm[(bit + stride) % checks, bit] = 1
    return pcm


# The serial ensemble ---------------------------------------------------------------------------------------------------


def node_lane_backends() -> tuple:
    """The node-lane backends, whose lanes are check rows. tests/bp/test_backend_cap_execution.py holds which one runs.
    """
    return (
        ldpc._core.SerialEnsembleBackend.Avx512NodeLane,
        ldpc._core.SerialEnsembleBackend.Avx2NodeLane,
        ldpc._core.SerialEnsembleBackend.NeonNodeLane,
    )


# Without the AVX-512 node lane a single f32 shot runs the AVX2 edge kernel at width 8, with the same bytes.
AVX512_NODE_LANE_ABSENT = (
    "the required SIMD ISA is unavailable to the node-lane backend in this process "
    "(the CPU lacks it or LDPC_SIMD_BACKEND caps it)"
)


def f32_node_lane_object() -> str | None:
    """The f32 node lane of this process: ``'avx512'``, ``'avx2'``, ``'neon'`` or ``None``, from the extension's own
    probes, so a process cap counts.
    """
    if is_neon_build():
        return "neon" if ldpc.simd_backend() == "neon" else None
    probes = ldpc._core._route_object_probes()
    if probes.get("serial_ensemble_nodelane_avx512", (False, False))[1]:
        return "avx512"
    if probes.get("serial_ensemble_nodelane_avx2", (False, False))[1]:
        return "avx2"
    return None


def f32_node_lane_backend() -> Any:
    """The ``SerialEnsembleBackend`` of ``f32_node_lane_object()``, or ``None``."""
    return {
        "avx512": ldpc._core.SerialEnsembleBackend.Avx512NodeLane,
        "avx2": ldpc._core.SerialEnsembleBackend.Avx2NodeLane,
        "neon": ldpc._core.SerialEnsembleBackend.NeonNodeLane,
    }.get(f32_node_lane_object())


def batch_one_route(counters: Any) -> str:
    """The f32 route that a layered ``Auto`` decode of one shot ran.

    ``'node_lane'``, or ``'avx2_edge'`` where AVX-512 is absent, after checking the reason and width 8. A scalar cap
    or another backend skips; an AVX-512 process that declines the node lane fails.
    """
    if counters["selected_backend"] in node_lane_backends():
        return "node_lane"
    reason = counters["node_lane_decline_reason"]
    process = ldpc.simd_backend()
    if process == "avx2":
        assert reason in ("", AVX512_NODE_LANE_ABSENT), reason
        assert counters["selected_backend"] is ldpc._core.SerialEnsembleBackend.Avx2, (
            "the AVX2-host batch-one witness is the Avx2 edge kernel, not "
            f"{counters['selected_backend']}"
        )
        assert counters["selected_vector_width"] == 8
        return "avx2_edge"
    if process == "scalar":
        pytest.skip(
            "LDPC_SIMD_BACKEND caps this process to the scalar backend: no "
            "vector object runs a batch-one shot"
        )
    assert process != "avx512", (
        f"the AVX-512 node lane declined the admitting layered fixture: {reason!r}"
    )
    pytest.skip(f"no batch-one vector witness is defined for a {process!r} host")


def is_neon_build() -> bool:
    """True when this process's SIMD objects are the 128-bit NEON ones."""
    return ldpc.simd_backend() == "neon"


#: Why a value frozen from Stim's seeded inputs is asserted on x86-64 with Stim 1.16 only, and not with its wheels for Intel Macs.
FROZEN_STIM_INPUTS_REASON = (
    "frozen from Stim 1.16's seeded samples and detector error model as drawn on x86-64; other architectures, other "
    "Stim releases and Stim's wheels for Intel Macs draw differently (measured on arm64 and with Stim 1.15)"
)


def frozen_stim_inputs_hold() -> bool:
    """Whether Stim draws the samples and models from which the frozen values were made.

    They were recorded on x86-64 with Stim 1.16. Another architecture, system, release or build draws other samples
    from a seed and rounds some probabilities differently. A small draw tells them apart. A test with nothing else to
    assert skips (``skip_unless_frozen_stim_inputs_hold``).
    """
    try:
        import stim
    except ImportError:
        return False
    if platform.machine() not in ("x86_64", "AMD64") or stim.__version__.split(".")[:2] != ["1", "16"]:
        return False
    circuit = stim.Circuit.generated("repetition_code:memory", distance=3, rounds=3, before_round_data_depolarization=0.2)
    draw = circuit.compile_detector_sampler(seed=5).sample(64, bit_packed=True)
    return hashlib.sha256(draw.tobytes()).hexdigest()[:16] == "7be5b4349254d613"


def skip_unless_frozen_stim_inputs_hold() -> None:
    """Skip, where Stim draws other inputs, a test whose every assertion reads a value frozen from those Stim inputs."""
    if not frozen_stim_inputs_hold():
        pytest.skip(FROZEN_STIM_INPUTS_REASON)


def node_lane_width(precision: str = "f32") -> int:
    """The node lane's lanes: on x86 16 for f32, i16 and i8 and 8 for f64; on AArch64 4 for f32 and i8, 2 for f64, 8 for
    i16.
    """
    if is_neon_build():
        return {"f32": 4, "f64": 2, "i16": 8, "i8": 4}[precision]
    return {"f32": 16, "f64": 8, "i16": 16, "i8": 16}[precision]


# The CUDA runtime's texts for a host without a usable device or driver.
_CUDA_UNAVAILABLE = ("no cuda-capable device", "driver version is insufficient", "busy or unavailable")


def cuda_unavailable() -> str | None:
    """Why this build or host runs no CUDA decoder, or None where it does."""
    if "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"]:
        return "this build carries no CUDA backend"
    try:
        ldpc.BpDecoder(np.array([[1, 1]], np.uint8), channel_probs=0.1, max_iterations=1, backend="cuda")
    except (RuntimeError, ValueError) as error:
        if any(text in str(error).lower() for text in _CUDA_UNAVAILABLE):
            return str(error)
        raise
    return None


def skip_without_cuda(backend: str = "cuda") -> None:
    """Skip a case on ``backend='cuda'`` where this build or host runs no CUDA decoder."""
    if backend == "cuda" and (reason := cuda_unavailable()):
        pytest.skip(reason)


def sector_cuda_owner(model: Any, **options: Any) -> Any:
    """A CUDA ``SectorDecoder``, or a skip where this build or host has none."""
    from ldpc.sector import _SectorDecoder as SectorDecoder

    skip_without_cuda()
    return SectorDecoder(model, backend="cuda", **options)


def split_launch(decoder: Any, first: int) -> int:
    """The most shots of the first CUDA launch of ``decoder`` that starts every path at once, where one shot more lets the
    paths after the ``first`` wait (``voting_paths``), or 0 where the chunk admits no such launch or the device states no
    capacity."""
    native = decoder._native
    fillings = 2 if sum(decoder._model.sector_matrix(sector).nnz for sector in (0, 1)) > 20000 else 8  # kLongTaskEntries
    limit = fillings * native._bounded_exchange_tasks // (decoder.ensemble_size - first)
    return limit if 0 < limit < native.options["chunk_shots"] else 0


def ragged_matrix(degrees: Any, bits: int, seed: Any) -> np.ndarray:
    """A random matrix with ``degrees[row]`` ones in each row. ``seed`` is a number or a generator."""
    rng = np.random.default_rng(seed)
    matrix = np.zeros((len(degrees), bits), dtype=np.uint8)
    for row, degree in enumerate(degrees):
        matrix[row, rng.choice(bits, size=degree, replace=False)] = 1
    return matrix


def fixed_degree_matrix(checks: int, bits: int, degree: int, seed: Any) -> np.ndarray:
    """A random matrix with ``degree`` ones a row, and one more in a random row for each column left empty. ``seed`` is a
    number or a generator."""
    rng = np.random.default_rng(seed)
    matrix = ragged_matrix([degree] * checks, bits, rng)
    for column in np.flatnonzero(~matrix.any(axis=0)):
        matrix[int(rng.integers(checks)), column] = 1
    return matrix


def uniform_syndromes(rng: Any, check_count: int, count: int) -> list[list[int]]:
    """``count`` syndromes of ``check_count`` bits, each bit set with probability one half."""
    return [rng.integers(0, 2, check_count, dtype=np.uint8).tolist() for _ in range(count)]


def satisfies(matrix: np.ndarray, correction: Any, syndrome: Any) -> bool:
    """Whether a correction gives the syndrome."""
    return np.array_equal(matrix.astype(np.int64) @ np.asarray(correction, dtype=np.int64) % 2,
                          np.asarray(syndrome, dtype=np.int64))


def shared_bit_matrix(degree: int) -> np.ndarray:
    """One bit shared by ``degree`` checks, each with a second bit of its own."""
    return np.hstack([np.ones((degree, 1), np.uint8), np.eye(degree, dtype=np.uint8)])


def four_checks_a_bit() -> np.ndarray:
    """Eight checks and sixteen bits of four checks each, whose messages grow at every iteration."""
    rng = np.random.default_rng(5)
    matrix = np.zeros((8, 16), np.uint8)
    for column in range(16):
        matrix[rng.choice(8, size=4, replace=False), column] = 1
    return matrix


def chain_problem() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Four checks on five bits in a chain, its priors and all sixteen syndromes."""
    matrix = np.eye(4, 5, dtype=np.uint8) + np.eye(4, 5, 1, dtype=np.uint8)
    syndromes = np.array([[i >> bit & 1 for bit in range(4)] for i in range(16)], dtype=np.uint8)
    return matrix, np.linspace(.03, .19, 5), syndromes


def posteriors_of(backend: str) -> dict[str, bool]:
    """The keyword a CUDA decoder needs to keep its posteriors; the CPU's keep them unasked."""
    return dict(collect_posteriors=True) if backend == "cuda" else {}


def csr_pcm(matrix: np.ndarray) -> Any:
    """A dense binary matrix as an ``ldpc.PCM``, the columns of each row ascending."""
    rows, columns = np.nonzero(matrix)
    pointers = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=matrix.shape[0]))])
    return ldpc.PCM(*matrix.shape, pointers.tolist(), columns.tolist())


def dense_pcm(pcm: Any) -> np.ndarray:
    """A CSR matrix (``check_count``, ``bit_count``, ``csr_ptr``, ``csr_ind``), dense."""
    result = np.zeros((pcm.check_count, pcm.bit_count), np.uint8)
    ptr, ind = list(pcm.csr_ptr), list(pcm.csr_ind)
    for row in range(pcm.check_count):
        result[row, ind[ptr[row]:ptr[row + 1]]] = 1
    return result


def narrow_cross_shot_width(precision: str = "f32") -> int:
    """The narrow cross-shot width of this build: the 256-bit object's lane
    count on x86, the 128-bit object's on AArch64."""
    if is_neon_build():
        return {"f32": 4, "f64": 2, "i16": 8}[precision]
    return {"f32": 8, "f64": 4, "i16": 16}[precision]


def cross_shot_widths(precision: str = "f32") -> tuple:
    """Every lane count a cross-shot object of this build can publish."""
    if is_neon_build():
        return (narrow_cross_shot_width(precision),)
    return {"f32": (8, 16), "f64": (4, 8), "i16": (16, 32)}[precision]


def route_name(counters: Any) -> str:
    """The backend and the lanes that ran, as ``'Avx2 w8'``."""
    return f"{str(counters['selected_backend']).split('.')[-1]} w{int(counters['selected_vector_width'])}"


def ran_node_lane(counters: Any, precision: str = "f32") -> bool:
    """Whether the call ran a node lane at its own width. Width sixteen alone is also the AVX-512 tile's."""
    return (counters["selected_backend"] in node_lane_backends()
            and counters["selected_vector_width"] == node_lane_width(precision))


def simd_backend_widths() -> dict[Any, int]:
    """The lanes of each SIMD backend. The width depends on CPU, cap and call, so a test names the width that ran and not
    a backend.
    """
    return {
        ldpc._core.SerialEnsembleBackend.Avx2: 8,
        ldpc._core.SerialEnsembleBackend.Avx512: 16,
        # The 128-bit AArch64 object: four float32 shots per register, on
        # the direct family and on the ensemble's own cross-shot tiles.
        ldpc._core.SerialEnsembleBackend.Neon: 4,
    }


@functools.cache
def simd_selection() -> tuple:
    """``(backend, vector_width)`` of ``Force`` on a small batch here, ``(Scalar, 1)`` without a vector backend."""
    try:
        decoder = __getattr__("EnsembleBpDecoder")(
            hamming74_pcm(), channel_probs=0.1, ensemble_size=2, correction_limit=1, max_iterations=2,
            collect_statistics=True, _simd_mode=ldpc._core.SerialEnsembleSimdMode.Force)
    except RuntimeError as error:
        if "unavailable" in str(error) or "disabled" in str(error):
            return ldpc._core.SerialEnsembleBackend.Scalar, 1
        raise
    decoder.batch_decode(np.ones((8, 3), dtype=np.uint8), num_threads=1)
    return decoder.counters["selected_backend"], decoder.counters["selected_vector_width"]


def simd_backend() -> Any:
    return simd_selection()[0]


def simd_width() -> int:
    return simd_selection()[1]


def simd_backend_at_width(width: int) -> Any:
    """The cross-shot backend that owns ``width``. The width depends on the call's shape, so it comes from the call's
    counters.
    """
    if width == simd_width():
        return simd_backend()
    for backend, lanes in simd_backend_widths().items():
        if lanes == width:
            return backend
    return ldpc._core.SerialEnsembleBackend.Scalar


def tile_width() -> int:
    """The lanes of a tile under ``Force``; on a build without a backend the narrowest tile, which the arithmetic of the
    tests needs.
    """
    width = simd_width()
    return width if width > 1 else 8


def tiles(shots: int, width: int | None = None) -> int:
    """The tiles of ``shots`` shots at one width, the partial last one included. The default is the width of a small
    call; pass ``selected_vector_width`` where a call may be wider.
    """
    lanes = tile_width() if width is None else width
    return (shots + lanes - 1) // lanes


def nested_member_pcm() -> np.ndarray:
    """Small full-rank PCM with at least eight schedules on either axis."""
    return np.vstack(
        [
            hamming74_pcm(),
            np.asarray([[1, 0, 0, 0, 0, 0, 0]], dtype=np.uint8),
        ]
    )


def layered_pcm() -> np.ndarray:
    """A PCM with L = 4 horizontal layers: room for 4! = 24 layer orders."""
    return np.asarray(
        [
            [1, 1, 0, 0, 0, 0, 1, 0, 0],
            [0, 1, 1, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 1, 1, 0],
            [1, 0, 0, 0, 1, 0, 0, 1, 1],
            [0, 0, 1, 0, 0, 0, 1, 0, 1],
        ],
        dtype=np.uint8,
    )


def affinity_cores(cpus):
    """Group available Linux CPU ids by physical core, keeping partial sibling sets."""
    cores = {}
    for cpu in sorted(cpus):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        try:
            siblings = path.read_text().strip()
        except OSError:
            return []
        if not siblings:
            return []
        # Linux reports the same list on every sibling, even if the process
        # only has one of them. Use it as a key and keep only allowed CPUs.
        cores.setdefault(siblings, []).append(cpu)
    return list(cores.values())


def runtime_worker_ceiling() -> int:
    """The most workers a call gets here, from the library's own reading of CPU affinity."""
    return max(1, int(ldpc._core._runtime_cpu_budget()[0]))


def openmp_runtime() -> Any:
    """The OpenMP runtime that the extension links, as a ``ctypes`` library. On Windows it is a DLL beside the extension.
    """
    extension = Path(ldpc._core.__file__)
    beside = sorted(extension.parent.glob("*omp*.dll")) if os.name == "nt" else []
    return ctypes.CDLL(str(beside[0] if beside else extension))


def available_cpus() -> int:
    """The logical CPUs this process may use."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def omp_worker_budget() -> int:
    """``omp_get_max_threads()`` of the linked runtime, which the ensemble's gates read. They do not read the thread
    limit. Without OpenMP the first level of ``OMP_NUM_THREADS``, else the affinity.
    """
    try:
        runtime = openmp_runtime()
        max_threads = runtime.omp_get_max_threads
    except (AttributeError, OSError):
        configured = os.environ.get("OMP_NUM_THREADS", "").split(",", 1)[0]
        configured = configured.strip()
        if configured.isdecimal() and int(configured) > 0:
            return int(configured)
        if hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
        return max(1, os.cpu_count() or 1)
    max_threads.argtypes = []
    max_threads.restype = ctypes.c_int
    return max(1, max_threads())


def omp_thread_limit() -> int:
    """``omp_get_thread_limit()`` of the linked runtime. The gates do not read it, but it narrows the width that a team
    is granted.
    """
    try:
        runtime = openmp_runtime()
        thread_limit = runtime.omp_get_thread_limit
    except (AttributeError, OSError):
        limit = os.environ.get("OMP_THREAD_LIMIT", "").strip()
        if limit.isdecimal() and int(limit) > 0:
            return int(limit)
        return 2**31 - 1
    thread_limit.argtypes = []
    thread_limit.restype = ctypes.c_int
    return max(1, thread_limit())


def resolved_team_width(requested: int) -> int:
    """The team of a call that asks for ``requested`` workers: the least of request, host and OpenMP budget."""
    return max(1, min(requested, runtime_worker_ceiling(), omp_worker_budget()))


def skip_below_team_width(threads: int, *, needs: str) -> None:
    """:func:`skip_below_worker_floor` with the OpenMP budget. For tests of a route that needs a team; a test that also
    compares rows asserts the other route below the width.
    """
    skip_below_worker_floor(threads, needs=needs)
    budget = omp_worker_budget()
    if budget < threads:
        pytest.skip(
            f"{needs} needs {threads} workers; this process's OpenMP budget "
            f"is {budget} (OMP_NUM_THREADS), so the "
            "library runs the incumbent for the width rather than for the code"
        )


def skip_below_worker_floor(threads: int, *, needs: str) -> None:
    """Skip where the host gives fewer than the workers that the test needs, and name the need."""
    ceiling = runtime_worker_ceiling()
    if ceiling < threads:
        pytest.skip(
            f"{needs} needs {threads} workers; this host's runtime CPU budget "
            f"is {ceiling} logical CPUs, so the call is given fewer and the "
            "library declines for the shape rather than for the code"
        )


def skip_without_forced_simd() -> None:
    """Skip where no vector backend runs under ``Force``. For tests that build no decoder of their own; the others use
    :func:`force_or_skip`.
    """
    if simd_width() <= 1:
        pytest.skip(
            "forced serial-ensemble SIMD is unavailable in this build or CPU"
        )


@functools.cache
def _route_rows() -> list:
    return ldpc.capabilities()


def route_object_runs(*isas: str, built_only: bool = False, **fields: Any) -> bool:
    """Whether the library's route table lists a matching object that runs here (or, with ``built_only``, is compiled
    in). ``fields`` select by ``family``, ``precision``, ``route`` and ``axis``.
    """
    key = "compiled" if built_only else "runtime_available"
    return any(
        row[key] for row in _route_rows()
        if (not isas or row["isa"] in isas)
        and all(row[name] == value for name, value in fields.items())
    )


def sector_batch_deals_shots(precision: str) -> bool:
    """Whether every sector batch worker decodes whole shots as one call does: int16 on NEON."""
    return precision == "i16" and route_object_runs("neon")


def sector_few_shots_run_whole(decoder: Any, shots: int, threads: int) -> bool:
    """Whether a batch of ``shots`` non-zero shots under ``num_threads=threads`` runs whole shots for want of shots: int16
    on NEON, and int16 below two tiles a worker or three quarters of a tile on one (``sector_detail::tiles_staffed``). It
    has a worker a core, at most one a shot and within ``OMP_NUM_THREADS`` (``SectorDecoder::batch_team``)."""
    workers = ldpc._core._one_worker_a_core(min(threads or shots, shots, omp_worker_budget(), decoder.worker_cap))
    quarters = decoder.lane_width * (3 if workers < 2 else 8 * workers)
    return sector_batch_deals_shots(decoder.precision) or (
        decoder.precision == "i16" and decoder.lane_width > 1 and shots < quarters // 4)


def sector_tiles(precision: str) -> dict[str, int]:
    """The keyword that keeps every shot of a sector batch in its tile, where the work counters are the scalar body's.
    By default int16 hands shots to the single-shot route, with the same answers from fewer visits: all of them on
    NEON, elsewhere the last few of a tile."""
    widths = (("avx512", 16), ("avx2", 8), ("neon", 4))
    width = next((lanes for isa, lanes in widths if route_object_runs(isa)), 0) if precision == "i16" else 0
    return {"_force_lane_width": width} if width else {}


def sector_batch_lanes(decoder: Any) -> int:
    """The shots one worker of ``decoder``'s batches decodes at a time: one for int16 on NEON, else its tile's width."""
    return 1 if sector_batch_deals_shots(decoder.precision) else decoder.lane_width


def sector_in_turn_shots(decoder: Any, team: int) -> int:
    """The most shots that a batch without a thread count gives, one by one, to its path team of ``team`` workers."""
    least = 0 if sector_batch_deals_shots("i16") else decoder.ensemble_size - 1  # off NEON fewer shots than paths
    whole = decoder.precision == "i16" and omp_worker_budget() >= team  # else its workers take tiles
    return min(team * min(decoder.lane_width, 4), max(team, least) if whole else 4 * team)


def skip_without_route_object(needs: str, *isas: str, **fields: Any) -> None:
    """Skip a cell whose assertion is about an ISA object this build or CPU does not run."""
    if not route_object_runs(*isas, **fields):
        named = " ".join([*fields.values(), "/".join(isas)]).strip()
        pytest.skip(f"{needs} needs the {named} object; this build or CPU runs none")


def skip_without_int16_object(precision: str, axis: str = "horizontal") -> None:
    """Skip an int16 test where no int16 object runs on ``axis``. The other stores have scalar forms."""
    if precision == "i16":
        skip_without_route_object(
            f"the int16 {axis} ensemble store",
            family="ensemble", precision="i16", route="cross_shot", axis=axis)


def narrow_cross_shot_object_runs() -> bool:
    """Whether the narrow f32 cross-shot object (AVX2 or NEON) runs here, without which ``Auto`` does not adopt."""
    return route_object_runs(
        "avx2", "neon", family="ensemble", precision="f32", route="cross_shot",
        axis="horizontal")


def skip_without_narrow_cross_shot_object(needs: str) -> None:
    """Skip a cell that asserts ``Auto`` adopted the cross-shot route."""
    if not narrow_cross_shot_object_runs():
        pytest.skip(
            f"{needs} needs the narrow horizontal cross-shot object (AVX2 or "
            "NEON), which Auto requires; this build or CPU runs none"
        )


# The reason that an int16 ensemble publishes under a scalar cap, where it runs its scalar oracle.
INT16_SCALAR_ORACLE_REASON = "scalar cap: the int16 scalar oracle"


def process_scalar_capped() -> bool:
    """Whether ``LDPC_SIMD_BACKEND`` caps this process to scalar (``scalar`` or ``off``)."""
    return os.environ.get("LDPC_SIMD_BACKEND") in ("scalar", "off")


#: For a test whose subject is an int16 vector object: under a scalar cap the int16 store decodes on its scalar kernels.
needs_int16_vector_object = pytest.mark.skipif(
    process_scalar_capped(), reason="LDPC_SIMD_BACKEND caps this process to the scalar kernels: no int16 vector object runs")


#: Substrings identifying a missing-ISA ``Force`` refusal. The validator checks
#: configuration rules (member count, axis, precision) before capabilities, so
#: these markers skip only missing objects.
CAPABILITY_REFUSAL_MARKERS: tuple[str, ...] = (
    "unavailable",
    "disabled",
    # The float64 cross-shot route says it in its own words: "no float64
    # cross-shot SIMD object is usable on this runtime".
    "no float64 cross-shot SIMD object",
)


#: How a window and a CUDA decoder that solve the observables' sector alone refuse a correction (for ``pytest.raises``).
NO_CORRECTION = ("^with a window or on CUDA this decoder solves only what decides the logical flips, so it has no "
                 r'correction to give; build it as ldpc\.Vibe\(\.\.\., proof="syndrome"\)$')


# What the constructors say when an instruction set has no object here; other uses of "unavailable" do not match.
UNAVAILABLE_ISA_PHRASES: tuple[str, ...] = (
    " is unavailable to the ",
    " is unavailable in this process",
    " is unavailable in this build or CPU",
    " is unavailable on this CPU",
    "SIMD was disabled at compile time",
    # The float64 cross-shot route's own capability reason
    # (kHorizontalF64NoObjectReason): no f64 object on this build, CPU or cap.
    "no float64 cross-shot SIMD object is usable on this runtime",
    # A build that compiled no serial-ensemble object for this architecture.
    "no serial-ensemble SIMD backend was compiled",
    "no serial-ensemble SIMD object was compiled",
)


#: The binding's two refusals of a named ``backend='avx512'``
#: (``resolve_backend_request``): the CPU lacks the ISA, or this process's
#: LDPC_SIMD_BACKEND cap is set below it. Both are process capability limits.
BACKEND_CAP_REFUSAL_PHRASES: tuple[str, ...] = (
    "backend='avx512' is not available: this CPU does not provide ",
    "backend='avx512' exceeds this process's LDPC_SIMD_BACKEND cap ",
)


def is_unavailable_isa_refusal(message: str) -> bool:
    """Whether ``message`` refuses a missing ISA object, or a backend beyond the CPU or the process cap."""
    return any(phrase in message for phrase in UNAVAILABLE_ISA_PHRASES) or any(
        phrase in message for phrase in BACKEND_CAP_REFUSAL_PHRASES
    )


@functools.cache
def int16_store_available() -> bool:
    """Whether this build and CPU run the int16 serial-ensemble object: the forced cross-shot route's sibling."""
    try:
        ldpc._EnsembleBpDecoder([[1, 1, 0], [0, 1, 1]], channel_probs=0.1, _simd_mode="Force")
    except RuntimeError as error:
        if "unavailable" not in str(error) and "disabled" not in str(error):
            raise
        return False
    return True


@contextlib.contextmanager
def int16_store_or_skip():
    """Skip a step without the int16 object. It asks the host and the refusal, so a capable host never skips."""
    try:
        yield
    except RuntimeError as error:
        if "int16" in str(error) and is_unavailable_isa_refusal(str(error)) and not int16_store_available():
            pytest.skip(str(error))
        raise


def is_capability_refusal(error: BaseException) -> bool:
    """True when a ``Force`` refusal names an absent object, not a bad request."""
    message = str(error)
    return any(marker in message for marker in CAPABILITY_REFUSAL_MARKERS)


def force_or_skip(decoder_cls: Any, **kwargs: Any) -> Any:
    """Construct ``decoder_cls`` with ``Force``, skipping where unavailable."""
    try:
        return decoder_cls(
            **kwargs,
            _simd_mode=ldpc._core.SerialEnsembleSimdMode.Force,
        )
    except RuntimeError as error:
        if is_capability_refusal(error):
            pytest.skip(str(error))
        raise


def force_is_available(**kwargs: Any) -> bool:
    """True when ``EnsembleBpDecoder(**kwargs)`` constructs under ``Force``."""
    try:
        __getattr__("EnsembleBpDecoder")(
            **kwargs,
            _simd_mode=ldpc._core.SerialEnsembleSimdMode.Force,
        )
    except RuntimeError as error:
        if is_capability_refusal(error):
            return False
        raise
    return True


def edge_object_witness() -> tuple:
    """``(backend, width)`` of the edge kernel, read from a decoder with one wide row; ``(Scalar, 1)`` without one."""
    probe = ldpc.BpDecoder(
        problem=np.ones((1, 32), dtype=np.uint8),
        channel_probs=np.full(32, 0.1),
        max_iterations=1,
        schedule=ldpc.BpSchedule.SerialHorizontalCheckwise,
    )
    width = int(probe._serial_horizontal_edge_simd_width)
    if width == 8:
        return ldpc._core.SerialEnsembleBackend.Avx2, 8
    if width == 4:
        return ldpc._core.SerialEnsembleBackend.Neon, 4
    return ldpc._core.SerialEnsembleBackend.Scalar, 1


def auto_policy_fixture() -> tuple:
    """Return a moderate graph at the conservative Auto work boundary."""
    size = 256
    pcm = np.zeros((size, size), dtype=np.uint8)
    for check in range(size):
        pcm[check, [(check + delta) % size for delta in (0, 1, 7, 31)]] = 1
    syndromes = np.empty((64, size), dtype=np.uint8)
    for shot in range(len(syndromes)):
        error = np.zeros(size, dtype=np.uint8)
        error[(shot * 17) % size] = 1
        syndromes[shot] = (pcm @ error) & 1
    kwargs = dict(
        problem=pcm,
        channel_probs=np.full(size, 0.05, dtype=np.float32),
        ensemble_size=4,
        correction_limit=2,
        max_iterations=4,
        seed=818,
        collect_statistics=True,
    )
    return pcm, syndromes, kwargs


# The parameter lists that several files share --------------------------------------------------------------------------

FLOATS = ("f32", "f64")
BP_CLASSES, OSD_CLASSES, LSD_CLASSES, BP_OSD_CLASSES, BP_LSD_CLASSES = (
    [at_precision(cls, precision) for precision in FLOATS]
    for cls in (ldpc.BpDecoder, ldpc.OsdDecoder, ldpc.LsdDecoder, ldpc.BpOsdDecoder, ldpc.BpLsdDecoder))
#: The same as ``(label, class)`` pairs, for tests that name the precision in their IDs.
OSD_DTYPES, LSD_DTYPES, BP_OSD_DTYPES, BP_LSD_DTYPES = (
    list(zip(FLOATS, classes)) for classes in (OSD_CLASSES, LSD_CLASSES, BP_OSD_CLASSES, BP_LSD_CLASSES))
SERIAL_SCHEDULES = [ldpc.BpSchedule.SerialVerticalBitwise, ldpc.BpSchedule.SerialHorizontalCheckwise]
#: Each schedule with the check updates it runs: both flooding schedules take the probability-ratio form too.
SUPPORTED_BP_PAIRS = [
    (getattr(ldpc.BpSchedule, schedule), getattr(ldpc.BpCheckUpdate, update))
    for schedule, updates in (
        ("Flooding", ("MinSum", "ProductSum", "ProductSumProbabilityRatios")),
        ("SingleScanFlooding", ("MinSum", "ProductSum", "ProductSumProbabilityRatios")),
        ("SerialVerticalBitwise", ("MinSum", "ProductSum")), ("SerialHorizontalCheckwise", ("MinSum", "ProductSum")))
    for update in updates]


def packed_logical(decoder: Any, syndromes_packed: Any, num_threads: int = 0) -> Any:
    """The rows of ``batch_decode(..., bit_packed=True)``: the logical predictions when the decoder has observables,
    the corrections without."""
    return decoder.batch_decode(syndromes_packed, num_threads=num_threads, bit_packed=True)


def batch_info(decoder: Any, syndromes: Any, num_threads: int | None = None, *, correction: bool = False,
               **kwargs: Any) -> tuple[Any, ...]:
    """A batch's ``(rows, iterations, converged, selected_member)``, from ``details=True``.

    On a repair class the third entry is whether a BP member converged, and a fifth marks the shots that were
    repaired.
    """
    method = decoder.batch_decode_correction if correction else decoder.batch_decode
    threads = {} if num_threads is None else {"num_threads": num_threads}  # a batch takes its thread count by keyword
    rows, details = method(syndromes, details=True, **threads, **kwargs)
    info = (rows, details.iterations, details.converged, details.selected_member)
    if hasattr(decoder, "last_used_lsd") or hasattr(decoder, "last_used_osd"):
        member = (details.selected_member >= 0).astype(np.uint8)
        info = (rows, details.iterations, member, details.selected_member,
                (details.selected_member == -1).astype(np.uint8))
    return info


def decode_info(decoder: Any, syndrome: Any, *, correction: bool = False) -> tuple[Any, ...]:
    """One shot's row with ``iter`` and BP convergence; an ensemble adds member, axis and candidate count, a repair class
    whether its solver ran.
    """
    row = decoder.decode_correction(syndrome) if correction else decoder.decode(syndrome)
    info: tuple[Any, ...] = (row, decoder.iter, getattr(decoder, "bp_converged", decoder.converged))
    if hasattr(decoder, "last_selected_member"):
        info += (decoder.last_selected_member, decoder.last_selected_axis, decoder.last_candidate_count)
        info += tuple(getattr(decoder, name) for name in ("last_used_lsd", "last_used_osd") if hasattr(decoder, name))
    return info


def rows_of(result: Any) -> np.ndarray:
    """The rows of a batch, with or without its details."""
    return np.asarray(result[0] if isinstance(result, tuple) else result, dtype=np.uint8)


def rows_and_routes(result: Any) -> tuple[Any, Any]:
    """``(rows, routes)`` of a sector-passing decoder's ``batch_decode*(..., details=True)``."""
    rows, details = result
    return rows, details.route


def rows_and_flags(result: Any) -> tuple[Any, Any]:
    """``(rows, proof flags)`` of a window decoder's ``batch_decode*(..., details=True)``."""
    rows, details = result
    return rows, details.converged


def row_and_flag(batch: Any, syndrome: Any, **options: Any) -> tuple[Any, bool]:
    """One shot as a batch of one: its row and its proof flag. ``batch`` is a bound ``batch_decode`` or
    ``batch_decode_correction``.
    """
    rows, details = batch(np.asarray(syndrome)[None, :], details=True, **options)
    return rows[0], bool(details.converged[0])


def rows_and_status(result: Any) -> tuple[Any, Any]:
    """``(rows, routes or proof flags)`` of ``batch_decode*(..., details=True)``: the routes of a sector-passing
    decoder, the proof flags of a window decoder."""
    rows, details = result
    return rows, details.converged if details.route is None else details.route


def rows_and_iterations(result: Any) -> tuple[Any, Any]:
    """``(rows, BP iterations)`` of a decoder's ``batch_decode*(..., details=True)``."""
    rows, details = result
    return rows, details.iterations


def work_counters(decoder: Any) -> dict[str, Any]:
    """The counters of a sector-passing decoder without the reused counts. In a batch on several threads those two
    depend on which worker fills an entry of the shared table of first visits first."""
    return {key: value for key, value in decoder.counters.items() if not key.startswith("reused_")}


def single_shot_workers(threads: int) -> set[int]:
    """The numbers of workers that may run one shot's paths where ``threads`` are asked for: that number, and on Apple
    silicon the fast cores alone, which take a short shot (``SectorDecoder::shot_team``)."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return {threads}
    read = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.perflevel0.logicalcpu"], capture_output=True, text=True)
    fast = int(read.stdout or 0)
    return {threads, min(threads, fast)} if fast > 1 else {threads}


def l3_domain_core_counts() -> list[int] | None:
    """The physical cores of this process in each L3 domain, smallest first (``None`` where sysfs does not say); on Apple
    silicon the fast cores of one L2.

    A sector path split adds helpers only within the calling thread's domain (``SectorDecoder::split_helpers``), so
    with domains of different sizes either answer is right.
    """
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        read = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.perflevel0.cpusperl2"], capture_output=True, text=True)
        return [int(read.stdout)] if read.returncode == 0 else None
    try:
        cpus = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return None
    domains: dict[str, set[str]] = {}
    for cpu in cpus:
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        try:
            caches = [c for c in (base / "cache").glob("index*") if (c / "level").read_text().strip() == "3"]
            if not caches:
                return None
            domain = (caches[0] / "shared_cpu_list").read_text().strip()
            core = (base / "topology" / "thread_siblings_list").read_text().strip()
        except OSError:
            return None
        domains.setdefault(domain, set()).add(core)
    return sorted(len(cores) for cores in domains.values())


def live_packets(session, shots, plan, labels):
    """Push ``shots`` into a live session, each round only once the packet that is due needs it, and pop one packet a
    window: the packets, and the faults as (comparison, window, what), of a packet that comes after its last round or
    differs from ``plan`` in its number, its columns or its end."""
    packets, faults = [], []
    for index, window in enumerate(plan.windows):
        while not session.decode_ready():
            number = session.next_round
            assert number is not None, f"window {index} has every round and publishes nothing"
            if number >= window["end"] and ("deadline", index, "round") not in faults:
                faults.append(("deadline", index, "round"))
            rows = session.next_rows
            if not np.array_equal(rows, np.flatnonzero(np.asarray(labels) == number)):
                faults.append(("input", index, "rows"))
            session.push_round(number, np.ascontiguousarray(shots[:, rows]))
        packet = session.pop_committed()
        columns = np.asarray(window["columns"], np.int64)[np.asarray(window["commit_local_columns"], np.int64)]
        if (packet["window"], packet["final"]) != (index, index + 1 == len(plan.windows)):
            faults.append(("packet", index, "number"))
        if not np.array_equal(packet["columns"], columns):
            faults.append(("packet", index, "columns"))
        packets.append(packet)
    assert session.next_round is None and not session.decode_ready()
    return packets, faults


def drain(session, shots, plan, labels):
    """The live session of ``shots`` without corrections, every packet in time: (final logicals, flags, XOR of the
    logical deltas)."""
    packets, faults = live_packets(session, shots, plan, labels)
    assert not faults, faults
    assert all(packet["corrections"].shape == (0, len(packet["columns"])) for packet in packets)
    final, flags = session.finish()
    return final, flags, np.bitwise_xor.reduce([packet["logical_delta"] for packet in packets])
