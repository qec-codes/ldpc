"""Define the central decoders' keywords and refusals.

The constructors (``construct``) and generated docstrings (``classes``) share
the ``_KEYWORDS`` table. The resolvers in ``resolve`` map each option to the
corresponding native arguments.
"""
from __future__ import annotations

import contextlib
import re
from functools import wraps
from typing import Any, Iterable, Iterator, Mapping, NamedTuple

from . import problems as _problems
from .integer_formats import whole_number


#: Precision order in the class docstrings and support matrix.
_PRECISIONS = ("f32", "f64", "i16", "i8")

#: The BP iteration limit where a call omits ``max_iterations`` and no recipe names one.
#: Every door reads it through ``default_budget``.
MAX_ITERATIONS = 30


def default_budget(max_iterations: Any) -> Any:
    """Return ``max_iterations``, or ``MAX_ITERATIONS`` if ``None`` (0 stays 0)."""
    return MAX_ITERATIONS if max_iterations is None else max_iterations

#: Native spellings that would duplicate a central keyword. Finer controls,
#: such as per-member axes or cross-shot SIMD geometry, remain available.
_DUPLICATE_SPELLINGS = {
    "message_precision": "precision=",
    "message_frac_bits": "fractional_bits=",
    # The direct integer lane's native Q-format keywords.
    "frac_bits": "fractional_bits=",
    "quant_mag_bits": "precision=",
    "member_family": "layered=",
    # A CUDA owner's native message width: `precision=` names the format.
    "message_bits": "precision=",
    # A permutation is a partition into singleton layers.
    "bit_order": "layers=",
    "check_order": "layers=",
}

#: The BP classes that ``method=`` takes to ``Vibe``'s sector passing with one path, each with its repair.
SINGLE_REPAIRS = {"BpDecoder": None, "BpLsdDecoder": "lsd", "BpOsdDecoder": "osd"}
#: The public decoder classes.
PUBLIC_CLASSES = ("BpDecoder", "OsdDecoder", "LsdDecoder", "BpOsdDecoder", "BpLsdDecoder", "Vibe")
#: Those with a repair, which take ``repair_memory``.
REPAIRING = ("OsdDecoder", "LsdDecoder", "BpOsdDecoder", "BpLsdDecoder")
#: The keywords of the single classes that only a route reads.
_ROUTE_KEYWORDS = ("passes", "iterations_per_pass", "partition", "prior_policy", "hard_reweight_weight")


def names_route(owner: str, options: Mapping[str, Any]) -> bool:
    """Return True if *owner* is a BP class with ``method`` set to other than ``'full'``."""
    method = options.get("method")
    return owner in SINGLE_REPAIRS and method is not None and not (isinstance(method, str) and method == "full")


#: The decoder kinds with a repair: ``refinement`` names the refinement count on every one of them.
_REFINING_KINDS = ("lsd", "osd", "bp_lsd", "bp_osd", "ensemble_bp_lsd", "ensemble_bp_osd")


#: The public keywords that take an integer.
_INTEGERS = ("window", "commit", "rounds", "seed", "max_iterations", "ensemble_size", "refinement", "passes",
             "correction_limit", "bits_per_step", "device_id", "chunk_shots")
#: Those that take True or False alone (``layered`` has a third value).
_FLAGS = ("stop_at_first_valid_path", "repair_each_member", "collect_statistics", "collect_posteriors", "stream_chunks")


def refuse_other_numbers(cls: Any, options: Mapping[str, Any]) -> None:
    """Reject non-integer values for integer keywords of *cls*, and values other than ``True`` and ``False`` for its
    flags. Native bindings otherwise coerce ``True`` and ``'4'`` and report ``4.0`` as a signature mismatch."""
    own = getattr(cls, "_ldpc_keywords", (*_INTEGERS, *_FLAGS))
    for key in _INTEGERS:
        if options.get(key) is not None and key in own and whole_number(options[key]) is None:
            raise ValueError(f"{cls.__name__}: {key} must be an integer; got {options[key]!r}")
    for key in _FLAGS:
        if options.get(key) is not None and key in own and not isinstance(options[key], bool):
            raise ValueError(f"{cls.__name__}: {key} must be True or False; got {options[key]!r}")


def refuse_refinement_value(owner: str, options: Mapping[str, Any], kind: str) -> None:
    """Validate ``refinement`` on repair decoders of *kind* before native bindings check it using C++ field names.
    Rejects values outside ``[0, 1024]`` and positive values combined with ``_small_cluster_enum_max_bits`` on LSD."""
    from .ensemble_checks import REFINEMENT_MAX

    limit = REFINEMENT_MAX
    value = options.get("refinement")
    if kind not in _REFINING_KINDS or value is None:
        return
    if not 0 <= value <= limit:
        raise ValueError(f"{owner}: refinement must be in [0, {limit}]; got {value}")
    enumeration = options.get("_small_cluster_enum_max_bits")
    if "lsd" in kind and value > 0 and (whole_number(enumeration) or 0) > 0:
        raise ValueError(f"{owner}: refinement does not combine with _small_cluster_enum_max_bits")


_ENGINE_LIMIT = re.compile(r"\brepair_(pool|workspace)_budget_bytes\b")


@contextlib.contextmanager
def repair_memory_words(options: Mapping[str, Any]) -> Iterator[None]:
    """Rewrite engine budget names to ``repair_memory`` in ``TypeError`` and ``ValueError`` messages, unless *options*
    passed the internal name directly."""
    try:
        yield
    except (TypeError, ValueError) as error:
        text = _ENGINE_LIMIT.sub("repair_memory", str(error))
        if (type(error) not in (TypeError, ValueError) or text == str(error)
                or any(_ENGINE_LIMIT.fullmatch(key.removeprefix("_")) for key in options)):
            raise
        raise type(error)(text) from error.__cause__


@contextlib.contextmanager
def in_the_name_of(name: str, owner: str) -> Iterator[None]:
    """Rewrite ``TypeError`` and ``ValueError`` messages starting with *owner* so they start with the public class
    *name*. For single BP classes, also rewrite ``axes='flooding'`` to ``schedule='Flooding'``."""
    try:
        yield
    except (TypeError, ValueError) as error:
        text, opening = str(error), owner
        if name in SINGLE_REPAIRS:
            text = text.replace("axes='flooding'", "schedule='Flooding'").replace("axes = flooding", "schedule='Flooding'")
            opening = "sector" if text.startswith("sector: ") else owner  # the native preparation's own opening
        if type(error) not in (TypeError, ValueError) or not text.startswith(opening):
            raise
        raise type(error)(name + text[len(opening):]) from None


#: Native keywords kept as private test hooks: oracle and research
#: controls the parity grids and the native suites set, and no user needs. Each is spelled with a leading underscore
#: (``_execution_policy=``), renamed to the native keyword before forwarding,
#: and read back through the native property of the same underscore name; the bare
#: spelling is refused as an unknown keyword, and the docstrings and
#: ``_KEYWORDS`` do not list them.
_PRIVATE_KEYWORDS = frozenset({
    "execution_policy",
    "simd_mode",
    "layered_colouring",
    "chunk_byte_budget",
    "tail_solver",
    "node_lane_mode",
    "vertical_wave_mode",
    "score_arithmetic",
    "require_schedule_diversity",
    "check_syndrome",
    "product_sum_offset",
    "product_sum_normalization",
    "product_sum_clamp",
    "syndrome_check_interval",
    "small_cluster_enum_max_bits",
    "candidate_tie_shift",
    "sticky_posterior",
})


#: Engine keywords that the public classes take only as private hooks (``Vibe(_warm=False)``): the engines behind
#: ``Vibe`` and the five single classes read the bare names, and the tests and studies build on those.
_HOOKS = frozenset({
    "min_sum_offset",
    "min_sum_clamp",
    "failure_aggregate",
    "stop_at_first_valid",
    "interface_rule",
    "direction",
    "local_check_interval",
    "intervisit_repair",
    "warm",
    "llr_cap",
    "path_refill",
    "members",
    "convergence_check",
    "window_chunk_shots",
    "use_cuda_graph",
    "cooperative_threads",
    "node_lane_mode",
    "lsd_local_columns",
    "lsd_local_rows",
    "lsd_overflow_slots",
    "repair_device_headroom_bytes",
    "repair_pool_budget_bytes",
    "repair_workspace_budget_bytes",
})


def take_hooks(name: str, options: dict[str, Any]) -> None:
    """Reject bare ``_HOOKS`` names in *options* for *name*, strip the leading underscore from private hook names in
    place, and drop hooks set to ``None``. Leave ``_node_lane_mode`` underscored for matrix engines (``sector_hooks``
    renames it for sector passing)."""
    for key in options:
        if key in _HOOKS:
            raise TypeError(f"{name}() got an unexpected keyword '{key}'")
    for key in [key for key in options if key[:1] == "_" and key[1:] in _HOOKS and key != "_node_lane_mode"]:
        value = options.pop(key)
        if value is not None:
            options[key[1:]] = value


def take_repair_memory(name: str, options: dict[str, Any], backend: Any) -> None:
    """Validate ``repair_memory`` and map it in place to the engine budget hook for *backend*."""
    value = options.pop("repair_memory", None)
    if value is not None and (whole_number(value) is None or value < 0):
        raise ValueError(f"{name}: repair_memory= takes a number of bytes, an integer of at least 0; got {value!r}")
    if value:
        options["_repair_workspace_budget_bytes" if backend == "cuda" else "_repair_pool_budget_bytes"] = value


def with_hooks(constructor: Any) -> Any:
    """Allow calling *constructor* with bare ``_HOOKS`` names, adding underscores for public classes."""
    if getattr(constructor, "__name__", None) not in PUBLIC_CLASSES:
        return constructor

    def build(*args: Any, **options: Any) -> Any:
        return constructor(*args, **{"_" + key if key in _HOOKS else key: value for key, value in options.items()})
    return build


def sector_hooks(options: Mapping[str, Any]) -> dict[str, Any]:
    """Copy *options*, renaming ``_node_lane_mode`` to ``node_lane_mode``."""
    return {"node_lane_mode" if key == "_node_lane_mode" else key: value for key, value in options.items()}


def private_spellings(name: str, options: dict[str, Any], private: Iterable[str]) -> None:
    """Reject bare *private* keyword names on *name* and rename underscored ``_key`` entries to ``key`` in place."""
    private = frozenset(private)
    for key in [key for key in options if key in private]:
        raise TypeError(f"{name}() got an unexpected keyword '{key}'")
    for key in [key for key in options if key[:1] == "_" and key[1:] in private]:
        options[key[1:]] = options.pop(key)


class _Keyword(NamedTuple):
    """Hold the docstring entry for one public constructor keyword.

    ``default`` is the default text. ``None`` marks a required keyword and ``""`` one whose default is stated in the
    text. ``tier`` 1 goes under Parameters and 2 under Other Parameters. ``text`` is used for the single classes and
    ``vibe`` for ``Vibe``'s Other Parameters.
    """

    name: str
    type: str
    default: str | None
    tier: int
    text: str
    vibe: str | None = None


#: The keyword table: one row per public constructor keyword of the single classes on every backend, and those of ``Vibe``
#: that its own docstring leaves to it. A class lists a row when it takes the keyword (``classes._class_keywords``), and its
#: lanes' own signatures give the line that names them. ``tests/interface/test_keyword_table.py`` holds the table to the
#: native signatures in both directions.
_KEYWORDS: tuple[_Keyword, ...] = (
    _Keyword("problem", "PCM, array_like, stim.Circuit, stim.DetectorErrorModel or SectorModel", None, 1,
             "Check matrix of shape (check_count, bit_count) with one column per possible error, or a circuit or "
             "detector error model with its own probabilities and observables."),
    _Keyword("method", "{'full', 'sector_passing'}", "'full'", 1,
             "``'full'`` decodes the whole matrix. ``'sector_passing'`` runs one path of ``ldpc.Vibe`` on a circuit, "
             "detector error model or SectorModel with this class's repair and ``Vibe`` defaults, returning that "
             "decoder."),
    _Keyword("passes", "int", "", 1,
             "Number of passes for ``method='sector_passing'``, one sector per pass. Defaults to 3, or 4 when both "
             "sectors carry observables and are decoded together. Any value but 3 also needs ``iterations_per_pass`` "
             "or ``max_iterations``."),
    _Keyword("iterations_per_pass", "ordered iterable of int", "", 1,
             "BP iteration limit per pass for ``method='sector_passing'``. Defaults to ``[1, 2, 4]`` or "
             "``[1, 2, 4, 2]``, and its length sets ``passes``. Pass either this or ``max_iterations``."),
    _Keyword("partition", "sequence of int, mapping or callable", "", 1,
             "Custom split for ``'sector_passing'`` assigning each detector to sector 0 or 1, as a list or a function "
             "of its index and coordinates. Inferred from the circuit when omitted."),
    _Keyword("prior_policy", "{'feedback', 'hard_reweight'}", "", 1,
             "Information passed from the other sector with ``method='sector_passing'``. Use ``'feedback'`` (default) "
             "for its beliefs or ``'hard_reweight'`` for its solved faults."),
    _Keyword("hard_reweight_weight", "float", "", 1,
             "Weight given to the other sector's solution when ``prior_policy='hard_reweight'``, above 0 and up to 1. "
             "Defaults to 0.75, and 1 trusts it fully."),
    _Keyword("channel_probs", "float or array_like of float, shape (bit_count,)", "", 1,
             "Error probability per bit, or one value for all bits. Pass this or ``channel_llrs`` for a matrix."),
    _Keyword("channel_llrs", "array_like of float, shape (bit_count,)", "", 1,
             "Prior log-likelihood ratios log((1 - p) / p) instead of ``channel_probs``. Positive values favour "
             "bit 0."),
    _Keyword("max_iterations", "int", "", 1,
             f"Maximum BP iterations per shot, {MAX_ITERATIONS} by default. With repair, 20 is usually enough. 0 "
             "skips BP. With ``method='sector_passing'``, this sets the limit for every pass (at least 1). "
             "If omitted, passes use 1, 2 and 4 iterations."),
    _Keyword("precision", "{precisions}", "", 1,
             "Number format for BP messages. Defaults to ``'f32'``, or ``'i16'`` (the fastest format) for "
             "``method='sector_passing'`` on the CPU. ``'i8'`` can speed up matrix batches. Integer formats require "
             "MinSum and can change predictions. See ``docs/quantization.md``."),
    _Keyword("schedule", "BpSchedule or str", "", 1,
             "BP update order. Update check by check (``'SerialHorizontalCheckwise'``, default), bit by bit "
             "(``'SerialVerticalBitwise'``) or all at once (``'SingleScanFlooding'``, ``'Flooding'``). With "
             "``method='sector_passing'``, ``'Flooding'`` requires ``max_iterations`` or ``iterations_per_pass``."),
    _Keyword("check_update", "BpCheckUpdate or str", "", 1,
             "Check update rule. Choose ``'MinSum'`` (default), the exact and slower ``'ProductSum'``, or "
             "``'ProductSumProbabilityRatios'`` (flooding only)."),
    _Keyword("layered", "bool", "", 1,
             "Group independent checks or bits so each group updates in parallel. Enabled by default on CUDA and with "
             "``method='sector_passing'``. Requires floating-point precision on a CPU matrix, and can change "
             "predictions.",
             vibe="Group independent checks or bits so each group updates in parallel. Enabled by default, except for "
                  "a matrix on the CPU."),
    _Keyword("layers", "sequence of sequences of int", "", 1,
             "Custom serial update order. Pass ``[[i] for i in order]``, or groups of checks (or bits on the vertical "
             "schedule) listing each index once."),
    _Keyword("backend", "{'auto', 'cpu', 'scalar', 'neon', 'avx2', 'avx512', 'cuda'}", "'auto'", 1,
             "``'auto'`` uses the best CPU instructions and ``'cuda'`` uses the GPU. The other values restrict the "
             "CPU instruction set."),
    _Keyword("logical_observables", "array_like, shape (logical_count, bit_count)", "", 1,
             "Observables of a matrix, one per row. When given, decoding returns logical flips and "
             "``decode_correction`` returns the correction."),
    _Keyword("fractional_bits", "int or 'auto'", "", 1,
             "Number of fractional bits for an integer format. More bits give a finer step and smaller range. "
             "``'auto'`` selects them from the probabilities using the same rule on CPU and CUDA."),
    _Keyword("detector_rounds", "array_like of int, shape (check_count,)", "", 1,
             "Round of each check for ``window``. Defaults to the third detector coordinate of a circuit or detector "
             "error model."),
    _Keyword("window", "int", "", 1,
             "Decode in sliding windows of this many rounds. At code distance ``d``, start with "
             "``window=(3 * d + 1) // 2, commit=d``."),
    _Keyword("commit", "int", "", 1,
             "Rounds committed per window, from 1 to ``window`` (half by default). The remaining rounds must cover "
             "the rounds spanned by any single fault."),
    _Keyword("rounds", "int", "", 1, "Total rounds when later rounds have no checks."),
    _Keyword("bits_per_step", "int", "1", 1, "Bits added to an LSD cluster at each growth step, at least 1.",
             vibe="Bits added to an LSD cluster at each growth step. Defaults to 1."),
    _Keyword("refinement", "int", "", 2,
             "Number of fault groups that repair may swap to improve its correction, from 0 to 1024. The default 0 "
             "keeps the initial repair solution at any order. A value of 32 costs little and is the default for "
             "``method='sector_passing'`` with LSD, which allows up to 4096 on the CPU."),
    _Keyword("osd_method", "{'OSD_0', 'OSD_E', 'OSD_CS'}", "'OSD_0'", 2,
             "Search after OSD-0 for positive ``osd_order=N`` (case-insensitive). ``'OSD_CS'`` tries each non-basis "
             "bit individually and every pair of the N likeliest, while ``'OSD_E'`` tries every subset of those N. "
             "Using only ``refinement`` is usually faster, and it changes little after ``'OSD_CS'``."),
    _Keyword("osd_order", "int", "0", 2,
             "Order N for ``osd_method``, at most 20 for ``'OSD_E'``. Set 0 to run only OSD-0. Positive orders "
             "require the CPU, ``'f32'`` or ``'f64'``, and no window. ``refinement`` then starts from the search's "
             "correction on every repaired shot."),
    _Keyword("lsd_method", "{'LSD_0', 'LSD_E', 'LSD_CS'}", "'LSD_0'", 2,
             "Search after LSD-0 for positive ``lsd_order=N`` (case-insensitive). In each cluster, ``'LSD_CS'`` tries "
             "each non-basis bit individually and every pair of the N likeliest, while ``'LSD_E'`` tries every subset "
             "of those N. On colour codes, ``refinement`` by itself usually fails less often. It also helps after "
             "this search."),
    _Keyword("lsd_order", "int", "0", 2,
             "Order N for ``lsd_method``, at most 20 for ``'LSD_E'``. Set 0 to run only LSD-0. Positive orders "
             "require the CPU, ``'f32'`` or ``'f64'``, and no window. ``refinement`` then starts from the search's "
             "correction in clusters where its faults' log((1 - p) / p) weights sum to at least 40."),
    _Keyword("correction_limit", "int", "", 1, "",
             vibe="Stop a shot once this many members solve it and keep the likeliest solution. On a matrix, the "
                  "default is 1 for up to two members and all members otherwise. Sector passing uses no limit."),
    _Keyword("min_sum_normalization", "float", "1.0", 2,
             "Scaling factor for min-sum messages, in (0, 1]. Unused by product-sum rules. Defaults to 0.875 for "
             "``method='sector_passing'``, which also reduces failures on a classical code and, with repair, on a "
             "whole circuit matrix or one sector of a superdense or bivariate bicycle code. Keep 1.0 on one sector "
             "of a surface code."),
    _Keyword("repair_memory", "int", "", 2,
             "Repair memory limit in bytes for CPU workers or GPU working memory. Chosen automatically when omitted "
             "or 0.",
             vibe="Repair memory limit in bytes for CPU workers (only on a whole matrix) or GPU working memory. Chosen "
                  "automatically when omitted or 0."),
    _Keyword("collect_statistics", "bool", "False", 2, "Fill the detailed work counters.",
             vibe="Fill the detailed work counters of a matrix decoder. Defaults to False."),
    _Keyword("device_id", "int", "0", 2, "GPU device index.",
             vibe="GPU device index. Defaults to 0."),
    _Keyword("chunk_shots", "int", "0", 2, "Shots decoded on the GPU at once. Set 0 to choose from free memory.",
             vibe="Shots decoded on the GPU at once. Chosen from free memory if omitted or 0."),
    _Keyword("collect_posteriors", "bool", "False", 2, "Copy the posteriors back from the GPU.",
             vibe="Copy the posteriors back from the GPU. Defaults to False."),
    _Keyword("stream_chunks", "bool", "True", 2, "Send the next chunk to the GPU while the current one is decoded.",
             vibe="Send the next chunk to the GPU while the current one is decoded. Enabled by default, except on "
                  "sector passing."),
    _Keyword("llr_history", "{'final', 'round_minimum'}", "", 2,
             "BP beliefs passed to repair. Use each bit's minimum across iterations (``'round_minimum'``, default) or "
             "its final value (``'final'``, default for ``'ProductSumProbabilityRatios'``).",
             vibe="BP beliefs passed to repair. Use each bit's minimum across iterations (``'round_minimum'``, "
                  "default) or its final value (``'final'``)."),
    _Keyword("member_cutoff", "{'complete_round', 'arrival'}", "", 2, "",
             vibe="Members compared once ``correction_limit`` is reached. ``'complete_round'`` (matrix default) "
                  "compares all finishing that iteration. ``'arrival'`` takes the first to finish and can vary across "
                  "identical calls."),
    _Keyword("repair_each_member", "bool", "False", 2, "",
             vibe="If all members on a matrix fail, also repair each individually. Disabled by default, for CPU floats "
                  "only."),
    _Keyword("allow_approximate_math", "bool", "False", 2,
             "Allow approximate transcendentals in CUDA ProductSum, which can change decoded bits. Required to run "
             "ProductSum on CUDA."),
)

#: BP keywords omitted from standalone solver signatures and parameter lists.
_SOLVER_REFUSED = ("layered", "layers", "fractional_bits")

#: Suggestions for unknown keywords, shared by every route.
_LDPC2_KEYWORDS = {
    "error_rate": "pass channel_probs=",
    "error_channel": "pass channel_probs=",
    "max_iter": "pass max_iterations=",
    "bp_method": "pass check_update='MinSum' or 'ProductSum' to a single BP class",
    "ms_scaling_factor": "pass min_sum_normalization=",
    "serial_schedule_order": "pass schedule='SerialVerticalBitwise', layers=[[i] for i in order]",
    "random_serial_schedule": "pass schedule='SerialVerticalBitwise', layers=[[i] for i in order] for one permutation",
    "random_schedule_seed": "seed the permutation you pass as singleton layers",
    "omp_thread_count": "pass num_threads= to the batch call",
    "input_vector_type": "ldpc decodes syndromes only",
    **dict.fromkeys(("osd_method", "osd_order", "lsd_method", "lsd_order"), (
        "ldpc.BpOsdDecoder takes osd_method= and osd_order=, ldpc.BpLsdDecoder lsd_method= and lsd_order=, and every "
        "other class runs order 0; omit it")),
    "always_run_lsd": "decode with ldpc.LsdDecoder on the log_prob_ratios of a BpDecoder",
}


#: ldpc2's order keywords by the class that takes a positive order.
ORDER_KEYWORDS = {"BpOsdDecoder": ("osd_method", "osd_order"), "BpLsdDecoder": ("lsd_method", "lsd_order")}


def _order_methods(method: str) -> tuple[str, str, str]:
    """Return the allowed values of ``osd_method`` or ``lsd_method``."""
    solver = method[:3].upper()
    return f"{solver}_0", f"{solver}_E", f"{solver}_CS"


def drop_ldpc2_order_zero(options: dict[str, Any], repairs: str) -> None:
    """Remove ldpc2 order-0 options from *options* when *repairs* includes that solver (``osd_order=0`` with a valid
    method, or ``osd_method='OSD_0'`` by itself, and similarly for LSD). Uppercase any remaining valid method name,
    and leave other cases for ``refuse_unknown_keywords``."""
    for method, order in ORDER_KEYWORDS.values():
        names = _order_methods(method)
        name = options.get(method, names[0])
        if method[:3] not in repairs or not isinstance(name, str) or name.upper() not in names:
            continue
        name = name.upper()
        if method in options:
            options[method] = name
        value = options.get(order, 0 if name == names[0] else None)
        if whole_number(value) == 0:
            options.pop(method, None)
            options.pop(order, None)


def _refuse_order(owner: str, options: Mapping[str, Any]) -> None:
    """Reject unknown order methods and unsupported orders for *owner*.

    Order 0 is dropped earlier. Reject orders without a search method, out of range, or used with CUDA, integer
    precision or a window."""
    from .composed import WINDOW_KEYWORDS

    method, order = ORDER_KEYWORDS[owner]
    if method not in options and order not in options:
        return
    names = _order_methods(method)
    name, value = options.get(method, names[0]), options.get(order)
    if name not in names:
        raise ValueError(f"{owner}: {method}= must be {names[0]!r}, {names[1]!r} or {names[2]!r}; got {name!r}")
    if name == names[0]:
        raise ValueError(f"{owner}: {order}= needs {method}={names[1]!r} or {names[2]!r}; got {options.get(method)!r}")
    limit = 20 if name == names[1] else 2**31 - 1
    if whole_number(value) is None or not 0 < value <= limit:
        raise ValueError(f"{owner}: {method}={name!r} needs an integer {order}= in [1, {limit}]; got {value!r}")
    refuse_refinement_value(owner, options, method[:3])
    if method == "lsd_method" and options.get("_small_cluster_enum_max_bits") not in (None, 0):
        raise ValueError(f"{owner}: {order}= does not combine with _small_cluster_enum_max_bits")
    if (options.get("backend") == "cuda" or options.get("precision") in ("i16", "i8")
            or any(options.get(key) is not None for key in WINDOW_KEYWORDS)):
        raise ValueError(f"{owner}: {order}={value} runs on the CPU at precision 'f32' or 'f64', on the whole problem")


def refuse_thread_count(owner: str, options: Mapping[str, Any]) -> None:
    """Reject ``num_threads`` in constructors and direct callers to decode calls."""
    if "num_threads" in options:
        raise TypeError(f"{owner}() got an unexpected keyword 'num_threads': pass it to decode() or batch_decode()")


def refuse_unknown_keywords(owner: str, options: Mapping[str, Any]) -> None:
    """Reject unknown and ldpc2 keywords the same way with or without windows and in Sinter."""
    if names_route(owner, options):
        return  # ``vibe.single_keywords`` and ``Vibe`` refuse there
    if owner in PUBLIC_CLASSES[:-1]:  # ``Vibe`` calls ``take_hooks``
        for key in options:
            if key in _HOOKS:
                raise TypeError(f"{owner}() got an unexpected keyword {key!r}")
    if owner in SINGLE_REPAIRS:
        for key in _ROUTE_KEYWORDS:
            if options.get(key) is not None:
                raise TypeError(f"{owner}: {key}= needs method='sector_passing'")
    if owner == "Vibe":
        from .._sector.keywords import _SECTOR_PRIVATE

        for key in ("schedule", "axis", "path_axes", "layers", "model", *sorted(_SECTOR_PRIVATE)):
            if key in options:
                raise TypeError(f"Vibe() got an unexpected keyword {key!r}")
    own = ORDER_KEYWORDS.get(owner, ())
    if own:
        _refuse_order(owner, options)
    found = {}
    for key in options:
        if key in _LDPC2_KEYWORDS and key not in own:
            found[key] = _LDPC2_KEYWORDS[key]
            if owner == "Vibe" and key in ("serial_schedule_order", "random_serial_schedule", "random_schedule_seed"):
                found[key] = "for a matrix, pass layered=False and seed="
    if len(found) == 1:
        (key, suggestion), = found.items()
        raise TypeError(f"{owner}: '{key}' is ldpc2's keyword; {suggestion}")
    if found:
        raise TypeError(f"{owner}: these are ldpc2's keywords. "
                        + ". ".join(f"'{key}': {suggestion}" for key, suggestion in found.items()))


#: ``help`` prints the class docstring under ``__init__``; ``__new__`` only points at it.
NEW_DOC = "Build the decoder; the class docstring describes the keywords."


def named_constructor(constructor: Any) -> Any:
    """Wrap *constructor* so errors, including Python argument checks, name the class."""
    @wraps(constructor)
    def __new__(cls: Any, *args: Any, **options: Any) -> Any:
        owner = cls._ldpc_spec.name
        if options.get("backend") == "cpu":
            options["backend"] = "auto"
        drop_ldpc2_order_zero(options, cls._ldpc_spec.kind)
        refuse_thread_count(owner, options)
        refuse_other_numbers(cls, options)
        refuse_unknown_keywords(owner, options)
        if names_route(owner, options):
            from . import vibe as _vibe

            with repair_memory_words(options), in_the_name_of(owner, "single_route"):
                return _vibe.single_route(cls, *args, **options)
        from .records import explain_route

        problem = args[0] if args else options.get("problem")
        _problems.refuse_other_problem(owner, problem)
        _problems.warn_split_errors(problem)
        kind = _problems.problem_kind(problem)
        given = dict(options)
        if owner in REPAIRING:
            take_repair_memory(owner, options, options.get("backend"))
        with repair_memory_words(given), in_the_name_of(owner, constructor.__name__), \
                explain_route(kind) if kind else contextlib.nullcontext():
            decoder = constructor(cls, *args, **options)
        if not cls._ldpc_spec.is_ensemble and hasattr(decoder, "configuration"):
            from . import vibe as _vibe

            decoder._construction = {"decoder_class": owner, **_vibe._snapshot(
                {key: value for key, value in given.items() if key != "problem"})}
        return decoder

    __new__.__doc__ = NEW_DOC
    return __new__


#: ``layered`` chooses whether this decoder follows a layer partition of its
#: axis. ``None`` means no partition on the CPU, while a CUDA constructor
#: layers a generated serial min-sum order (`_construct_cuda`); ``True`` and
#: ``False`` choose outright on both. On an ensemble it selects the cohort
#: generator: layered members share one partition and differ only in layer
#: order, which is the ensemble semantic of the option. On a single-path BP
#: decoder it installs the layer order as the serial iteration's own.
_LAYERED_NATIVE_FAMILY = {False: "Random", True: "Layered"}

#: The two serial schedules an ensemble member can run, and the axis each is.
_ENSEMBLE_SCHEDULE_AXES = {
    "SerialHorizontalCheckwise": "HorizontalChecks",
    "SerialVerticalBitwise": "VerticalBits",
}
