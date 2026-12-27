"""The keywords of the sector-passing decoder: their words, defaults and checks, and their native names."""

from __future__ import annotations

import collections
import contextlib
import enum
import operator
import re
from typing import Any, Mapping

import numpy as np

from .. import _core
from .._decoders.integer_formats import whole_number

# The CUDA owner's execution keywords. The CPU constructor takes none of them,
# so SectorDecoder refuses them there by name.
_CUDA_OPTIONS: tuple[str, ...] = (
    "device_id", "chunk_shots", "repair_workspace_budget_bytes", "use_cuda_graph", "node_lane_mode",
    "cooperative_threads", "stream_chunks",
    "collect_statistics", "memory_budget",
)

# One public key per option. The native owner keeps its vectors separately.
_PATH_LISTS = {"axes": "path_axes", "precision": "path_message_precisions",
               "fractional_bits": "path_message_frac_bits", "min_sum_normalization": "path_min_sum_normalizations",
               "prior_policy": "path_prior_policies", "interface_rule": "path_interface_rules"}


def _vector(value: Any) -> bool:
    return isinstance(value, (list, tuple, np.ndarray))


def _path_readback(options: dict[str, Any], precision: str) -> dict[str, Any]:
    for key, native in _PATH_LISTS.items():
        values = options.pop(native, None)
        if values:
            if key == "precision":
                floating = "f64" if precision == "f64" else "f32"
                values = [floating if value == "float" else value for value in values]
            options[key] = values
    return options


def _recipe_defaults(options: Mapping[str, Any], *, default_size: int = 8) -> dict[str, Any]:
    """The recipe defaults for the keys ``options`` omits.

    Serial visits use default_size layered paths under cost selection. Explicit orders keep
    their own paths and layering, a per-path vector names the path count, path refill names first-valid
    selection, and ``axes='flooding'`` runs one path with no order to layer (a named count or layering beside it
    reaches the native refusal).
    """
    defaults: dict[str, Any] = {}
    # A plan's options may name a lowered seam under its private spelling.
    options = {key[1:] if key[:1] == "_" and key[1:] in _SECTOR_SEAMS else key: value
               for key, value in options.items()}
    axis = options.get("axes")
    if isinstance(axis, str) and axis.replace("_", "").lower() == "flooding":
        defaults.update(ensemble_size=1, layered=False)
    elif not options.get("explicit_orders"):
        sizes = [len(options[key]) for key in (*_PATH_LISTS, "path_visit_options")
                 if _vector(options.get(key)) and len(options[key])]
        defaults.update(ensemble_size=sizes[0] if sizes else default_size, layered=True)
    defaults["stop_at_first_valid_path"] = options.get("stop_at_first_valid_path",
                                                       bool(options.get("path_refill", False)))
    return {key: value for key, value in defaults.items() if key not in options}


# The sector's word-valued options. Each value goes through the one enum resolver
# (`resolve.enum_member`): a word in any case, with or without
# underscores (`lexical_key`), or a native enum
# member that names it (`llr_history=LlrHistoryMode.RoundMinimum`).
# A value naming no word reaches the native parser, which refuses it in its own sentence.
_WORDS: dict[str, Any] = {key: enum.Enum(f"SectorDecoder {key}", {word: word for word in words}) for key, words in {
    "axis": ("horizontal", "vertical", "flooding"),
    "direction": ("logical_support", "alternate", "sector_0_first", "sector_1_first"),
    "interface_rule": ("exact", "minsum"),
    "node_lane_mode": ("off", "force"), "repair": ("sector_lsd", "sector_osd", "none"),
    "intervisit_repair": ("off", "every_visit"), "failure_aggregate": ("both", "first_two", "combined"),
    "fallback": ("none", "full_lsd", "full_osd"),
    "prior_policy": ("feedback", "fixed_marginals", "hard_reweight"), "proof": ("syndrome", "logical_sector"),
    "llr_history": ("final", "round_minimum")}.items()}


#: The repair words, ``Vibe``'s, and the native owner's spelling of each.
_NATIVE_REPAIRS = {"lsd": "sector_lsd", "osd": "sector_osd", None: "none"}
_PUBLIC_REPAIRS = {native: word for word, native in _NATIVE_REPAIRS.items()}


def _sector_words(options: dict[str, Any]) -> dict[str, Any]:
    """Resolve each word-valued option in ``options`` to the sector's lowercase word; ``repair`` takes ``Vibe``'s
    words (``'lsd'``, ``'osd'``, ``None``), refusing the native spellings by name, and leaves as the native one."""
    from .._decoders.resolve import axis_word, enum_member
    from .._decoders.ensemble_checks import repair
    if "repair" in options:  # a word in any case, as every word option here
        word = options["repair"]
        word = word.lower() if isinstance(word, str) else word
        options["repair"] = _NATIVE_REPAIRS[repair("SectorDecoder", word)]
    for key, words in _WORDS.items():
        value: Any = options.get(key)
        if key == "axis" and isinstance(value, str):
            value = axis_word(value, "axes")  # a SerialEnsembleAxis member name is refused by name
        if not isinstance(value, str) and isinstance(getattr(value, "name", None), str):
            snake = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", value.name).lower()
            value = snake if snake in words.__members__ else value.name
            options[key] = value  # a member naming no word reaches the native parser as its name
        if isinstance(value, str):
            try:
                options[key] = enum_member(words, value, key).value
            except ValueError:
                pass
    for key, word in (("path_axes", "axis"), ("path_prior_policies", "prior_policy"),
                      ("path_interface_rules", "interface_rule")):
        if not isinstance(entries := options.get(key), list):
            continue
        # each entry spelled as its scalar keyword is; a word naming none reaches the native parser
        for index, value in enumerate(entries):
            if key == "path_axes":
                value = axis_word(value, "axes")  # a SerialEnsembleAxis member name is refused by name
            if isinstance(value, str):
                try:
                    entries[index] = enum_member(_WORDS[word], value, key).value
                except ValueError:
                    pass
    return options


# Private controls: each is spelled with a leading underscore
# (``_fallback=``), the bare spelling is refused as an unknown keyword
# (``keywords.private_spellings``), and the native classes keep the bare name.
#: The orders and axes of each (path, sector) pair, path by path, and the passes of each path.
_SECTOR_SEAMS = ("explicit_orders", "explicit_axes", "path_visit_options")
_VISIT_KEYS = ("passes", "direction", "iterations_per_pass")
_SECTOR_PRIVATE = frozenset({"layered_colouring", "fallback", "min_feedback_visits", "repair_prior_residual", "force_lane_width",
                             "candidate_tie_shift", "cuda_twin", "joint_repair", "window_proof_model", "commit_columns",
                             "commit_votes", *_SECTOR_SEAMS})


def _private_value(key: str, value: Any) -> bool:
    """Whether ``value`` is a private value of ``key``: reached only through ``_key`` (the no-feedback
    ablation ``prior_policy='fixed_marginals'``); the public keyword refuses it by name."""
    from .._decoders.resolve import lexical_key
    word = {"prior_policy": "fixed_marginals"}.get(key)
    value = getattr(value, "name", value)
    return word is not None and isinstance(value, str) and lexical_key(value) == lexical_key(word)


def _private_values(options: dict[str, Any]) -> None:
    """Refuse a private value under its public keyword; rename the underscore spelling in place."""
    for key in ("prior_policy",):
        if _private_value(key, options.get(key)):
            raise ValueError(f"SectorDecoder: {key}={options[key]!r} is not a public value")
        if "_" + key in options:
            options[key] = options.pop("_" + key)


def _private_spelling(options: Mapping[str, Any]) -> dict[str, Any]:
    """``options`` under the wrapper's accepted spellings: each private hook and keyword holding a
    private value with a leading underscore. A marked owner's options omit its consumed proof certificate, and a
    window's inner the votes on the columns it commits."""
    return {"_" + key if key in _SECTOR_PRIVATE or _private_value(key, value) else key: value
            for key, value in options.items()}

def _keywords() -> frozenset[str]:
    """Every keyword the sector-passing decoder takes, as a caller spells it: its native owner's and the CUDA
    execution options, each private hook with its leading underscore, and the wrapper's own."""
    from .._decoders.resolve import _lane_keywords
    native = set(_lane_keywords(_core._SectorDecoderF32) or ()) | set(_CUDA_OPTIONS)
    return frozenset((native - _SECTOR_PRIVATE - {"model", "iterations_per_sector", "axis", *_PATH_LISTS.values()}) | {"_" + key for key in _SECTOR_PRIVATE}
                     | {"axes", "_prior_policy", "precision", "fractional_bits", "cooperative_threads"})


def _check_execution_options(names: Any, backend: Any, cooperative_threads: Any) -> None:
    """Refuse the CUDA execution options (among ``names``, and ``cooperative_threads`` when given) without
    ``backend='cuda'``, then a team width other than 32, 64 or 128: the decoder and the Sinter adapter's parent raise
    them alike."""
    given = set(names) | ({"cooperative_threads"} if cooperative_threads is not None else set())
    if backend != "cuda":
        refused = [name for name in _CUDA_OPTIONS if name in given]
        if refused:
            raise ValueError("CUDA execution options require backend='cuda': " + ", ".join(refused))
    if cooperative_threads is not None and whole_number(cooperative_threads) not in (32, 64, 128):
        raise ValueError("cooperative_threads must be one of (32, 64, 128)")


def _iterable(value: Any) -> bool:
    """Whether ``iter(value)`` succeeds: an ``__iter__`` or the sequence protocol (a ``ctypes`` array)."""
    try:
        iter(value)
    except TypeError:
        return False
    return True


def _refuse_named_keywords(options: Mapping[str, Any]) -> None:
    """Refuse the native seams and a malformed ``iterations_per_pass`` before any keyword is read; ``Vibe`` and the
    Sinter adapter's parent raise the same sentences in their own name."""
    for key in ("iterations_per_sector", "axis", *_PATH_LISTS.values(), *_SECTOR_SEAMS):
        if key in options:
            raise TypeError(f"SectorDecoder() got an unexpected keyword {key!r}")
    limits = options.get("iterations_per_pass")
    if isinstance(limits, collections.abc.Set):
        raise ValueError("SectorDecoder: iterations_per_pass must be an ordered sequence")
    if "iterations_per_pass" in options and (isinstance(limits, (str, bytes, Mapping)) or not _iterable(limits)):
        raise ValueError(f"SectorDecoder: iterations_per_pass takes one limit a pass (got {limits!r}), for example "
                         f"[1, 2, 4] for the three passes; max_iterations=T is T for every pass")
    if "_path_visit_options" in options:
        for key in _VISIT_KEYS:
            if key in options:
                raise ValueError(f"SectorDecoder: _path_visit_options already specifies {key}")


def _path_numerics(options: Mapping[str, Any]) -> dict[str, Any]:
    """Detach path recipes into plain data; native preparation validates meaning."""
    result = dict(options)
    for name in ("path_message_precisions", "path_message_frac_bits", "path_min_sum_normalizations", "iterations_per_pass",
                 "path_prior_policies", "path_interface_rules", "path_axes"):
        if name not in result:
            continue
        values = result[name]
        if isinstance(values, (str, bytes, Mapping)):
            raise ValueError(f"{name} must be a sequence")
        try:
            values = list(values)
        except TypeError as error:
            raise ValueError(f"{name} must be a sequence") from error
        if not values:
            raise ValueError(f"{name} requires one " + ("positive integer per pass" if name == "iterations_per_pass"
                                                        else "entry per path"))
        if name in ("path_message_precisions", "path_prior_policies", "path_interface_rules", "path_axes"):
            if any(not isinstance(value, str) for value in values):
                raise ValueError(f"{name} must contain strings")
            result[name] = [str(value) for value in values]
        else:
            convert = operator.index if name in ("path_message_frac_bits", "iterations_per_pass") else float
            if any(isinstance(value, (bool, np.bool_)) for value in values):
                raise ValueError(f"{name} must contain numbers, not booleans")
            try:
                result[name] = [convert(value) for value in values]
            except (TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"{name} contains an invalid numeric value") from error
    return result


@contextlib.contextmanager
def _native_keywords():
    """Report errors from native preparation in the constructor's words."""
    try:
        yield
    except (ValueError, TypeError, RuntimeError) as error:
        text = str(error).replace("path_axes", "axes").replace("axis = ", "axes = ").replace("axis=", "axes=")
        for key, native in _PATH_LISTS.items():
            text = text.replace(native, key)
        if text == str(error):
            raise
        raise type(error)(text) from None
