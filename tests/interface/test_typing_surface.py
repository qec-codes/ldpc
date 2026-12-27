"""What a type checker reads of the five decoder classes is what the runtime builds.

The classes are built at import, so a checker reads them from ``ldpc/_central.pyi``. These tests hold that stub to the
signatures and vocabularies at run time and each declared member to the generated stub of every native lane. No decoder
is built.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import re
import typing
from pathlib import Path
from typing import Any

import pytest

import ldpc
from ldpc._decoders import capabilities as _capabilities, classes as _classes
from ldpc._decoders import plan as _plan, plan_options as _plan_options, repair as _repair
from _helpers import decoder_named

STUB = Path(ldpc.__file__).with_name("_central.pyi")
NATIVE_STUB = Path(ldpc.__file__).with_name("_core.pyi")
SPECS = {spec.name: spec for spec in _classes.central_decoder_specs(ldpc._core) if not spec.is_ensemble}

REPAIR_CLASSES = ("BpOsdDecoder", "BpLsdDecoder")
WINDOW_KEYWORDS = ("detector_rounds", "window", "commit", "rounds")
#: The annotation of every constructor keyword but ``precision``, whose alias follows the class: the overload that takes
#: no window and no sectors. The other one returns ``Any``.
ANNOTATIONS = {
    "problem": "_Problem", "channel_probs": "_Priors", "channel_llrs": "_Llrs | None", "schedule": "BpSchedule | str | None",
    "check_update": "BpCheckUpdate | str | None", "layered": "bool | None",
    "layers": "_Layers", "backend": "Backend", "max_iterations": "_Count | None", "logical_observables": "_Pcm | None",
    "fractional_bits": "_FractionalBits", "options": "Any", "method": "Literal['full'] | None",
    **dict.fromkeys((*WINDOW_KEYWORDS, "passes", "iterations_per_pass", "partition", "prior_policy",
                     "hard_reweight_weight"), "None")}
#: The stub's own aliases, spelled out as the generated native stub spells them.
EXPANSIONS = {"_Bits": "NDArray[np.uint8]"}


def _parse(path: Path) -> dict[str, ast.ClassDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}


CLASSES = _parse(STUB)
NATIVE = _parse(NATIVE_STUB)


def _alias(name: str) -> tuple[Any, ...]:
    """An alias's values: defined in the stub, or re-exported from its runtime home."""
    for node in ast.parse(STUB.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ImportFrom) and any(a.asname == name for a in node.names):
            module = importlib.import_module(f"ldpc.{node.module}")
            return typing.get_args(getattr(module, name))
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == name):
            subscript = node.value
            assert isinstance(subscript, ast.Subscript)
            elements = subscript.slice
            items = elements.elts if isinstance(elements, ast.Tuple) else [elements]
            return tuple(ast.literal_eval(item) for item in items)
    raise AssertionError(f"{name} is not declared in _central.pyi")


def _functions(node: ast.ClassDef) -> dict[str, ast.FunctionDef]:
    """Each name's first definition: a property's getter."""
    result: dict[str, ast.FunctionDef] = {}
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            result.setdefault(item.name, item)
    return result


def _declared(name: str) -> dict[str, ast.FunctionDef]:
    """Members a central class declares, its own over its bases'."""
    members: dict[str, ast.FunctionDef] = {}
    for base in CLASSES[name].bases:
        assert isinstance(base, ast.Name)
        members.update(_declared(base.id))
    members.update(_functions(CLASSES[name]))
    return {k: v for k, v in members.items() if k not in ("__new__", "__getattr__")}


def _declared_returns(name: str, member: str) -> set[str]:
    """The return types a central class declares for *member*: every overload's, its own over its bases'."""
    own = [f for f in CLASSES[name].body if isinstance(f, ast.FunctionDef) and f.name == member]
    if own:
        return set().union(*(_types(f.returns) for f in own))
    for base in CLASSES[name].bases:
        assert isinstance(base, ast.Name)
        if found := _declared_returns(base.id, member):
            return found
    return set()


#: (native lane, member) pairs the central class supplies on that lane from
#: its configuration (``classes._CENTRAL_LANE_MEMBERS``), so the
#: lane's native stub does not declare them.
CENTRALLY_SUPPLIED = {
    (spec.lanes[lane].__name__, member)
    for spec in _classes.central_decoder_specs(ldpc._core)
    for (central, lane), members in _classes._CENTRAL_LANE_MEMBERS.items()
    if spec.name == central and lane in spec.lanes
    for member in members
} | {(row.cuda_bound_name, member) for row in _capabilities.available_decoder_capabilities(ldpc._core)
     if row.cuda_bound_name
     # A CUDA lane runs order 0 and refuses a positive one, so the central class answers for the order names there.
     for member in ("explain", *_classes._ORDER_ZERO_MEMBERS.get(row.central_name, {}))}


def _natives(name: str) -> list[str]:
    lanes = [native.__name__ for native in SPECS[name].lanes.values()]
    lanes += [row.cuda_bound_name for row in _capabilities.available_decoder_capabilities(ldpc._core)
              if row.central_name == name and row.cuda_bound_name]
    return sorted(set(lanes))


def _new(name: str) -> ast.FunctionDef:
    return _functions(CLASSES[name])["__new__"]


def _types(annotation: ast.expr | None) -> set[str]:
    """The members of a top-level union, with Annotated metadata and aliases removed."""
    text = "None" if annotation is None else ast.unparse(annotation)
    text = re.sub(r"Annotated\[(.*?), dict\((?:[^()]|\([^()]*\))*\)\]", r"\1", text)
    text = text.replace("numpy.", "np.")
    for alias, expansion in EXPANSIONS.items():
        text = re.sub(rf"\b{alias}\b", expansion, text)
    parts, depth, start = [], 0, 0
    for index, char in enumerate(text):
        depth += char in "[("
        depth -= char in "])"
        if depth == 0 and text.startswith(" | ", index):
            parts.append(text[start:index])
            start = index + 3
    parts.append(text[start:])
    return {"dict" if part == "dict[str, Any]" else part for part in parts}


def _parameters(function: ast.FunctionDef) -> list[tuple[str, str, bool]]:
    """(name, kind, has default) after ``self``."""
    arguments = function.args
    positional = [(a.arg, "positional_only") for a in arguments.posonlyargs]
    positional += [(a.arg, "positional") for a in arguments.args]
    defaults = [False] * (len(positional) - len(arguments.defaults)) + [True] * len(arguments.defaults)
    result = [(n, k, d) for (n, k), d in zip(positional, defaults)][1:]
    result += [(a.arg, "keyword_only", d is not None)
               for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults)]
    return result


def _is_property(function: ast.FunctionDef) -> bool:
    return any(ast.unparse(d) == "property" for d in function.decorator_list)


def test_central_stub_signatures_equal_runtime() -> None:
    assert set(SPECS) <= set(CLASSES)
    for name in SPECS:
        arguments = _new(name).args
        assert [a.arg for a in arguments.args] == ["cls", "problem"], name
        stub = [(a.arg, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.empty)
                for a in arguments.args[1:]]
        stub += [(a.arg, inspect.Parameter.KEYWORD_ONLY,
                  inspect.Parameter.empty if d is None else ast.literal_eval(d))
                 for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults)]
        assert arguments.kwarg is not None
        stub.append((arguments.kwarg.arg, inspect.Parameter.VAR_KEYWORD, inspect.Parameter.empty))
        runtime = [(p.name, p.kind, p.default)
                   for p in inspect.signature(decoder_named(name)).parameters.values()]
        assert stub == runtime, name


def test_only_a_window_needs_an_overload() -> None:
    for name, spec in SPECS.items():
        overloads = [item for item in CLASSES[name].body if isinstance(item, ast.FunctionDef) and item.name == "__new__"]
        assert [[ast.unparse(d) for d in item.decorator_list] for item in overloads] == [["overload"]] * 2, name
        plain, window = ({a.arg: ast.unparse(a.annotation) for a in item.args.kwonlyargs} for item in overloads)
        assert list(plain) == list(window) and set(WINDOW_KEYWORDS) < set(plain), name
        assert (plain["window"], window["window"]) == ("None", "_Count | None"), name
        returned = [ast.unparse(item.returns) for item in overloads]
        assert returned[0] != "Any" and returned[1] == "Any", name
        assert ("max_iterations" in plain) == spec.has_bp


def test_central_stub_constructor_annotations_use_the_class_vocabularies() -> None:
    aliases = {alias: _alias(alias) for alias in ("Precision", "SolverPrecision")}
    for name, spec in SPECS.items():
        arguments = _new(name).args
        assert arguments.kwarg is not None and arguments.kwarg.annotation is not None
        annotated = {a.arg: a.annotation for a in arguments.args[1:] + arguments.kwonlyargs}
        annotated[arguments.kwarg.arg] = arguments.kwarg.annotation
        precision = [alias + (" | None" if name in REPAIR_CLASSES else "")
                     for alias, values in aliases.items() if values == tuple(spec.precisions)]
        assert [ast.unparse(annotated.pop("precision"))] == precision, name
        assert {k: ast.unparse(v) for k, v in annotated.items()} == {k: ANNOTATIONS[k] for k in annotated}, name


def test_central_stub_vocabularies_equal_runtime() -> None:
    bp_bearing = {tuple(spec.precisions) for spec in SPECS.values() if spec.has_bp}
    solvers = {tuple(spec.precisions) for spec in SPECS.values() if not spec.has_bp}
    assert bp_bearing == {_alias("Precision")}
    assert solvers == {_alias("SolverPrecision")}
    assert _alias("Backend") == _plan_options._BACKENDS
    assert _alias("RepairMethod") == _repair.METHODS
    assert _alias("RepairFallback") == _repair.FALLBACKS


def test_central_stub_plan_precisions_are_accepted() -> None:
    for precision in _alias("PlanPrecision"):
        _plan.DecodingPlan("bp", precision=precision)
    with pytest.raises(ValueError, match="precision must be"):
        _plan.DecodingPlan("bp", precision="f16")


def test_central_stub_members_exist_on_every_lane() -> None:
    for name in SPECS:
        declared = set(_declared(name)) - {"configuration"}
        for native in _natives(name):
            missing = sorted(m for m in declared if (native, m) not in CENTRALLY_SUPPLIED
                             and not hasattr(getattr(ldpc._core, native), m))
            assert not missing, (name, native, missing)


#: The stub is written against every lane, the CUDA lanes included: without
#: them the union and the intersection over the lanes present are narrower.
requires_cuda_lanes = pytest.mark.skipif(
    not any(row.cuda_bound_name for row in _capabilities.available_decoder_capabilities(ldpc._core)),
    reason="the central stub covers the CUDA lanes, which this build lacks")


@requires_cuda_lanes
def test_central_stub_members_match_every_native_signature() -> None:
    for name in SPECS:
        for member, function in _declared(name).items():
            declared_types = _declared_returns(name, member)
            returned: set[str] = set()
            untyped = False
            for native in _natives(name):
                if member == "configuration" or (native, member) in CENTRALLY_SUPPLIED:
                    continue
                lane = _functions(NATIVE[native]).get(member)
                assert lane is not None, (name, native, member)
                assert _is_property(lane) == _is_property(function), (name, native, member)
                lane_types = _types(lane.returns)
                if lane_types != {"object"}:  # an untyped native readback
                    assert lane_types <= declared_types, (name, native, member, lane_types)
                    returned |= lane_types
                else:
                    untyped = True
                ours, theirs = _parameters(function), _parameters(lane)
                assert len(ours) == len(theirs), (name, native, member)
                for (o_name, o_kind, o_default), (t_name, t_kind, t_default) in zip(ours, theirs):
                    assert o_default == t_default, (name, native, member, o_name)
                    if t_kind == "positional_only":
                        assert o_kind == "positional_only", (name, native, member, o_name)
                    else:
                        assert (o_name, o_kind) == (t_name, t_kind), (name, native, member)
            # No declared type is wider than what the lanes return. A lane without types may return any of them.
            if returned and not untyped:
                assert declared_types <= returned, (name, member, declared_types - returned)


#: Alias definitions a consumer relies on: layer sources other than lists,
#: and NumPy integers for counts.
PINNED_ALIASES = {"_Layers": "Iterable[Iterable[int]] | None", "_Count": "int | np.integer[Any]",
                  "_Priors": "ArrayLike | None", "_Llrs": "Sequence[float] | NDArray[Any]"}


def test_central_stub_pins_the_widened_aliases_and_the_any_fallback() -> None:
    tree = ast.parse(STUB.read_text(encoding="utf-8"))
    aliases = {node.targets[0].id: ast.unparse(node.value) for node in tree.body
               if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    assert {name: aliases.get(name) for name in PINNED_ALIASES} == PINNED_ALIASES
    # Lane-specific members read as Any through the base's fallback.
    fallback = _functions(CLASSES["_Decoder"]).get("__getattr__")
    assert fallback is not None and fallback.returns is not None
    assert (ast.unparse(fallback.args), ast.unparse(fallback.returns)) == ("self, name: str", "Any")


def test_plan_option_classes_resolve_their_hints_at_runtime() -> None:
    # Field-reading tools (dataclass converters, autodoc) evaluate the hints.
    hints = {cls: typing.get_type_hints(cls) for cls in (
        _plan_options.RepairOptions, _plan_options.ExecutionProfile, _plan.DecodingPlan)}
    assert hints[_plan_options.RepairOptions]["method"] == _repair.RepairMethod
    assert hints[_plan_options.ExecutionProfile]["backend"] == _plan_options.Backend
    assert hints[_plan.DecodingPlan]["precision"] == typing.Optional[_plan_options.PlanPrecision]


def test_every_public_class_resolves_its_hints_at_runtime() -> None:
    # The annotations are text, read in the module that ``__module__`` names, which need not be the file that holds them.
    for name in ("ldpc", "ldpc.codes", "ldpc.dem", "ldpc.recommended", "ldpc.schedules", "ldpc.sector", "ldpc.window"):
        module = importlib.import_module(name)
        for cls in (value for key, value in vars(module).items() if inspect.isclass(value) and key[0] != "_"):
            if cls.__module__.startswith("ldpc"):
                typing.get_type_hints(cls)


def test_public_exports_are_the_literal_all() -> None:
    source = Path(ldpc.__file__).read_text(encoding="utf-8")
    literal = next(node.value for node in ast.parse(source).body
                   if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets))
    assert set(SPECS) <= set(ast.literal_eval(literal)) == set(ldpc.__all__)


@requires_cuda_lanes
def test_central_stub_declares_every_member_its_lanes_share() -> None:
    for name in SPECS:
        common = set.intersection(*({m for m in dir(getattr(ldpc._core, native))
                                     if not m.startswith("_")} for native in _natives(name)))
        common.update(("explain", "configuration"))
        assert set(_declared(name)) == common, name


#: The array inputs: how the stub types each, and how the lanes spell it, the CPU
#: lanes as the STL conversion they run and the CUDA lanes as ``object``. Every
#: other parameter annotation must match each lane's text.
LANE_SPELLINGS = {
    "syndrome": ({"ArrayLike"}, {"Sequence[int]", "object"}),
    "syndromes": ({"ArrayLike"}, {"object"}),
    "llrs": ({"ArrayLike", "None"}, {"Sequence[float]", "object", "None"}),
    "channel_probs": ({"ArrayLike"}, {"Sequence[float]"}),  # Python spreads one number over the bits
    "channel_llrs": ({"_Llrs", "float"}, {"Sequence[float]", "float"}),
}


def test_central_stub_parameter_annotations_match_every_lane() -> None:
    for name in SPECS:
        for member, function in _declared(name).items():
            arguments = function.args
            ours = {a.arg: _types(a.annotation)
                    for a in arguments.posonlyargs + arguments.args + arguments.kwonlyargs
                    if a.arg != "self"}
            if member in ("batch_decode", "batch_decode_correction"):
                owner = next(cls for cls in CLASSES.values() if function in cls.body)
                overloads = [f for f in owner.body if isinstance(f, ast.FunctionDef) and f.name == member]
                assert len(overloads) == 2
                signatures = {}
                for overload in overloads:
                    assert "overload" in [ast.unparse(d) for d in overload.decorator_list]
                    args = overload.args
                    annotations = {a.arg: _types(a.annotation) for a in args.args + args.kwonlyargs
                                   if a.arg != "self"}
                    detail_type, = annotations.pop("details")
                    assert annotations == {k: v for k, v in ours.items() if k != "details"}
                    signatures[detail_type] = _types(overload.returns)
                # A BP-bearing class's plain batch_decode may be the CUDA pair; a solver's, and the correction
                # entry, are the rows alone on every lane.
                plain = {"NDArray[np.uint8]"} | ({"tuple[NDArray[np.uint8], NDArray[np.int32]]"}
                                                 if member == "batch_decode" and owner.name == "_BpStage" else set())
                assert signatures == {"Literal[False]": plain,
                                      "Literal[True]": {"tuple[NDArray[np.uint8], BatchDetails]"}}
                ours["details"] = {"bool"}
            for native in _natives(name):
                if member == "configuration" or (native, member) in CENTRALLY_SUPPLIED:
                    continue
                lane = _functions(NATIVE[native])[member].args
                for argument in lane.posonlyargs + lane.args + lane.kwonlyargs:
                    if argument.arg == "self":
                        continue
                    theirs = _types(argument.annotation)
                    if argument.arg in LANE_SPELLINGS:
                        stub, lanes = LANE_SPELLINGS[argument.arg]
                        assert ours[argument.arg] == stub and theirs <= lanes, (name, native, member, theirs)
                    else:
                        assert theirs == ours[argument.arg], (name, native, member, argument.arg)


def _setters(node: ast.ClassDef) -> set[str]:
    return {ast.unparse(d).removesuffix(".setter") for item in node.body
            if isinstance(item, ast.FunctionDef) for d in item.decorator_list
            if ast.unparse(d).endswith(".setter")}


def _declared_setters(name: str) -> set[str]:
    setters = _setters(CLASSES[name])
    for base in CLASSES[name].bases:
        assert isinstance(base, ast.Name)
        setters |= _declared_setters(base.id)
    return setters


def test_central_stub_writable_properties_are_writable_on_every_lane() -> None:
    for name in SPECS:
        declared = _declared_setters(name)
        properties = {m for m, f in _declared(name).items() if _is_property(f)}
        for native in _natives(name):
            assert _setters(NATIVE[native]) & properties == declared, (name, native)
