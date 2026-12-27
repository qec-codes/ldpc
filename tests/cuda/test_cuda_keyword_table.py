"""Each CUDA native's signature, readbacks and documented extras follow one table.

The CUDA classes parse ``**kwargs`` natively; their ``__init__`` signature,
their configuration readbacks, their types and their class docstring come from
one keyword table in ``src_python/gpu/cuda_bindings.hpp``. These tests hold
the docstring's keyword list to the signature, the signature to accepted
keywords and readbacks, and CUDA-only members to ``CUDA_ONLY``.
"""
import ast
import re

import numpy as np
import pytest

import ldpc
from ldpc import _core
from ldpc._decoders import classes as _decoder_capabilities

pytestmark = pytest.mark.skipif(
    "cuda" not in ldpc._decoder_support_matrix()["BpDecoder"],
    reason="optional CUDA build disabled")

ROWS = [row for row in _core._decoder_specs() if row.get("cuda_bound_name")]
PCM = np.array([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], np.uint8)

#: Readbacks that read the resolved value.
RESOLVED = {
    "layered",                        # omitted: inferred from the schedule and orders
    "members",                        # the generated cohort
    "repair_workspace_budget_bytes",  # omitted: sized from the device
}


def _signature(cls):
    text = cls.__init__.__nb_signature__[0][0]
    return ast.parse(text + ": ...").body[0].args


def _keywords(cls):
    """(name, default text or None when required) of each keyword-only parameter."""
    arguments = _signature(cls)
    return [(a.arg, None if d is None else ast.unparse(d))
            for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults)]


def _base(row):
    if row["central_name"] in ("OsdDecoder", "LsdDecoder"):
        return {}
    return {"channel_llrs": [1.0] * PCM.shape[1], "max_iterations": 2}


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row["cuda_bound_name"])
def test_each_signature_keyword_is_accepted_at_its_default(row):
    cls = getattr(_core, row["cuda_bound_name"])
    assert [a.arg for a in _signature(cls).args] == ["self", "pcm"]
    for name, default in _keywords(cls):
        options = _base(row)
        if default is not None:
            options[name] = eval(default, {**vars(_core), "_core": _core})  # noqa: S307: the signature's own text
        if name == "channel_llrs" and "channel_llrs" in options:
            del options["channel_llrs"]
            options["channel_probs"] = [0.1] * PCM.shape[1]
        cls(PCM, **options)
    for extra in ({"not_a_keyword": 1}, {"logical_only": False}):  # the output mode follows the observables
        with pytest.raises(ValueError, match="unsupported CUDA option"):
            cls(PCM, **_base(row), **extra)


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row["cuda_bound_name"])
def test_each_required_keyword_is_refused_by_name_when_omitted(row):
    cls = getattr(_core, row["cuda_bound_name"])
    required = [name for name, default in _keywords(cls) if default is None]
    assert required == ([] if row["central_name"] in ("OsdDecoder", "LsdDecoder") else ["max_iterations"])
    for name in required:
        options = _base(row)
        del options[name]
        with pytest.raises(TypeError, match=f"missing required keyword argument: '{name}'"):
            cls(PCM, **options)


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row["cuda_bound_name"])
def test_signature_defaults_equal_a_default_construction_readback(row):
    cls = getattr(_core, row["cuda_bound_name"])
    decoder = cls(PCM, **_base(row))
    for name, default in _keywords(cls):
        if default is None or name in RESOLVED or not hasattr(decoder, name):
            continue
        assert getattr(decoder, name) == eval(default, {**vars(_core), "_core": _core}), name  # noqa: S307


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row["cuda_bound_name"])
def test_each_readback_reads_the_configuration_record(row):
    decoder = getattr(_core, row["cuda_bound_name"])(PCM, **_base(row))
    configuration = decoder._resolved_configuration
    floating = decoder.precision in ("f32", "f64")
    for name, value in configuration.items():
        if not hasattr(decoder, name):
            continue
        if floating and name in ("fractional_bits", "integer_bits", "posterior_integer_bits"):
            assert getattr(decoder, name) is None, name
        else:
            assert getattr(decoder, name) == value, name


@pytest.mark.parametrize("row", ROWS, ids=lambda row: row["cuda_bound_name"])
def test_each_class_documents_its_dtype_twin_and_signature_keywords(row):
    cls = getattr(_core, row["cuda_bound_name"])
    doc = cls.__doc__
    assert doc.strip() in cls.__init__.__doc__
    dtype = {"f32": "float32", "f64": "float64"}[row["dtype"]]
    assert doc.strip().splitlines()[0].startswith(f"{dtype} CUDA ")
    repair = {"EnsembleBpDecoder": "None", "EnsembleBpOsdDecoder": "'osd'", "EnsembleBpLsdDecoder": "'lsd'"}
    front = (f"Vibe(..., repair={repair[row['central_name']]}, " if row["central_name"] in repair
             else f"{row['central_name']}(..., ")
    assert f"``ldpc.{front}backend='cuda')``" in doc
    assert f"``{row['bound_name']}``" in doc
    documented = set(re.findall(r"^(\w+) : ", doc, re.M)) - {"pcm"}
    assert documented == {name for name, _ in _keywords(cls)}
    # A shared paragraph names another owner's default only conditionally.
    if "failure_aggregate" not in documented:
        assert "default ``failure_aggregate='both'``" not in " ".join(doc.split())


def _public(cls):
    return {name for name in dir(cls) if not name.startswith("_")}


#: Public members of a native CUDA class that its CPU counterpart at the same precision does not have.
CUDA_ONLY = set("""
allow_approximate_math axes backend batch_converged batch_decode_device_into batch_posteriors batch_satisfied
batch_selected_members cached_graph_count check_update chunk_shots collect_posteriors collect_statistics
cooperative_threads device_id device_workspace_bytes execution_record graph_captures graph_launches
inference_record last_selected_member layers log_prob_ratios lsd_invocations lsd_local_columns lsd_local_rows
lsd_overflow_slots member_fractional_bits member_integer_bits osd_invocations
pinned_workspace_bytes posterior_integer_bits repair_device_headroom_bytes repair_workspace_budget_bytes
schedule stream_chunks use_cuda_graph warm
""".split())


def test_the_cuda_classes_add_only_the_listed_members_and_document_each():
    specs = {spec.name: spec for spec in _decoder_capabilities.central_decoder_specs(_core)}
    extra = set()
    for row in ROWS:
        twin = specs[row["central_name"]].lanes[row["dtype"]]
        cuda = getattr(_core, row["cuda_bound_name"])
        added = _public(cuda) - _public(twin)
        assert not [name for name in added if not (getattr(cuda, name).__doc__ or "").strip()]
        extra |= added
    assert extra == CUDA_ONLY
