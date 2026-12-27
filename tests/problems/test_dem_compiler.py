"""Check independent DEM compilation against Stim mechanisms and the policies."""

import subprocess
import sys

import numpy as np
import pytest

stim = pytest.importorskip("stim")

import ldpc.dem
from ldpc._decoders.update import compiled_columns
from ldpc._sector import model as _model
from ldpc.dem import DemPolicy, compile_dem, iter_mechanisms
from _helpers import dense_pcm
from _circuits import raw_matrices


def test_complete_instruction_is_one_event_with_xor_support():
    dem = stim.DetectorErrorModel("error(0.125) D0 L0 D1 L0")
    model = compile_dem(dem)
    assert list(iter_mechanisms(dem)) == list(model.mechanisms) == [ldpc.dem.Mechanism((0, 1), (), 0.125)]
    np.testing.assert_array_equal(model.dense()[0], [[1], [1]])
    np.testing.assert_array_equal(model.dense()[1], [[0]])


def test_an_unmerged_unpruned_policy_preserves_columns_but_folds_repeated_targets():
    dem = stim.DetectorErrorModel("error(0.125) D0 D0 L0 L0\nerror(1) D0\nerror(0) D0")
    raw = raw_matrices(dem)
    np.testing.assert_array_equal(raw.check_matrix, [[0, 1, 1]])
    np.testing.assert_array_equal(raw.logical_observables, [[0, 0, 0]])
    np.testing.assert_array_equal(raw.channel_probs, [0.125, 1, 0])


def test_source_maps_offsets_merges_and_unobservable_residuals():
    dem = stim.DetectorErrorModel("""
        error(0) D0
        error(1) D1 L0
        error(0.75) D0 L0
        error(0.25) D0 L0
        error(0.125) D0 L1
        error(0.8) L1
    """)
    model = compile_dem(dem)
    assert model.source_to_column == (-1, -1, 0, 0, 1, -1)
    assert model.column_sources == ((2, 3), (4,))
    np.testing.assert_array_equal(model.channel_probs, [0.375, 0.125])
    np.testing.assert_array_equal(model.detector_offset, [1, 1])
    np.testing.assert_array_equal(model.logical_offset, [0, 1])
    assert len(model.logical_residuals) == 1
    assert model.logical_residuals[0].observables == (1,)
    assert model.logical_residuals[0].probability == pytest.approx(0.2)
    assert model.fingerprint == compile_dem(dem).fingerprint


@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("canonicalise", [False, True])
@pytest.mark.parametrize("prune", [False, True])
def test_policy_preserves_source_groups_after_pruning(merge, canonicalise, prune):
    dem = stim.DetectorErrorModel("""
        error(0.75) D0 L0
        error(0.25) D0 L0
        error(1) D1 L1
        error(0.125) L1
    """)
    policy = DemPolicy(merge_duplicates=merge, canonicalise=canonicalise, prune=prune)
    model = compile_dem(dem, policy=policy)

    groups = ((0, 1),) if merge else ((0,), (1,))
    if merge:
        probabilities = [0.375 if canonicalise else 0.625]
    else:
        probabilities = [0.25 if canonicalise else 0.75, 0.25]
    assert model.source_groups == groups + ((2,), (3,))
    if not (canonicalise and prune):
        groups += ((2,),)
        probabilities.append(0.0 if canonicalise else 1.0)
    if not prune:
        groups += ((3,),)
        probabilities.append(0.125)
    assert model.column_sources == groups
    assert len(model.logical_residuals) == int(prune)
    np.testing.assert_array_equal(model.channel_probs, probabilities)
    np.testing.assert_array_equal(model.detector_offset, [canonicalise, canonicalise])
    np.testing.assert_array_equal(model.logical_offset, [canonicalise, canonicalise])
    for source, column in enumerate(model.source_to_column):
        expected = next((j for j, group in enumerate(groups) if source in group), -1)
        assert column == expected


@pytest.mark.parametrize("policy", (DemPolicy(), DemPolicy(merge_duplicates=False)), ids=("default", "unmerged"))
def test_a_circuit_compiles_as_its_own_detector_error_model(policy):
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=20,
                                     after_clifford_depolarization=.003, before_measure_flip_probability=.002)
    model = circuit.detector_error_model()
    assert compile_dem(circuit, policy=policy).fingerprint == compile_dem(model, policy=policy).fingerprint
    assert [*iter_mechanisms(circuit)] == [*iter_mechanisms(model)]


@pytest.mark.parametrize("problem", (np.eye(2, dtype=np.uint8), "error(0.1) D0", None), ids=("matrix", "text", "none"))
def test_only_a_circuit_or_a_detector_error_model_compiles(problem):
    for read in (compile_dem, iter_mechanisms):
        with pytest.raises(TypeError, match=r"^dem must be a stim\.Circuit or a stim\.DetectorErrorModel; got "):
            read(problem)


def test_nested_repeat_shifts_equal_flattened_reference():
    dem = stim.DetectorErrorModel("""
        shift_detectors 2
        repeat 3 {
            error(0.125) D0 D2 L0
            repeat 2 {
                shift_detectors 1
                error(0.25) D0 L1 L1
            }
            shift_detectors 2
        }
        detector D4
        logical_observable L3
    """)
    streamed, flattened = compile_dem(dem), compile_dem(dem.flattened())
    assert streamed.fingerprint == flattened.fingerprint
    assert streamed.detector_count == dem.num_detectors
    assert streamed.observable_count == 4


def _random_model(rng, depth=0) -> str:
    """Lines of errors, shifts and nested repeats over few targets, so that many errors are equal or cancel."""
    lines = []
    for _ in range(int(rng.integers(1, 7))):
        kind, tag = rng.random(), rng.choice(("", "[x)D1 ^ L0]"))
        if kind < .15 and depth < 3:
            lines += [f"repeat{tag} {rng.integers(1, 5)} {{", _random_model(rng, depth + 1), "}"]
        elif kind < .3:
            lines.append(f"shift_detectors{tag} {rng.integers(0, 3)}")
        else:
            targets = [f"{'DDDL'[rng.integers(4)]}{rng.integers(3)}" for _ in range(int(rng.integers(1, 6)))]
            if len(targets) > 2 and rng.random() < .3:
                targets.insert(int(rng.integers(1, len(targets) - 1)), "^")
            lines.append(f"error{tag}({rng.choice((0, .125, .1 + .2, .5, 1))}) {' '.join(targets)}")
    return "\n".join(lines)


@pytest.mark.parametrize("merge", (True, False))
def test_a_sector_models_parents_are_the_errors_of_the_flattened_model(merge):
    """They come in the order of the model, equal ones as one event in the place of the first, above one half where an
    odd number of them are; an error that flips nothing is counted alone."""
    rng = np.random.default_rng(5)
    repeats = joined = silent = 0
    for text in ["", "error(0.1) D0 D0", *(_random_model(rng) for _ in range(300))]:
        dem = stim.DetectorErrorModel(text)
        errors = []
        for line in dem.flattened():
            for part in str(line).partition(") ")[2].split(" ^ ") if line.type == "error" else ():
                odd = [flip for flip in set(part.split()) if part.split().count(flip) % 2]
                errors.append((line.args_copy()[0], *(tuple(sorted(int(flip[1:]) for flip in odd if flip[0] == side))
                                                      for side in "DL")))
        parents = {}
        for k, (p, *support) in enumerate(errors):
            key = (*support, None if merge else k)
            q, above = parents.get(key, (0.0, False))
            if any(support):
                least = min(p, 1 - p)
                parents[key] = q + least - 2.0 * q * least, above != (p > 0.5)
        records, raw = _model._parent_records(dem, merge)
        assert [(r.detectors, r.observables, r.probability) for r in records] == [
            (*key[:2], max(1 - p, np.nextafter(0.5, 1)) if above else min(p, 0.5))
            for key, (p, above) in parents.items()], text
        assert raw == len(errors)
        repeats += "repeat" in text
        silent += sum(not any(support) for _, *support in errors)
        joined += raw - len(records)
    assert repeats > 100 and silent > 50
    assert joined > silent if merge else joined == silent


@pytest.mark.parametrize("small", (1e-17, 1e-300))
def test_equal_errors_near_certainty_keep_their_column(small):
    """A certain error and a rare one on the same targets are one error below 1, which both compilers keep: ratios in
    the order of :func:`compile_dem` reach the errors they name."""
    dem = stim.DetectorErrorModel(f"error(1) D0 L0\nerror({small}) D0 L0\nerror(0.1) D1\nerror(1) D2\nerror(1) D2")
    probabilities = [record.probability for record in _model._parent_records(dem, True)[0]]
    assert probabilities == [np.nextafter(1, 0), 0.1, 0]
    np.testing.assert_array_equal(compile_dem(dem).channel_probs, [small, 0.1])
    columns, complement = compiled_columns(_model.SectorModel.from_dem(dem, partition=[0, 1, 0]))
    assert columns.tolist() == [0, 1] and complement.tolist() == [True, False]


@pytest.mark.parametrize("text", ["", "logical_observable L8", "detector D8", "error(0.1) D0 L8\nerror(0.2) D8 L0"])
def test_sparse_and_dense_are_exports_of_same_columns(text):
    model = compile_dem(stim.DetectorErrorModel(text))
    for sparse, dense in zip(model.sparse(), model.dense()):
        np.testing.assert_array_equal(dense_pcm(sparse), dense)


def test_compiler_import_and_use_does_not_require_sinter():
    result = subprocess.run(
        [sys.executable, "-c", "import sys; sys.modules['sinter'] = None; import stim; from ldpc.dem import compile_dem; assert compile_dem(stim.DetectorErrorModel('error(0.1) D0')).raw_error_count == 1"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
