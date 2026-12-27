# Vibe

Decode a circuit or a matrix with several BP decoders at once. `Vibe` gives each its own update order and keeps the best
result, because a shot that stalls in one order often converges in another
([Vibe decoding paper](sphinx/references.rst#ensembles)).

```python
import ldpc
import stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=6,
                                 after_clifford_depolarization=0.001)
sampler = circuit.compile_detector_sampler(seed=1)
dets, actual = sampler.sample(100_000, separate_observables=True)
decoder = ldpc.Vibe(circuit)
predicted = decoder.batch_decode(dets)
print((predicted != actual).any(axis=1).sum(), "of", len(dets), "shots failed")
```

See [Quick start](usage.md) for single-shot calls and calls that return likely errors.

## How Vibe decodes a shot

![One shot on eight paths that differ in their order and in the input of pass 3; the result with the lowest weight wins](figures/vibe.svg)

*One shot of a distance-5 superdense colour code at p = 0.003. Each box shows the count of unsatisfied checks. Weight is the
sum of `log((1 - p) / p)` over a result's faults, using each fault's p. Path 4 finds the same faults as path 2, so the
earlier path wins. The joint repair of paths that disagree is not shown.*

- **All paths** run three passes of at most 1, 2 and 4 iterations with two tests, and run LSD-0 with `refinement=32` on what
  BP leaves unsolved ([one path, step by step](sector_passing.md#passes-and-options)).
- **The check order** varies. Paths come in pairs, and the second runs the [layers](layers.md) of the first backwards.
- **The input to pass 3** differs. A [soft](sector_passing.md#soft-and-hard-paths) path reads the pass 2 beliefs, and a hard
  path reads the faults that solve the other sector.
- **Paths that disagree** on the predicted flips are followed by a [joint repair](sector_passing.md#joint-repair) of
  both sectors.

## Automatic method selection

Each BP decoder is a **path**. On a matrix a path is called a **member**.

| Input | Method |
| --- | --- |
| A circuit or detector error model whose detectors split into two sectors | Eight paths of [sector passing](sector_passing.md) |
| Two sectors, observables in both | [Four paths for each sector, or four passes](sector_passing.md#observables-in-one-or-both-sectors) |
| All detectors in one sector | [Eight paths on that sector](sector_passing.md#observables-in-one-or-both-sectors) |
| Unsplit circuit or model | Two members on the whole matrix, or one for a single check, with [these settings](#settings-for-a-matrix) on the CPU. No windows |
| `method="full"` | Two members on the whole matrix, or one for a single check. Fails more often than the default on colour codes |
| A matrix with `channel_probs` | Two members on the matrix, one if it has a single check |

A detector error model whose coordinates name colours but no check types can be
[refused](sector_passing.md#assigning-detectors-to-sectors). `explain()["route"]` gives the selected method, and
`explain().get("note")` explains special cases. See [Options](options.md#choosing-the-correction) for when a shot stops and
which result wins.

## Settings for a matrix

On a matrix, or with `method="full"`, `Vibe` runs up to 30 iterations with `min_sum_normalization=1.0` and `refinement=0`.
Matrices from circuits often decode faster with these settings:

```python
H = [[1, 1, 0], [0, 1, 1]]
decoder = ldpc.Vibe(H, channel_probs=0.05, max_iterations=5,
                    min_sum_normalization=0.875, refinement=32)
corrections = decoder.batch_decode([[1, 0], [0, 1]])
print(corrections)
```

On the whole matrix of distance-5 circuits with uniform noise, in batches on one thread of an NVIDIA GH200:

| Circuit | Shots | Defaults, time per shot | Defaults, failures | These settings, time per shot | These settings, failures |
| --- | --- | --- | --- | --- | --- |
| Surface code, p = 0.003 | 60,000 | 32.0 µs | 150 | 20.0 µs | 154 |
| Superdense colour code, p = 0.001 | 40,000 | 55.8 µs | 110 | 34.2 µs | 93 |

If you have the circuit, use `Vibe(circuit)` instead.

## Changing the probabilities

Update a decoder with new probabilities or log-likelihood ratios `log((1 - p) / p)`, one per fault:

```python
decoder.update_channel_probs([0.02, 0.01, 0.05])  # checks the values
decoder.update_llrs([3.9, 4.6, 2.9])              # faster, unchecked: from 1e-5 to 27
```

See [benchmarks](benchmarks.md) to compare `Vibe` with other decoders. See [options](options.md) for keywords and the
[`Vibe` reference](sphinx/api/vibe.rst) for methods.
