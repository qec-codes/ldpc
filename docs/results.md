# Results and configuration

Read decoder outputs, inspect execution plans, and save settings. All decoders have the same methods.

```python
import ldpc
import stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=6,
                                 after_clifford_depolarization=0.001)
sampler = circuit.compile_detector_sampler(seed=1)
dets, actual = sampler.sample(100_000, separate_observables=True)
decoder = ldpc.Vibe(circuit)
predicted, details = decoder.batch_decode(dets, details=True)
failures = (predicted != actual).any(axis=1).sum()
print(failures, "shots failed,", details.converged.sum(), "converged")
```

`batch_decode(shots, details=True)` returns one row per shot and details for each shot. See the [quick start](usage.md) for
the other methods.

## Convergence and logical errors

Every shot produces a row. When `details.converged` is true, the result satisfies the checks it was decoded from, including
after repair. A converged shot can still predict the wrong logical flip, so count failures against the sampled flips.

Without sector passing or windows, `BpOsdDecoder` and `BpLsdDecoder` set `bp_converged` after `decode` if BP solved the shot
without repair. After a batch on the CPU, `last_batch_bp_failed_shots` counts the shots BP did not solve.

## Full corrections

`decode_correction` and `batch_decode_correction` return the likely errors. A converged correction satisfies every detector
and gives the same logical flips as `decode`. `Vibe(circuit)` usually solves only the checks needed for the logicals. A
correction solves the other checks too and takes longer. In [windows](windows.md) and on the [GPU](gpu.md), build
`Vibe(circuit)` with `proof="syndrome"` to get corrections. When every fault flips both check types, as under pure Y noise,
some shots do not converge. Pass `method="full"` to correct them.

## Execution plan

`decoder.explain(shots)` describes how a batch of that size runs, and `decoder.counters` reports the last call. For a matrix
on the GPU, use `execution_record(shots)`, with `logical=True` if `batch_decode` returns logical flips.

### Counters

| Decoder on the CPU | Before a call | After a call |
| --- | --- | --- |
| `Vibe(circuit)` | `explain(shots)` | `counters["kernel"]`, `counters["workers_used"]` |
| `Vibe` on a matrix | `explain(shots)` | `counters["selected_execution_policy"]`, `counters["selected_backend"]`, `counters["effective_workers"]` |
| BP+LSD-0 and BP+OSD-0 | `explain(shots)` | `last_batch_bp_failed_shots`, `last_batch_team_narrowing` |

On a matrix `effective_workers` stays 0 unless you build the decoder with `collect_statistics=True`.

## Saving and loading a configuration

On every class, `decoder.configuration()` returns the keywords as data that JSON can store. If the record contains
`decoder_class`, call that class with the other entries as keywords. Otherwise rebuild the decoder with
`ldpc.Vibe.from_configuration(circuit, saved)`. Use `SinterDecoder.from_configuration(saved)` for Sinter.

- The record does not include probabilities or observables. For a matrix, pass `channel_probs` and `logical_observables`
  again.
- Values that JSON cannot store, such as a `range` in `layers`, raise a `ValueError`. Pass lists instead.
- Loading a record with a custom `partition` fails because it stores only the name of the split.

See [shared calls](sphinx/api/results.rst) for the signatures.
