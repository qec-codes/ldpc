# ldpc for coding agents

**On a circuit, split the detectors into two sectors first.** The split makes a decoder many times faster, and usually
fewer shots fail. [Check the split](#split-the-detectors-first), then choose a call and tune it. The examples below use these
names:

```python
import ldpc
import stim
from ldpc.dem import compile_dem
from ldpc.sinter_decoder import SinterDecoder

circuit = stim.Circuit.from_file("stim_circuits/superdense_uniform/superdense_uniform_d5_p1e-3.stim")
dets = circuit.compile_detector_sampler().sample(10_000)  # one row for each shot
shot = dets[0]
d = 5  # the code distance
labels = lambda index, coords: int(coords[3] >= 3)  # a custom split: 0 or 1 for each detector

model = compile_dem(circuit)  # or use your own check matrix
H, p, L = model.check_matrix, model.channel_probs, model.logical_observables
```

## Split the detectors first

A *sector* holds the detectors of one check type, X or Z. [Sector passing](docs/sector_passing.md) alternates between the
two, and each uses what the other found. Here are `BpLsdDecoder` results at p = 1e-3, one shot on one thread of an AMD Ryzen
9 9950X.

| circuit | split into sectors | whole matrix |
| --- | --- | --- |
| superdense d9 | 13 µs, 20 failures in 124,000 shots | 305 µs, 53 failures in the same shots |
| surface d9 | 4.6 µs | 61 µs |
| BB90 | 17 µs | 289 µs |

- **Pass the circuit.** `Vibe(circuit)` finds the sectors from the gates and the detector coordinates. A detector error model
  has no gates, so it is not split for the bivariate bicycle circuits in this repository. A check matrix is never split.
- **Set `method="sector_passing"` for a single decoder.** Without it, `BpLsdDecoder(circuit)`, `BpOsdDecoder` and `BpDecoder`
  use the whole matrix.
- **Check the split before you measure.** `decoder.explain()["route"]` should be `"sector passing"`.
- **If the circuit is not split,** set `method="sector_passing"`. This tries more ways to find a split and raises an error if
  there is none. You can also pass `partition=labels`, using 0 for one check type and 1 for the other.
- **Do not decompose the errors.** `decompose_errors=True` splits a Y error into two separate errors, so the sectors can no
  longer help each other.
- **Use both sectors.** Decoding only one sector is faster in batches, but more shots fail.

## Choosing a call

| Task | Call | Notes |
| --- | --- | --- |
| Predict the logical flips | `ldpc.Vibe(circuit).batch_decode(dets)` | eight paths of sector passing |
| Decode one shot quickly | `ldpc.Vibe(circuit).decode(shot)` | use the CPU |
| Use a custom split | `ldpc.Vibe(circuit, partition=labels)` | sector passing on your two groups |
| Use a single path | `ldpc.BpLsdDecoder(circuit, method="sector_passing")` | less work, more failures |
| Find the physical errors | `ldpc.Vibe(circuit).batch_decode_correction(dets)` | windows and CUDA need [`proof="syndrome"`](docs/results.md#full-corrections) |
| Decode large batches on a GPU | `ldpc.Vibe(circuit, backend="cuda").batch_decode(dets)` | do not set `chunk_shots` ([CUDA](docs/gpu.md)) |
| Decode a stream | `ldpc.Vibe(circuit, window=(3 * d + 1) // 2, commit=d)` | [windows](docs/windows.md) are split too; whole circuits usually fail less |
| Measure error rates with [Sinter](docs/sinter.md) | `SinterDecoder(ldpc.Vibe)` | for a bivariate bicycle code add `circuit=circuit`, or it is not split |
| Decode a matrix | `ldpc.Vibe(H, channel_probs=p, logical_observables=L)` | no split; try [faster settings](docs/vibe.md#settings-for-a-matrix) |

You rarely need to set `num_threads` ([threads](docs/options.md#threads-and-repair-memory)). On a matrix, a decoder returns
[corrections](docs/results.md) unless you pass `logical_observables`.

## Tuning

Check the split before you tune. Run `result = ldpc.recommended.tune(circuit)` to search for good settings on shots of your
circuit, then build `ldpc.Vibe(circuit, **result.keywords)` ([guide](docs/choosing.md#tuning-on-your-own-circuit)). To tune
by hand, start with these settings:

| Code | Try first | Then |
| --- | --- | --- |
| Surface up to d11, superdense d5 and d7, BB72 | the defaults | |
| Surface d13 to d19, near p = 5e-3 | `refinement=512` | 128 is faster at d19 |
| Superdense from d9, near p = 3e-3 | `refinement=128` | 512 from d11 |
| BB90 near p = 3e-3, BB144 from p = 3e-3 | `iterations_per_pass=[4, 8, 16]` with `refinement=512` | |
| Other codes | the steps below, in order | |

Time is relative to the default settings, in batches on one thread:

| Step | Keyword | Try | Time |
| --- | --- | --- | --- |
| 1. scale | `min_sum_normalization` | 0.8, 0.75 | about 1 |
| 2. repair | `refinement` | 128, 512 | 1 to 1.3, up to 2.5 with 512 |
| 3. paths | `ensemble_size` | 16, without `refinement=512` | 1.2 to 2 |
| 4. iterations | `iterations_per_pass` | `[2, 4, 8]`, `[4, 8, 16]` | 0.6 to 0.9 on bivariate bicycle codes, up to 1.7 on others |
| 5. passes | `iterations_per_pass`, one limit a pass | `[1, 2, 4, 2, 4]` | 1.1 to 3.3 |

A higher `refinement` often improves the accuracy at little cost, so try it early. Use the same shots to compare the values
in a step, and keep the best one for the next step. Then compare the final settings
with the defaults on new shots, with at least 100 failures each. Tune again if you change the distance or the noise.

## Common mistakes

- **Using the whole matrix by accident.** [Check the split](#split-the-detectors-first).
- **Missing probabilities.** With a matrix, pass the probability of each fault as `channel_probs`.
- **Treating `max_iterations` as a total.** In sector passing it is the limit for each pass.
- **Setting `passes`, `prior_policy` or `axes` when both sectors have observables.** By default half of the paths decode each
  sector. With these, an `iterations_per_pass` list whose length is not 3, and
  [a few other keywords](docs/sector_passing.md#observables-in-one-or-both-sectors), every path decodes both, which can take
  four times as long.
- **Comparing CPU and CUDA with default settings.** The defaults [differ](docs/gpu.md#differences-from-the-cpu).
- **Estimating the time of one shot from a batch.** Time `decode` instead.

## Rules for the code

Read the guide for the feature before you change it. Installing copies the package, so
[install and test again](docs/contributing.md) after every edit, and run the tests listed in the
[change-type table](docs/contributing.md#change-type-table).

- **Public API.** Extend an existing class or keyword before you add a new one. List a new keyword in `_KEYWORDS`
  (`python/ldpc/_decoders/keywords.py`) and run `python tests/interface/test_accept_set.py --write`.
- **Shared code.** `python/ldpc/_sector/` splits the detectors, and `python/ldpc/dem.py` reads detector error models. Numerical
  bounds are in `bp_numerics.hpp`, `channel_llr.hpp` and `bp_prior_rank.hpp`. Use these instead of writing your own.
- **Results.** Unless `member_cutoff="arrival"` is set, results must not depend on the number of threads or the vector width.
  Keep the order of updates, tie breaks, signed zeros, saturation and rounding. Solving one sector does not give a full
  correction.
- **Defaults.** Test a new default on shots that were not used to choose it.
- **Decoding loops.** Avoid allocations, locks, virtual calls and branches on options. Check input before the loop, with
  `LDPC_THROW`.
- **Dependencies.** `core/` must not include decoders, and CPU headers must not include CUDA. `python/ldpc/` needs only NumPy.
- **CUDA.** Keep borrowed buffers alive until all streams have finished, even after an error.
- **Bindings.** Register decoders in `src_python/module/decoder_specs.inc`. The build generates the stubs, except `_central.pyi`.
