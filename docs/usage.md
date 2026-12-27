# Quick start

Decode shots from a Stim circuit or syndromes from a matrix. Build the decoder once, then decode one shot or a batch.

```python
import ldpc
import stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=6,
                                 after_clifford_depolarization=0.001)
sampler = circuit.compile_detector_sampler(seed=1)
dets, actual = sampler.sample(100_000, separate_observables=True)
decoder = ldpc.Vibe(circuit)
one = decoder.decode(dets[0])
predicted = decoder.batch_decode(dets)
failures = (predicted != actual).any(axis=1)
print(one, failures.sum(), "of", len(failures), "shots failed")
```

`dets` has one row per shot and one column per detector. `predicted` has one column per logical observable. A shot fails when
`predicted` differs from the sampled flips `actual`.

The same decoder also returns the likely errors:

```python
shot = dets[dets.any(axis=1)][0]     # the first shot with a detection
print("errors of one shot:", decoder.decode_correction(shot).nonzero()[0])
corrections = decoder.batch_decode_correction(dets)
```

`corrections` has one column per error of the circuit. Errors that flip the same detectors and observables share a column.
[`compile_dem`](sphinx/api/dem.rst) gives the flips of each column. In windows and on the GPU,
[corrections](results.md#full-corrections) require `proof="syndrome"`.

| | Logical flips | Likely errors |
| --- | --- | --- |
| One shot | `decode(shot)` | `decode_correction(shot)` |
| Many shots | `batch_decode(shots)` | `batch_decode_correction(shots)` |

Decode single shots as they arrive. Paths run in parallel across cores. Recorded shots are much faster as a batch.

Examples below reuse these names.

## Decoding a circuit

Pass a `stim.Circuit` to any class, or a detector error model if you only have that. From a model, `Vibe` finds the X and Z
checks from the detector coordinates. Do not build the model with `decompose_errors=True`. On split errors, decoders warn,
treat each part as a separate error, and fail more often (many times more often on colour codes).

## Decoding a matrix

`H` has one row per check and one column per error, called a **fault**. Pass one probability per fault, or one number for
all.

```python
H = [[1, 1, 0], [0, 1, 1]]
L = [[1, 0, 0]]
errors = ldpc.Vibe(H, channel_probs=0.05).decode([1, 0])
logical = ldpc.Vibe(H, channel_probs=0.05, logical_observables=L)
print(errors, logical.decode([1, 0]), logical.decode_correction([1, 0]))
```

This prints `[1 0 0] [1] [1 0 0]` (errors, logical flip, and underlying errors). Lists, NumPy arrays and SciPy sparse
matrices all work.

![A batch on a matrix: a row of checks per shot goes in, a row of errors or logical flips comes out](figures/matrix.svg)

- Pass `logical_observables` (one row per observable) to return logical flips.
- `channel_llrs=` accepts `log((1 - p) / p)` instead of probabilities. Windows require `channel_probs`. On the CPU, `Vibe`
  with several members and repair clamps values above 27.6 to 27.6.
- Probabilities must be between 0 and 1. Min-sum, product-sum, `OsdDecoder` and `LsdDecoder` clamp values above 1/2 to just
  below 1/2. On the CPU, `Vibe` with repair rejects negative `channel_llrs`.
- Try [three settings](vibe.md#settings-for-a-matrix) for faster decoding.
- Set [new probabilities](vibe.md#changing-the-probabilities) on an existing decoder.

## Batches and threads

A call uses as many cores as it can, up to `OMP_NUM_THREADS`. Pass `num_threads=1` to run a call on one thread. Use one
decoder per thread of your program. Find a good batch size:

```python
from ldpc.recommended import batch_size

best = batch_size(decoder, circuit)
print(best.shots, best.shots_per_second)
```

Every `batch_decode` also accepts and returns Stim `b8` rows (eight bits per byte):

```python
dets8, actual8 = sampler.sample(100_000, separate_observables=True, bit_packed=True)
predicted8 = decoder.batch_decode(dets8, bit_packed=True)
print((predicted8 != actual8).any(axis=1).sum(), "shots failed")
```

## Decoding a file from the command line

`ldpc predict` decodes files written by Stim, and `ldpc count_mistakes` compares the predictions with the true flips:

```bash
stim gen --code surface_code --task rotated_memory_x --distance 5 --rounds 20 \
    --after_clifford_depolarization 0.001 --out circuit.stim
stim detect --in circuit.stim --shots 100000 --out shots.b8 --out_format b8 --obs_out flips.01
ldpc predict --circuit circuit.stim --in shots.b8 --out predictions.01
ldpc count_mistakes --circuit circuit.stim --in shots.b8 --obs_in flips.01 --window 8 --commit 5
```

The last command prints `MISTAKES / SHOTS`. The error rate and the shots per second go to standard error. Pass any
[decoder keyword](options.md) as an option, such as `--refinement 128`, `--iterations_per_pass 4,8,16` or `--backend cuda`.
An option without a value is `True`. The probabilities and observables come from the circuit. The other options are:

| Option | Meaning |
| --- | --- |
| `--circuit` or `--dem` | The circuit (recommended, because the decoder finds the sectors from it), or its detector error model |
| `--in`, `--out` | Detection events and results (standard input and output if omitted) |
| `--obs_in` | True flips for `count_mistakes`. Pass `--in_includes_appended_observables` if every shot ends with them |
| `--in_format`, `--out_format`, `--obs_in_format` | `01`, `b8`, `r8`, `hits` or `dets`, when not given by the file extension |
| `--decoder`, `--num_threads` | `vibe`, `bp_lsd`, `bp_osd` or `bp`, and the number of CPU threads |
| `--config` | JSON file with the `configuration()` of a decoder, instead of `--decoder` and keywords |

`python -m ldpc predict` is the same program. Use it on Windows if `ldpc.exe` is blocked.

## Decoding without Python

`ldpc-decode` is a C++ program that makes the same predictions from files in the formats `b8` and `01`. It does not start
Python, and it can answer shots one at a time as they arrive. [Using ldpc from C++](cpp.md) shows how to build and use it.

## Tools around a decoder

| Module | Purpose |
| --- | --- |
| [`ldpc.dem`](sphinx/api/dem.rst) | Convert circuits to matrices (`compile_dem`) and iterate over errors (`iter_mechanisms`) |
| [`ldpc.sector`](sphinx/api/sectors.rst) | Two-sector models (`SectorModel`) and detector splits (`find_partition`, `split_detectors`) |
| [`ldpc.recommended`](sphinx/api/recommended.rst) | `tune` settings and measure `batch_size` |
| [`ldpc.window`](sphinx/api/window.rst) | Run your own decoder in windows (`SlidingWindowDecoder`) and get `detector_rounds_from_coordinates` |
| [`ldpc.sinter_decoder`](sinter.md) | Collect error rates in Sinter (`SinterDecoder`, `SinterSampler`, `sinter_decoders`) |
| [`ldpc.schedules`, `ldpc.utils`](layers.md#options-and-helpers) | Set update order and layers (`AxisScheduleSpec`, `colouring`) |
| [`ldpc.codes`](sphinx/api/binary.rst) | Small codes (`hamming_code`), `compute_code_dimension`, `girth`, `count_cycles`, `load_alist`, `save_alist` |
| [`ldpc.protograph`](sphinx/api/protograph.rst) | Build quasi-cyclic codes (`array`, `to_binary`) |
| [`ldpc.mod2`](sphinx/api/binary.rst) | GF(2) algebra (`matmul`, `solve`, `rank`, `nullspace`), `logicals`, distance upper bounds (`estimate_distance`) |
| [`ldpc`](sphinx/api/runtime.rst) | Hardware support (`simd_backend`, `capabilities`, `memory_budget`) and warnings |

```python
checks = ldpc.dem.compile_dem(circuit).check_matrix
girth = ldpc.codes.girth(checks)
print(ldpc.mod2.rank(checks), girth, ldpc.codes.count_cycles(checks, girth))
```

This prints `48 4 6094`: rank, girth and number of 4-cycles.

See [choosing a decoder](choosing.md) and [results](results.md) next.
