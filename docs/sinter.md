# Sinter

Collect logical error rates over many circuits with [Sinter](sphinx/references.rst#circuits-and-windows). `SinterDecoder`
adapts any decoder class in this package for Sinter.

```python
import ldpc
import sinter
import stim
from ldpc.sinter_decoder import SinterDecoder

if __name__ == "__main__":
    circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3,
                                     rounds=3, after_clifford_depolarization=0.001)
    task = sinter.Task(circuit=circuit, decoder="vibe",
                       detector_error_model=circuit.detector_error_model())
    stats = sinter.collect(num_workers=4, tasks=[task], max_shots=100_000,
                           custom_decoders={"vibe": SinterDecoder(ldpc.Vibe)})
    print(stats[0].errors, "of", stats[0].shots, "shots failed")
```

Keep the `if __name__ == "__main__":` line, because the workers import your script.

Pass `detector_error_model` to each task. Without it, Sinter spends time splitting errors for matching decoders, and
`SinterDecoder` joins the parts again. Because a detector error model has no gates, `Vibe` falls back to the whole matrix and
fails more often when coordinates do not distinguish X from Z, as in the bivariate bicycle circuits in this repository. If a
fourth coordinate gives only colours, `Vibe` raises an error asking for the circuit. In both cases, pass
`SinterDecoder(ldpc.Vibe, circuit=circuit)`. One circuit works for every noise rate.

The [getting started notebook](../examples/getting_started.ipynb) plots the logical error rates of a colour code this way. It
starts a worker on every core and shows Sinter's progress in one table.

## From the command line

The `sinter` command loads `ldpc_vibe`, `ldpc_bp_lsd` and `ldpc_bp_osd` from `sinter_decoders`:

```bash
sinter collect --circuits circuit.stim --decoders ldpc_vibe --processes 4 --max_shots 100000 \
    --custom_decoders_module_function "ldpc.sinter_decoder:sinter_decoders"
```

To use a window or other settings, write a function that returns a dictionary, for example in `mine.py`:

```python
import ldpc
from ldpc.sinter_decoder import SinterDecoder

def decoders():
    return {"windowed": SinterDecoder(ldpc.Vibe, window=8, commit=5)}
```

Set `PYTHONPATH=.` so Sinter can import it:

```bash
PYTHONPATH=. sinter collect --circuits circuit.stim --decoders windowed --processes 4 --max_shots 100000 \
    --custom_decoders_module_function "mine:decoders"
```

## Configuring `SinterDecoder`

`SinterDecoder` takes a class and its keywords, for example `SinterDecoder(ldpc.BpOsdDecoder, max_iterations=20)`. It accepts
`Vibe` and the five single decoder classes.

### Decoder names

You can choose any key in `custom_decoders`. `sinter_decoders(SinterDecoder(ldpc.Vibe))` builds a dictionary with the
standard name:

| Decoder | Standard name |
| --- | --- |
| `Vibe` | `"ldpc_vibe"`, or `"ldpc_vibe_osd"` and `"ldpc_vibe_bp"` depending on `repair` |
| `Vibe`, `method="sector_passing"` | `"ldpc_vibe_sector"` |
| `Vibe`, `method="full"` | `"ldpc_vibe_full"`, `"ldpc_vibe_full_osd"`, `"ldpc_vibe_full_bp"` |
| `BpLsdDecoder`, `BpOsdDecoder`, `BpDecoder` | `"ldpc_bp_lsd"`, `"ldpc_bp_osd"`, `"ldpc_bp"` |
| The same with `method="sector_passing"` | `"ldpc_bp_lsd_sector"`, `"ldpc_bp_osd_sector"`, `"ldpc_bp_sector"` |

With `passes=4, iterations_per_pass=[1, 2, 4, 2]`, `_sector` becomes `_4_pass`. The `name` attribute of a `SinterDecoder`
holds this string. A decoder with a window, a backend or a higher order may have no standard name. Choose a key yourself,
such as `{"windowed": SinterDecoder(ldpc.Vibe, window=10)}`.

## Using the CPU and GPU together

Use `SinterSampler(ldpc.Vibe)` instead of `SinterDecoder(ldpc.Vibe)` to run the GPU and all CPU workers on the same tasks. It
also chooses the batch size. On the CPU only, it is no faster. Sinter rejects `count_detection_events` and
`count_observable_error_combos` with a sampler.

## Workers and batch size

Set `max_batch_size=65_536` on both the CPU and the GPU. Sinter sizes batches by time, up to about one second per call, but
defaults to at most 1,024 shots. That is too small to fill a GPU, and on the CPU it slows down small codes.

- **On the CPU**, start one worker per core. Sinter pins worker `k` to CPU `k`. Use `allowed_cpu_affinity_ids` to select
  other CPUs.
- **On CUDA**, start two workers so one samples while the other decodes. Give each a share of GPU [memory](gpu.md#memory)
  with `SinterDecoder(ldpc.Vibe, backend="cuda", memory_budget=0.4)`. On large circuits at high noise, one worker is just as
  fast.
- **For large circuits**, fewer workers with several threads each can be faster. Pass
  `SinterDecoder(ldpc.Vibe, num_threads=8)` and set `allowed_cpu_affinity_ids=[]` in `sinter.collect` so threads are not
  pinned to one CPU.

### The full rate of a GPU

Sinter is not the fastest way to use a GPU. Each worker samples shots on one CPU core before decoding them, and each task
builds a separate decoder and starts with small batches. The table below gives the throughput of `Vibe` on one NVIDIA GH200
with ldpc 3.0.0 for `superdense_uniform_d9_p1e-3.stim` from `stim_circuits/`, once batches reach full size
([rows](../benchmarks/data/settings.csv)):

| Call | Shots per batch | Shots per second |
| --- | --- | --- |
| Sinter, one worker | 65,536 | 200,000 |
| Sinter, two workers, 16 GiB of memory each | 65,536 | 240,000 |
| The script below on that circuit, four sampling processes | 250,000 | 277,000 |
| `batch_decode` only, with the shots already in memory | 262,144 | 277,000 |

For long runs, sample in worker processes and call `batch_decode` directly, as shown here for a surface code:

```python
from multiprocessing import Pool

import ldpc
import stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=5, rounds=5,
                                 after_clifford_depolarization=0.001)

def sample(shots):
    sampler = circuit.compile_detector_sampler()
    return sampler.sample(shots, separate_observables=True, bit_packed=True)
```

Bit-packed arrays copy faster between processes, and `batch_decode` accepts them directly.

```python
if __name__ == "__main__":
    failures = shots = 0
    with Pool(4) as pool:
        decoder = ldpc.Vibe(circuit, backend="cuda")
        for packed, flips in pool.imap(sample, [250_000] * 16):
            predicted = decoder.batch_decode(packed, bit_packed=True)
            failures += (predicted != flips).any(axis=1).sum()
            shots += len(predicted)
    print(f"{failures} of {shots:,} shots failed")
```

See the [Sinter API](sphinx/api/sinter.rst) for every keyword.
