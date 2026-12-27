# CUDA

This page shows how to decode large batches, thousands to millions of shots at once, on an NVIDIA GPU.

```python
import ldpc
import stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=6,
                                 after_clifford_depolarization=0.001)
sampler = circuit.compile_detector_sampler(seed=1)
dets, actual = sampler.sample(100_000, separate_observables=True)
decoder = ldpc.Vibe(circuit, backend="cuda")
predicted = decoder.batch_decode(dets)
print((predicted != actual).any(axis=1).sum(), "of", len(dets), "shots failed")
```

Every decoder class accepts `backend="cuda"`, including with windows. Pass `method="full"` if a circuit or
model does not split into [sectors](sector_passing.md).

Single shots are faster on the CPU. At p = 1e-3, some batches of `Vibe(circuit)` are also faster on eight cores of an
AMD Ryzen 9 9950X than on an NVIDIA GeForce RTX 5090: BB144, BB72 with one check type, superdense codes from d = 13 and
surface codes from d = 17.

## Building with CUDA

You need an NVIDIA GPU of compute capability 8.0 or newer, CUDA 13.0 or newer with `nvcc` on the `PATH`, CMake 3.24 or newer,
pip 22.1 or newer, and [Git and a C++20 compiler](installation.md#building-from-source). Remove an installed `ldpc` first,
because pip keeps a package of the same version:

```bash
python -m pip uninstall -y ldpc
python -m pip install "git+https://github.com/qec-codes/ldpc" --config-settings=cmake.define.LDPC_ENABLE_CUDA=ON
```

It compiles for the detected GPUs. If none is found, it compiles for capabilities 9.0 to 12.0 and takes longer. For one GPU
type the compiler needs about four hours of processor time, so allow at least half an hour on eight cores. Add `-v` to see
its progress. To target a specific GPU, add an option such as
`--config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=80-real`.

| Error on first use | Remedy |
| --- | --- |
| `no kernel image is available` | Build for this GPU's architecture |
| `CUDA driver version is insufficient` | Install a driver for CUDA 13 (R580 or newer) |
| `the provided PTX was compiled with an unsupported toolchain` | Install a newer driver, or build with `-real` |

## Differences from the CPU

| Setting | CPU | CUDA |
| --- | --- | --- |
| Precision of sector passing | `"i16"` | `"f32"` |
| `layered` on a matrix | False | True |
| Circuits with one sector | First path that works | Cheapest path |
| [Logicals in both sectors](sector_passing.md#observables-in-one-or-both-sectors), one sector per logical | Four paths per sector | Four passes per path |
| [Corrections](results.md#full-corrections) from `Vibe(circuit)` | Available by default | Requires `proof="syndrome"` |
| [Repairs](sector_passing.md#repair) with `proof="syndrome"` | After each path, and also from the first test | After each path |
| [Joint repair](sector_passing.md#joint-repair) with `proof="syndrome"`, or in a window as wide as the circuit | On | Off |

A few predictions differ, but `Vibe(circuit)` fails about as often on both. To compare the two shot by shot without a window
when all logicals are in one sector, pass `precision="f32"` on the CPU, and also `stop_at_first_valid_path=False` if the
circuit has only one sector. On a matrix, pass `layered=True` on both.

### Layers on a matrix

On a matrix the GPU visits the checks in [layers](layers.md), which is faster on large codes. On the matrix of a single
sector, large superdense and surface codes can fail more often with layers. Try `layered=False` in that case. Single shots
will be slower.

## Choosing the precision

| Decoder | Advice |
| --- | --- |
| Sector passing | Keep `"f32"`. `"i8"` and `"i16"` require `prior_policy="feedback"` and are slower |
| `Vibe` on a matrix | Use `"i16"` for large batches. It is faster and fails about as often. Small batches can be slower |
| `BpLsdDecoder` on a matrix | Try `"i8"` for batches. A single shot can take longer |

[Compare the failure rates](quantization.md#choosing-a-format) of two formats on your shots.

## Memory

### Chunk size

Pass a batch of any size. The decoder splits it into chunks that fit in free GPU memory, leaves about 5 % of total GPU memory
free, and reuses the allocation on later calls. For `Vibe(circuit)`, chunk size does not change predictions.

If programs or decoders share a GPU, set one of the first two limits. Otherwise, a large batch on one leaves the others with
small chunks and can make them several times slower, without a warning, until you call `decoder.trim()`.

| Keyword | Limits | Works on |
| --- | --- | --- |
| `memory_budget=2**30` | Working memory in bytes, or a fraction such as `0.25` | `Vibe` with sector passing |
| `chunk_shots=4096` | Shots per chunk | Every decoder; with sector passing, `Vibe` alone |
| `repair_memory=2**29` | Repair memory in bytes | Every decoder with a repair |

- `decoder.trim()` releases the GPU memory of `Vibe(circuit)`. Without a window, `decoder.device_bytes_held` returns the
  bytes held.
- If the default refinement does not fit, the decoder disables it and warns. If you set a memory limit, it raises an error.
  Pass `refinement=0` or increase `repair_memory`.

### Limits

| Limit | Value |
| --- | --- |
| Shots per chunk | 65,535 (16,383 on a matrix with three or more members and a repair) |
| Members on a matrix, or paths in sector passing | 128 on a matrix and 4,096 in sector passing, as on the CPU |
| Checks for refined LSD-0 | At most 22,528, and at most the fault count. `Vibe(circuit)` repairs other sectors without refinement |
| Detectors per fault and prior for [joint repair](sector_passing.md#joint-repair) | At most 32 and one half. Above either, joint repair is skipped |
| Concurrent calls on one decoder | One |

## Plans and counters

See [Results](results.md#execution-plan) to inspect them, and [shared calls](sphinx/api/results.rst) to decode arrays already
on the GPU.
