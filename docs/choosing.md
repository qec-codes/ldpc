# Choosing a decoder

Start with `ldpc.Vibe`. Its defaults suit most problems, and [`tune`](#tuning-on-your-own-circuit) looks for better
settings on your circuit.

| Problem | Call |
| --- | --- |
| A Stim circuit or detector error model | `ldpc.Vibe(circuit)` |
| A matrix | `ldpc.Vibe(H, channel_probs=p)` ([faster settings](vibe.md#settings-for-a-matrix)) |
| One BP decoder on a circuit | `ldpc.BpLsdDecoder(circuit, method="sector_passing")` |
| One BP decoder on a matrix | `ldpc.BpLsdDecoder(H, channel_probs=p)` or `ldpc.BpOsdDecoder` |
| Reliabilities from your own decoder | `ldpc.LsdDecoder` or `ldpc.OsdDecoder` |
| A stream, or a very long record | `ldpc.Vibe(circuit, window=(3 * d + 1) // 2, commit=d)` at distance `d` ([windows](windows.md#choosing-the-window-size)) |
| Error rates | `SinterDecoder(ldpc.Vibe)` ([example](sinter.md)) |

Use `decode` for single shots and `batch_decode` for many. For millions of shots, [build with
CUDA](gpu.md#building-with-cuda) and pass `backend="cuda"`.

## Speed and accuracy settings

On large codes near these error rates, a longer [repair](repair.md#refinement) or more iterations make `Vibe` fail less
often:

| Circuit | Setting | Failures, against the defaults | Time |
| --- | --- | --- | --- |
| Superdense d15, p = 3e-3 | `refinement=128` | 669 against 803 in 200,000 shots | 1.1 times |
| Superdense d15, p = 3e-3 | `refinement=512` | 537 against 803 in 200,000 shots | 1.7 times |
| Surface d19, p = 5e-3 | `refinement=512` | 54 against 93 in 200,000 shots | 1.4 times |
| BB144, p = 5e-3 | `iterations_per_pass=[4, 8, 16], refinement=512` | 450 against 1,251 in 400,000 shots | 0.8 times |

The first two also help on superdense codes from d9 and d11, the third on surface codes from d13, and the last on BB144
from p = 3e-3 and on BB90 near 3e-3. The times are for batches on one thread of an NVIDIA GH200. For single shots on eight
threads, the last setting takes 1.3 to 1.5 times as long as the defaults.

## Tuning on your own circuit

[`tune`](sphinx/api/recommended.rst) tries passes, iterations, paths, refinement and the min-sum scale on a circuit or
detector error model with observables:

```python
import ldpc
import stim
from ldpc.recommended import tune

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=6,
                                 after_clifford_depolarization=0.001)
result = tune(circuit, seconds=10)
print(result)
decoder = ldpc.Vibe(circuit, **result.keywords)
```

It compares the best settings with the defaults on fresh shots and prints their failures and times. `result.keywords`
holds a setting that fails less often than the defaults, or a faster one not shown to fail more. If there is none, the
defaults stay. On BB144 at p = 5e-3, five minutes on four cores of an NVIDIA GH200 found a setting with 58 failures
against 156 in 49,152 shots, at 0.98 times the time.

- **What to vary.** `vary=["iterations_per_pass", "refinement"]` tries only these keywords.
  `vary={"min_sum_normalization": [0.7, 0.8, 0.9]}` tries your own values.
- **How long.** The default `seconds=60` suits small circuits. For a code as large as BB144, vary two keywords for five
  minutes. If it prints "Not enough failures to decide", increase `seconds` or use `backend="cuda"`.
- **What is timed.** Single shots on the CPU and batches on CUDA. For large CPU batches pass `num_threads=1`: it times
  one shot on one thread, which with sector passing is close to the time each core of a batch needs per shot.
- **Other decoders.** Pass `decoder=ldpc.BpLsdDecoder`, `BpOsdDecoder` or `BpDecoder`, for example with
  `method="sector_passing"`. `tune(circuit, window=6)` keeps the window and tunes sector passing inside it.

Run `tune` with nothing else running, and again when the noise or the distance changes. It does not take a matrix. There,
vary one setting at a time on the same shots: `min_sum_normalization`, `refinement`, `ensemble_size`, then
`max_iterations`.
