# ldpc

`ldpc` decodes quantum and classical error-correcting codes. Given a Stim circuit, it predicts the logical flips of each
shot. Given a parity-check matrix, it finds the errors. It runs on the CPU and on NVIDIA GPUs.

Guides, API reference and benchmarks: [qec.codes/ldpc](https://qec.codes/ldpc/).

```bash
python -m pip install "ldpc[examples]"
```

This installs Stim, Sinter and SciPy for the examples. `ldpc` itself needs only NumPy. The PyPI packages run on the CPU. For
CUDA support, [build from the repository](docs/gpu.md#building-with-cuda). See [Installation](docs/installation.md) for
supported systems.

## Decode a circuit

Pass the circuit itself. `Vibe` uses it to split the detectors into [X and Z sectors](docs/sector_passing.md) and decodes them
in turn, which is much faster than decoding the whole matrix and usually fails less often.

```python
import ldpc
import stim

circuit = stim.Circuit.generated("surface_code:rotated_memory_x", distance=3, rounds=6,
                                 after_clifford_depolarization=0.001)
sampler = circuit.compile_detector_sampler(seed=1)
dets, actual = sampler.sample(100_000, separate_observables=True)
predicted = ldpc.Vibe(circuit).batch_decode(dets)
failures = (predicted != actual).any(axis=1)
print(failures.sum(), "of", len(failures), "shots failed")
```

## Decode a matrix

`channel_probs` is the error probability, given as one number or one per column.

```python
import ldpc
import numpy as np

H = np.array([[1, 1, 0], [0, 1, 1]])
syndromes = np.array([[1, 0], [1, 1], [0, 0]])
corrections = ldpc.Vibe(H, channel_probs=0.05).batch_decode(syndromes)
print(corrections)
```

## Decoders

| Class | What it does |
| --- | --- |
| [`Vibe`](docs/vibe.md) | Runs several belief propagation (BP) decoders on each shot. Start here |
| [`BpLsdDecoder`, `BpOsdDecoder`](docs/repair.md) | Runs one BP decoder and repairs unconverged shots with LSD or OSD |
| [`BpDecoder`](docs/bp.md) | Runs BP only |
| [`SinterDecoder`](docs/sinter.md) | Runs any of these in Sinter |

`ldpc.recommended.tune(circuit)` searches for better settings on [your own circuit](docs/choosing.md#tuning-on-your-own-circuit).

## Documentation

- **Start:** [notebook](examples/getting_started.ipynb) ([on a GPU](examples/getting_started_gpu.ipynb)), [quick start](docs/usage.md),
  [choosing a decoder](docs/choosing.md), [migrating from ldpc v2](docs/from_v2.md).
- **Guides:** [sector passing](docs/sector_passing.md), [layers](docs/layers.md), [sliding windows](docs/windows.md),
  [CUDA](docs/gpu.md), [C++](docs/cpp.md), [the command line](docs/usage.md#decoding-a-file-from-the-command-line),
  [results](docs/results.md), [quantisation](docs/quantization.md).
- **Reference:** [API](docs/sphinx/api/index.rst), [options](docs/options.md), [benchmarks](docs/benchmarks.md),
  [tools for codes, GF(2) and error models](docs/usage.md#tools-around-a-decoder), [papers](docs/sphinx/references.rst).
- **Repository:** [examples](examples), [circuits](stim_circuits/README.md), [contributing](docs/contributing.md).

## Citing

Please cite the paper for each method you use ([BibTeX](docs/sphinx/references.rst#citing-ldpc)):

- **`Vibe`, and refinement of LSD or OSD:** Koutsioumpas et al.,
  [Colour codes reach surface code performance using Vibe decoding](https://arxiv.org/abs/2508.15743) (2025).
- **LSD:** Hillmann et al., [Localized statistics decoding for quantum low-density parity-check
  codes](https://doi.org/10.1038/s41467-025-63214-7), Nature Communications 16, 8214 (2025).
- **BP and BP+OSD:** Roffe et al., [Decoding across the quantum low-density parity-check code
  landscape](https://doi.org/10.1103/PhysRevResearch.2.043423), Physical Review Research 2, 043423 (2020).

`ldpc` 3 is by Stergios Koutsioumpas, Holly Farler and Joschka Roffe, under the MIT licence ([LICENSE](LICENSE),
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
