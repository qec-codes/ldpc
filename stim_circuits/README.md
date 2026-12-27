# Circuits

These are memory experiments with uniform circuit noise at p = 0.001 for the examples, tests and
[benchmarks](../benchmarks/README.md).

```python
import ldpc, stim
circuit = stim.Circuit.from_file("stim_circuits/superdense_uniform/superdense_uniform_d5_p1e-3.stim")
decoder = ldpc.Vibe(circuit)
```

| Folder | Code | Distances |
| --- | --- | --- |
| `superdense_uniform/` | Colour code, [superdense cycle](https://arxiv.org/abs/2312.08813) | 3 to 21 |
| `bb_uniform/` | Bivariate bicycle codes [[72,12,6]], [[90,8,10]] and [[144,12,12]] | 6, 10, 12 |

The first set was generated with [chromobius](https://github.com/quantumlib/chromobius) v1.0.0 (Apache-2.0) and the second
with [SlidingWindowDecoder](https://github.com/gongaa/SlidingWindowDecoder) (MIT). See the
[notices](../THIRD_PARTY_NOTICES.md#tracked-in-the-source-tree) for both licences.

The number of rounds equals the distance. Bivariate bicycle files ending in `_xz` have detectors for both check types. Files
ending in `_x` have detectors only for X checks. All circuits are X memory experiments, except
`bb72_uniform_d6_p1e-3_xz.stim`, which is a Z memory experiment.

## Changing the error rate or the number of rounds

Replace `0.001` in the text of a file to change the error rate, and the `REPEAT` count to change the number of rounds:

```python
text = open("stim_circuits/superdense_uniform/superdense_uniform_d5_p1e-3.stim").read()
circuit = stim.Circuit(text.replace("(0.001)", "(0.003)"))   # p = 0.003
circuit = stim.Circuit(text.replace("REPEAT 3 {", "REPEAT 48 {"))   # 50 rounds: REPEAT is the number of rounds minus 2
```

In a bivariate bicycle file, `REPEAT` is the number of rounds minus 1. The superdense circuit of distance 3 has no `REPEAT`
block.

Generate a surface code circuit with Stim:

```python
d, p = 5, 0.001
stim.Circuit.generated("surface_code:rotated_memory_x", distance=d, rounds=d, after_clifford_depolarization=p,
                       before_round_data_depolarization=p, before_measure_flip_probability=p,
                       after_reset_flip_probability=p)
```

## How the files were made

In a checkout of chromobius, run:

```bash
tools/gen_circuits --out_dir OUT --style superdense_color_code_X --rounds d --noise_model uniform \
    --diameter 3 5 7 9 11 13 15 17 19 21 --noise_strength 0.001
```

Bivariate bicycle files have a header with the generator call and revision. `bb72_uniform_d6_p1e-3_x.stim` has no header.
