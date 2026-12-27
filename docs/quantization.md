# Quantisation

This page shows how to store BP messages as small integers, which can make batches faster.

```python
import ldpc

H = [[1, 1, 0], [0, 1, 1]]
decoder = ldpc.BpLsdDecoder(H, channel_probs=0.05, precision="i8", fractional_bits="auto")
print(decoder.decode([1, 0]))
```

## Choosing a format

| `precision=` | Typical use |
| --- | --- |
| `"f32"` | Default for most decoders |
| `"i16"` | Default for sector passing on the CPU. Use on CUDA for [large batches on a matrix](gpu.md#choosing-the-precision) |
| `"i8"` | Batches of BP+LSD without sector passing, if it is faster on your circuit and processor |
| `"f64"` | Numerical checks and the exact product-sum rule |

Integer formats support min-sum only, and on the CPU all members of a matrix ensemble must use the same axis. `"i16"` fails
about as often as `"f32"`. Compare formats on the same shots at your target noise rate. As noise falls, the failure rate of a
narrower format can level off sooner.

## Step and range

Messages are stored in steps of `2**-fractional_bits`. Adding a fractional bit makes the step finer and halves the maximum
message. Too small a range clips strong evidence, so more shots fail.

The table lists the default bits (valid range in brackets):

| Decoder | `"i8"` | `"i16"` |
| --- | --- | --- |
| `BpDecoder` | 1 (0 to 6) | 5 (0 to 14) |
| `BpLsdDecoder`, `BpOsdDecoder` | 2 (0 to 6) | 5 (0 to 14) |
| `Vibe` on a matrix | 1, or 3 for 16 or more members (0 to 6) | 5 (5 to 8, CUDA 0 to 14) |
| Sector passing | 1 (0 to 3) | 6 (5 to 8) |

`BpDecoder` and `Vibe` on a matrix default to 2 bits in `"i8"` on the vertical schedule. When the decoder is built,
`fractional_bits="auto"` selects the finest step that fits the probabilities and initial messages, and warns if no step fits.

### Saturation in 8-bit sector passing

Keep the default of one bit. Using 2 or 3 bits disables [joint repair](sector_passing.md#joint-repair) and fails more often
than `"f32"`. Surface codes fail up to 1.2 times as often (`"auto"` picks 2). Bivariate bicycle and distance-5 and 9
superdense codes fail more often (many times as often on one path). Bivariate bicycle codes also fail more often with
`"auto"`, which picks 0 bits.

## QuantizationWarning

An integer format that you set gives one warning for each kind of risk. A default integer format warns only of a serious
risk:

| Warning text | Meaning |
| --- | --- |
| `integer quantisation, for information` | Some probabilities share a step. No action is needed |
| `integer quantisation, calibrate` | The step or range is tight. Compare with `"f32"` |
| `integer quantisation, high risk` | Use another format. Probabilities are cut off, no step fits, or a similar circuit failed more often |
| `integer quantisation: N distinct outcomes` | Combines warnings for a window's decoders. Read each one |

Silence the warning:

```python
import warnings

warnings.filterwarnings("ignore", category=ldpc.QuantizationWarning)
```

For Sinter, set `PYTHONWARNINGS="ignore:integer quantisation"` in the environment first. With integer messages on the CPU or
in sector passing, `decoder.quantization` is a dict of details. With `window=`, read `explain()["quantization"]`.
