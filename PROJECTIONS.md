# Subgroup matrices in the full network

**RTX 5060 Laptop GPU · Chrome WebGPU · 512 × 320**

Two replacement kernels now run inside the full 451-dispatch graph. Their individual GPU times fell by about 90%. The whole-frame change was small and timing spread was substantial. **The full model still misses 20 ms.** Keep the reference path for quality comparisons.

## Paired measurements

| Work | Reference median | Subgroup median | Speed ratio |
|---|---:|---:|---:|
| Input adapter, 16 → 32 | 1.688 ms | 0.150 ms | 11.28× |
| Output head, 32 → 4 | 0.377 ms | 0.039 ms | 9.55× |
| Network GPU time | 194.45 ms | 192.28 ms | 1.01× |
| Frame through queue completion | 198.35 ms | 196.00 ms | 1.01× |

The two projections directly consume the existing half-precision activation and weight buffers. The input kernel publishes both half and E4M3 results, including quantization in its timing. The output kernel converts to float32 and discards padded columns. Neither needs a CPU round trip or a separate conversion dispatch. The graph continues to run the original upstream feature conversion.

Kernel figures are medians of 12 alternating batches per implementation. Each batch uses GPU timestamps around four identical calls with live bindings, divided by four. This favors cached data. Whole-frame figures cover 16 samples per implementation, alternating order over four scenes, resetting history before each timed frame. The median here averages the two central values. A second run with 24 samples per implementation measured 196.85 and 195.20 ms. These short runs do not establish a stable 2 ms gain on other scenes or devices.

## Numerical checks

We replayed each projection in isolation against unchanged buffers and then compared displayed output with the same pose and reset seed. A repeated reference capture matched itself on all scenes. The replacement uses 16 × 8 × 8 FP16 subgroup operations, while upstream emulates grouped arithmetic explicitly.

| Scene | Different input FP16 values | Different E4M3 bytes | Different head values | Changed RGBA bytes with both replacements |
|---|---:|---:|---:|---:|
| Brass knot | 135 | 1 | 53 | 197,943 |
| Ceramics | 180 | 0 | 51 | 2 |
| Relief | 100 | 1 | 51 | 2 |
| Radial fins | 670 | 19 | 46 | 132,160 |

Each input comparison covers 5,242,880 values. Each head and RGBA comparison covers 655,360 values. Maximum absolute differences for frozen FP16 and head outputs were 0.000977 and 0.001953. Only 21 of 20,971,520 E4M3 bytes differed. The network amplified some changes. An RGBA byte count measures frequency, not magnitude. The separate two-frame experiment also showed differences after history feedback. Its half field compares raw bit patterns, so use the frozen replay for numeric error. No equivalence to NVIDIA output has been established.

## Where the time goes

Across three separately instrumented reference frames, FP8 matrix multiplication took 96.9–98.0 ms and window attention took 89.7–90.5 ms. Together these account for roughly 95% of summed dispatch times. Profiling used a separate compute pass per dispatch and introduces overhead. Even eliminating the two FP16 kernels would leave the frame far over budget.

The next useful test is an isolated, packed FP8 projection with the cost of decoding and requantization included. Attention must also change to reach 20 ms. An FP16 subgroup shortcut cannot be assumed to preserve the original FP8 reduction order.

## Run and inspect

With the local dependencies and compatible model described in [README](README.md), select **Full · subgroup projections** on a supported device. Switching to Full restores the original pipelines. The option is disabled if the required experimental API is absent. Chrome emitted deprecation warnings for subgroup load/store builtins on this version. Use the isolated lab profile for experiments.

- `npm run projections` runs the frozen-input comparison, first-frame checks and dispatch profiling.
- `npm run temporal` captures two-frame checks and a second timing sample.
- `node check.mjs --matrix` exercises the local viewer, including switching back to the reference backend. Start the viewer first.
- `npm test` checks the archived measurements without GPU access.

[Projection measurements](results/projections.json) · [Two-frame measurements](results/temporal.json) · [Original benchmark report](REPORT.md) · [Kernel source](projections.js)

Made with love by ADGSTUDIOS.
