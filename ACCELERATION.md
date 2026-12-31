# Full graph acceleration in Chrome WebGPU

**The full 451-dispatch graph reached 76.75 ms median at 512 × 320 on an RTX 5060 Laptop GPU.** The reference took 197.40 ms in the same test. This 2.57× improvement leaves another 3.84× to reach 20 ms. Results describe independent OpenDLSS-NR experiments. They do not establish equivalence with NVIDIA's DLSS 5 product.

## Which change helped?

| Mask | Change from the reference | Network GPU median | Frame median | Frame p95 |
|---:|---|---:|---:|---:|
| 0 | None | 193.86 ms | 197.40 ms | 198.91 ms |
| 1 | FP8 matrix kernels | 144.94 ms | 148.25 ms | 150.18 ms |
| 2 | Window attention | 123.59 ms | 127.10 ms | 130.41 ms |
| 3 | Both | 74.59 ms | 78.05 ms | 79.57 ms |
| 7 | Both plus the two FP16 projections | 72.67 ms | 76.75 ms | 79.22 ms |

Each configuration ran five timed frames on each of four scenes with rotated test order, giving 20 observations per row. These frames reset history and seed before each pose so each mode saw a comparable starting point. Wall time includes the scene, feature extraction, network, presentation and queue completion. It excludes initial compilation, display refresh, pixel readback and input. Quantiles use linear interpolation. See [the samples](results/hotbench.json) and [test harness](hotbench.js).

### Where the GPU time went

Separate timestamp profiling of two frames per path gave these averages. Splitting the compute pass for instrumentation adds overhead.

| Dispatch group | Calls per frame | Reference | Approximate |
|---|---:|---:|---:|
| FP8 matrix multiplication | 358 | 97.44 ms | 47.32 ms |
| Shifted-window attention | 62 | 89.45 ms | 18.26 ms |

- The matrix path retains the upstream packed E4M3 storage, lookup tables, input permutations, partitioning, skip connections and output publication. It rescales decoded values into half precision, then four 32-lane subgroups multiply 16 × 16 tiles. Input decoding and the shared memory transfers are inside the timed kernels. This uses FP16 arithmetic on FP8 data. No native FP8 instructions are claimed.
- The attention path keeps the window layout, normalization, bias, softmax and output encoding. It replaces the fixed-point reductions with vector dot products in float32 and rounds each group to half precision. The resulting change in numerical behavior is deliberate.
- Mask 7 also enables the [earlier input and output projection kernels](PROJECTIONS.md). The compact 64-unit shader is excluded from all timing tables here.

## Pixel changes

One reset-frame comparison per scene, at 512 × 320. The four channels include opaque alpha. Mean absolute errors in this table are averaged across RGBA on a 0–255 scale. Peak error is a single channel. Repeated reference captures had zero changed bytes.

| Scene | Approximate vs reference MAE | Peak |
|---|---:|---:|
| Brass knot | 0.853 | 21 |
| Ceramics | 1.484 | 27 |
| Relief | 1.421 | 22 |
| Radial fins | 0.495 | 23 |

The average can hide local artifacts, especially against large flat backgrounds. This comparison measures departure from the same third-party checkpoint under reference arithmetic. It does not measure realism or agreement with NVIDIA output. See [model provenance and limitations](REPORT.md).

## Continuous motion at 320 × 320

We reset history once per scene and mode and then kept it active for five warmups and 30 timed rotations. Each of four scenes ran reference first, accelerated second. Both modes saw the same rotation sequence. Order effects, clock changes and thermal behavior remain possible. This tests a different resolution and timing protocol from the first table.

| Path | Observations | Median | p95 | Maximum | Under 20 ms |
|---|---:|---:|---:|---:|---:|
| Reference | 120 | 90.40 ms | 144.11 ms | 145.9 ms | 0 |
| Approximate | 120 | 36.35 ms | 58.80 ms | 59.8 ms | 0 |

Across the first, fifteenth and last measured frames per scene, average absolute RGB channel differences ranged from 0.66 to 2.30 levels, peaking at 23 for one channel. These 12 comparisons exclude alpha. They do not test flicker or guarantee stability over longer sessions. Pixel capture ran outside the timed sections. [Motion measurements](results/motion.json)

## Reproduction

Follow the [setup instructions](README.md) with a compatible local checkpoint. Use a supported NVIDIA device with a 32-lane subgroup and Chrome's experimental FP16 matrix support. The browser emitted deprecation warnings for the subgroup load and store builtins. This research implementation relies on the pinned shader generator. It has not been tested on Android.

- Choose **Full · approximate FP8 + attention** in the viewer to activate mask 7. Switching back to Full restores the original kernels. The desktop browser may lack the required feature even when the isolated test profile supports it.
- Run `npm run hot` and `npm run motion` separately on an idle GPU. Both generate local JSON in the project root. Use `node verify-hot.mjs hotbench.json` and `node verify-motion.mjs motion.json` to summarize them.
- With the viewer running, `node check.mjs --hot` checks switching between reference, approximate and compact modes. The archived results can be checked with `npm test` without a GPU.

[Implementation](hot.js) · [Motion harness](motion.js) · [Original report](REPORT.md)

Made with love by ADGSTUDIOS.
