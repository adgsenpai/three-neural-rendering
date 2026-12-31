# Can Three.js run a neural rendering pass in 20 ms?

[Latest FP8 and window attention benchmarks](ACCELERATION.md)

[Full network subgroup benchmarks and numerical checks](PROJECTIONS.md)

**ADGSTUDIOS · 31 December 2026 · RTX 5060 Laptop GPU**

The full OpenDLSS-NR network missed 20 ms on all 120 measured frames at 512 × 320. The fastest scene median was 123.8 ms. A compact shader trained on three scenes stayed within budget on all 1,440 measured frames, including an unseen fourth scene. Its output approximates local colour and contrast. It cannot reproduce general generative rendering, temporal history or material synthesis.

## What the viewer produced

| Original | Full experimental checkpoint | Compact local fit |
|---|---|---|
| ![Original radial fins](figures/off30.jpg) | ![Full output on radial fins](figures/on30.jpg) | ![Compact output on radial fins](figures/student30.jpg) |

The radial fins were excluded from fitting. At this held-out angle the two processed frames darken the background and shadows. The compact version loses some highlight variation. This example gives no evidence of new photorealistic detail. The illustrations are JPEG previews. Measurements use original GPU readbacks before JPEG conversion.

## Full network

The community [Three.js port](https://github.com/bhouston/three-dlss-nr/tree/caaf519ff0c8c872a6d7c02d73b5509b14276651) runs [OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR/tree/9d08f4184bbcb9d858e2fb7a7834ec0837a9d2f1) on Three.js's WebGPU device. We selected its WGSL backend and supplied colour, motion and history through DlssNrPass. Intensity was 0.35. Each row covers 30 rotating frames after five warmups. History resets between scenes.

| Scene | Median network GPU ms | Median frame ms | p95 frame ms | Worst frame ms |
|---|---:|---:|---:|---:|
| Brass knot | 193.46 | 196.5 | 198.4 | 199.4 |
| Ceramics | 193.70 | 197.6 | 229.7 | 248.6 |
| Relief | 123.53 | 129.9 | 143.0 | 146.9 |
| Radial fins | 119.88 | 123.8 | 137.1 | 137.2 |

Network setup alone took 22.78 seconds. GPU work dominates the median. The full implementation needs roughly 6.2× to 9.9× lower median frame time at this resolution. The scenes ran in a fixed order without clock locking. Timing varied during the session, so differences cannot be attributed to scene complexity alone. An earlier single-scene run gave a 131.4 ms median for the knot. The isolated matrix test may have overlapped part of the first half of the suite, making these exploratory measurements.

## Compact pass

The compact pass samples the pixel and its four direct neighbours. A single fragment shader estimates a residual from six inputs using 64 hidden units. With display colour c and four-neighbour mean m, the input is [c, 3(c − m)]. We add the network output to c and clamp to the display range. The first layer uses fixed random features with seed 5060. Ridge regression fits the RGB output weights with penalty 0.3. There is no per-frame CPU pixel transfer.

| Resolution | Frames | Median ms | p95 ms | Worst ms | Frames ≥20 ms |
|---|---:|---:|---:|---:|---:|
| 512 × 320 | 480 | 3.0 | 4.6 | 7.3 | 0 |
| 1280 × 720 | 480 | 3.1 | 3.7 | 8.2 | 0 |
| 1920 × 1080 | 480 | 3.3 | 4.0 | 7.7 | 0 |

Each resolution pools four scenes with 15 warmups and 120 measured frames apiece. The higher resolutions test speed only. A single compact pass was built per resolution. Cold compilation and the first frame are excluded. A separate viewer launch took 126.8 ms for its first compact frame.

## Does the small shader mimic the full one?

We captured 32 image pairs at 512 × 320, using eight rotations per scene. Each capture reset history and accumulated three stationary renders. We fitted on 18 pairs, taking every seventeenth pixel from the first six angles of each of the first three scenes. Two held-out angles per scene were scored, including two views of the entirely unseen radial fins. Six other views of that scene went unused.

| Scene | Original vs full RGB MAE | Compact vs full RGB MAE |
|---|---:|---:|
| Brass knot | 15.617 | 3.087 |
| Ceramics | 24.766 | 7.476 |
| Relief | 16.065 | 6.257 |
| Radial fins | 11.957 | 3.497 |

MAE is mean absolute channel error on a 0–255 scale over the entire image. Lower values mean closer agreement with this experimental checkpoint. Large plain backgrounds can make agreement look better. We did not measure perceptual realism, motion stability, camera cuts, realistic game workloads or mobile performance.

## Matrix experiment

The browser exposed 16 × 16 × 16 FP16 subgroup matrices with FP32 accumulation. [matrix.mjs](matrix.mjs) multiplied two 256 × 256 matrices using 16 × 16 tiles and checked all 65,536 outputs against a CPU loop. Maximum absolute error was zero on this particular binary-fraction input. Ten batches of 64 dispatches took 0.034–0.039 ms per product including amortized submission and queue completion. This measures repeated use of the same buffers. It excludes conversion, attention, quantization, and model scheduling.

The [Dawn feature](https://dawn.googlesource.com/dawn/+/refs/heads/main/docs/dawn/features/subgroup_matrix.md) is experimental. Its FP16 arithmetic differs from the network's grouped FP8 operations. Substituting it throughout the full model without per-layer comparisons risks changing the output. The next practical experiment is to isolate one projection, count conversion costs and compare tensor errors before enabling that path on any full frame.

## Reproduction and provenance

- Ubuntu laptop, NVIDIA GeForce RTX 5060 Laptop GPU, 8,151 MiB reported VRAM, driver 615.71.09, headless Google Chrome 157.0.8103.38, Vulkan, Three.js 0.186.0 and Node 22.24.0.
- Frame time starts immediately before rendering and ends after the GPU queue completes. It excludes screen refresh, input, browser compositing, readback, initial compilation and loading. The GPU column uses network timestamps. Quantiles use nearest rank. These are serialized service times, not displayed FPS.
- An experimental third-party checkpoint marked open-dlss5-nr was converted locally. SHA-256 38924124fd9565fcd6cc02ea8cabf694cdd9be5d5fbde4aaa5a9a9d5301202b3. The conversion verified hashes for 788 consumed tensors and used row permutation 54. Five bypass or special scales had no matching region. No official reference established equivalence. Provenance and redistribution rights remain uncertain. The checkpoint, converted tensors, derived compact parameters and converter are excluded. Exact visual reproduction needs the same compatible local inputs.
- [Public example](example.json) uses a separate analytic colour curve fitted on random samples. A clean launch exercised original and compact modes without private files. A local launch verified all four modes and scene changes. See [README](README.md) for reproduction.
- [Full frame samples](results/teacher.json) · [Compact samples](results/compact.json) · [Comparison](results/comparison.json) · [Matrix samples](results/matrix.json). Run `npm test` to verify the recorded timing summaries.

Made with love by ADGSTUDIOS.
