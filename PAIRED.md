# RTX 5060 paired accumulator trial • 1 January 2027

At 320 × 320, keeping FP16 subgroup accumulators live across eligible packed FP8 tiles cut median wall time by 4.20 ms (10.9%). All four scene medians improved. Neither mode completed a measured frame in under 20 ms.

| Full graph mode | Wall median | Wall p95 | Network GPU median | Network GPU p95 | Frames below 20 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mask 7 baseline | 38.65 ms | 46.70 ms | 32.308 ms | 35.430 ms | 0/120 |
| Mask 15 retention | 34.45 ms | 39.86 ms | 29.076 ms | 31.934 ms | 0/120 |

| Scene | First mask | Baseline median (ms) | Retention median (ms) |
| --- | ---: | ---: | ---: |
| Knot | 7 | 37.40 | 34.50 |
| Spheres | 15 | 38.30 | 34.20 |
| Boxes | 7 | 37.40 | 32.75 |
| Cones | 15 | 42.70 | 37.80 |

## Comparison and limits

Both paths use the independent approximate OpenDLSS-NR full graph with 451 dispatches. Only the [accumulator policy](ACCUMULATOR.md) changes. This comparison excludes the compact shader and official NVIDIA DLSS. Mask 0 remains the upstream reference. Equality to mask 7 leaves its existing approximation error in place.

All 12 timed-run snapshots matched. A separate [continuous replay](results/retain-sequence.json) showed zero changed RGB bytes and zero mean and peak absolute error across 120 RGBA8 images with alpha excluded. All 116 adjacent signed residual differences were zero. These results cover displayed RGB at this resolution only. Internal tensors and other scenes could differ.

## Reproduction

Tested commit 344a473 with upstream caaf519ff0c8c872a6d7c02d73b5509b14276651 on an NVIDIA GeForce RTX 5060 Laptop GPU, driver 615.71.09, Linux, headless Chrome 157.0.8103.38, Vulkan WebGPU. Chrome warned about deprecated subgroup matrix builtins. Both runs completed successfully.

With local weights and dependencies, run `npm run retain` then `npm run sequence -- --retain` separately. Each scene and mode resets history, warms up five poses and processes 30 poses. [Timings](results/retain-motion.json) include rendering through queue completion, excluding readback, setup and display scanout. Network timings use GPU timestamps. Setup took 35.29 s for timing and 30.74 s for replay before extra pipeline compilation. Run `node verify-paired.mjs` to check the archived data and reproduce linearly interpolated percentiles.

This is a single short comparison with alternating order. Thermal drift and clock variation remain possible. Keep retention opt-in pending a paired 512 × 320 replay and per-dispatch breakdown of GEMM and window attention.
