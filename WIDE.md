# Full graph at 640 × 384 • 1 January 2027

Streaming saved 0.80 ms at the median. Meeting 20 ms at the median still requires a reduction of more than 3.70 ms. This is the independent approximate full OpenDLSS-NR graph. The compact shader and official NVIDIA DLSS are outside this comparison.

| Mode | Frame median | Frame p95 | Network GPU median | Under 20 ms |
|---|---:|---:|---:|---:|
| Turbo | 24.50 ms | 26.91 ms | 20.87 ms | 0/120 |
| Turbo streamed | 23.70 ms | 26.23 ms | unavailable | 0/120 |

[Timing data](results/wide-640.json) cover four scenes with two alternating blocks each, five warmups and 15 measured poses per mode per block. Frame time ends at queue completion and excludes display, compilation and image readback. Streaming omits network timestamp readback. Eight endpoint RGB checks matched exactly between modes. No inference about sustained thermal behavior follows from these short blocks.

## Reference replay

[Separate capture](results/drift-640.json) compared streamed turbo with mode 0 after resetting history and warming each mode. Each scene contributed 15 RGB images and 14 adjacent transitions. Exclude this run from performance comparisons because every frame was read back.

| Scene | Mean absolute RGB error | Mean absolute change in signed error |
|---|---:|---:|
| Knot | 1.345 | 1.252 |
| Spheres | 2.432 | 1.963 |
| Boxes | 3.961 | 2.683 |
| Cones | 0.665 | 0.614 |
| Overall | 2.101 | 1.628 |

Peak channel error reached 41 levels on a 0–255 scale. Peak adjacent error change was 38. The [meter](sequence.js) differences signed residuals at fixed screen locations. Moving edges can contribute even without perceptible flicker. Next, isolate window attention and packed projections on the box sequence with the same reference poses and profile their cost separately.

## Reproduction

RTX 5060 Laptop GPU, driver 615.71.09, headless Chrome 157.0.8103.38, Linux Vulkan, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Use local weights. This revision compiles turbo when only its streamed variant is requested. Previously that selection could silently use the reference kernels. The original paired timing command already included both modes.

```sh
node speed.mjs --width 640 --height 384 --modes turbo,turbo-stream --blocks 2 --frames 15 --out wide
node speed.mjs --width 640 --height 384 --modes 0,turbo-stream --blocks 1 --frames 15 --every 1 --out drift
node verify-wide.mjs
```

The verifier uses the committed aggregates and frame timings. No raw images or model data are required for verification.
