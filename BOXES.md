# Box instancing at 512 × 320 • 1 January 2027

Eleven of twelve late frames in the [previous test](DEFERRED.md) came from rotating boxes. This trial groups 64 static local transforms into two Three.js InstancedMesh objects by material. Both paths run the same streamed approximate full OpenDLSS-NR network with ten fused FP8 pairs. Compact shaders and official NVIDIA DLSS are excluded.

| Metric | Separate boxes | Instanced boxes |
|---|---:|---:|
| Three.js draw calls per frame | 65 | 3 |
| Median frame ms | 18.00 | 17.20 |
| Frame p95 ms | 20.21 | 20.01 |
| Frames below 20 ms | 146/160 | 151/160 |
| Median render call ms | 1.00 | 0.40 |
| Median network GPU ms | 13.876 | 14.079 |
| Median frame minus network ms | 3.888 | 3.314 |

Six of eight paired block medians improved. The host render call shortened, while the neural pass median rose slightly. The host and GPU intervals can overlap. Draw counts cover all Three.js draws in the frame. The [timings](results/boxes-512.json) do not establish a lasting improvement across scenes or thermal conditions.

## Image differences

The verifier checks that the two batches preserve the original mesh dimensions, colors, roughness and local transforms at float32 precision. Across 20 output poses the mean absolute RGB difference was 1.436 levels out of 255, with a peak of 20. Across 19 transitions the mean absolute change in signed RGB difference was 1.676, peaking at 24. This comparison cannot isolate changes in scene rasterization, motion inputs or network amplification. The fixed-coordinate metric alone cannot establish perceptual flicker. Keep instancing opt-in. Next, compare the scene color and motion buffers before inference at identical poses to locate the first divergence.

## Method

RTX 5060 Laptop GPU, driver 615.71.09, headless Chrome 157.0.8103.38 on Linux, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. The reference path and default viewer are unchanged. Each block starts with reset history and five warmups per mode. Block zero reads back all images. The verifier excludes it and uses eight alternating blocks of 20 frames per mode, interpolated percentiles and deferred network timestamps. Frame time ends at queue completion and excludes display scanout. Host times were stored to 0.001 ms with coarser browser clock precision.

```sh
node speed.mjs --width 512 --height 320 --first 2 --scenes 1 --modes turbo-fused32-stream,turbo-fused32-boxes-stream --blocks 9 --frames 20 --every 1 --deferred 1 --out boxes
node verify-boxes.mjs
```
