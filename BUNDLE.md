# Render bundles preserve the box scene's motion inputs

On 1 January 2027, the WebGPU bundle matched separate meshes on all 3,276,800 measured pixel observations in linear RGB and velocity XY at 512 × 320. Displayed RGB error was zero across 20 poses, as was the change in signed error across all 19 transitions. The [instanced path](INPUTS.md) previously changed 67,711 velocity observations and 294 color observations.

The optional bundle keeps 64 independent mesh transforms and shares geometry and materials with the originals. It disables per-copy frustum culling for this fixed scene so that all boxes enter the recorded commands. Three.js can replay those commands without counting each draw again in renderer.info. A reported draw count of one does not mean only one GPU draw occurred. No mid-sequence history resets or input replacements were used.

| Mode | Wall median / p95 ms | Network median / p95 ms | Wall below 20 ms |
|---|---:|---:|---:|
| Separate meshes | 17.20 / 21.10 | 13.58 / 14.37 | 74/80 |
| Render bundle | 17.25 / 20.07 | 13.66 / 14.19 | 75/80 |

The four timed blocks alternated order, with five warmups and 20 measured poses per mode per block. The table excludes block zero, which captured inputs and outputs. Wall time includes queue completion. Network timing uses deferred GPU timestamps. The small difference in deadline misses gives no convincing speed advantage. Keep bundles opt-in. Next profile the largest packed FP8 projections at a wider resolution to target the network time shared by both paths.

Both modes run the same approximate full independent OpenDLSS-NR network with streamed fused kernels. Exact agreement here measures the effect of scene submission only. It does not establish agreement with reference arithmetic, compact shaders or official NVIDIA DLSS.

## Reproduce

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651.

```sh
node speed.mjs --width 512 --height 320 --first 2 --scenes 1 --modes turbo-fused32-stream,turbo-fused32-bundle-stream --blocks 5 --frames 20 --every 1 --deferred 1 --inputs 1 --out bundle
node verify-bundle.mjs
```

The benchmark writes bundle.json locally. The verifier checks scene transforms, toggling and the [archived aggregate metrics](results/bundle-512.json).
