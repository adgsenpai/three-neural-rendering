# Box instancing changes both scene inputs • 1 January 2027

At 512 × 320, separate meshes and two instanced batches produced different scene color and motion values in all 20 captured poses. The discrepancy is already present at the input to the full independent OpenDLSS-NR network. Both modes use the same streamed fused approximation. This comparison excludes compact shaders and official NVIDIA DLSS.

| Input | Changed pixel observations out of 3,276,800 | Mean absolute component difference | Maximum |
|---|---:|---:|---:|
| Linear HDR RGB | 294 (0.009%) | 1.049 × 10⁻⁹ | 0.00048828125 |
| Velocity XY | 67,711 (2.066%) | 6.300 × 10⁻⁹ | 0.0000076294 |

Each pixel counts once per pose if any measured component differs. The diagnostic reads the scene pass's two RGBA16F source textures after queue completion, decodes the half values and ignores unused channels. No textures leave the browser. The [archive](results/inputs-512.json) contains aggregate differences and timings.

The displayed RGB error summaries and all 19 adjacent residual summaries exactly reproduce the [earlier test](BOXES.md). Mean absolute output difference was 1.436 levels on the 0–255 scale, peak 20. Mean adjacent residual change was 1.676 levels. Input and output units differ. Changed pixel counts alone cannot identify the dominant cause. Next, replay identical sequences replacing only color or only velocity, including warmups, and compare against the unmodified baseline. Instancing stays opt-in.

## Timing and reproduction

| Mode | Median frame ms | p95 ms | Below 20 ms |
|---|---:|---:|---:|
| Separate boxes | 17.15 | 18.31 | 40/40 |
| Instanced boxes | 16.50 | 17.65 | 40/40 |

Block zero reads back all poses and is excluded from timing. The next two blocks reverse order and measure 20 frames per mode after five warmups each. Wall time ends at queue completion. This short sample cannot establish sustained performance. The previous longer trial recorded deadline misses.

RTX 5060 Laptop GPU, driver 615.71.09, Linux, headless Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. The reference path and viewer remain unchanged.

```sh
node speed.mjs --width 512 --height 320 --first 2 --scenes 1 --modes turbo-fused32-stream,turbo-fused32-boxes-stream --blocks 3 --frames 20 --every 1 --deferred 1 --inputs 1 --out inputs
node verify-inputs.mjs
```
