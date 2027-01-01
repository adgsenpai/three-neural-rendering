# One frame of changed velocity affects at least 17 later frames

On 1 January 2027 the RTX 5060 Laptop GPU reproduced an output difference on every remaining pose after a single velocity change. Both inputs matched the separate mesh baseline again from frame 3 through 19. The last frame still differed in 326,019 of 491,520 RGB channels, with a peak difference of 15 levels on the 0–255 scale.

| Instanced inputs used only at frame 2 | RGB MAE at 2 | RGB MAE at 19 | Mean adjacent residual MAE, frames 3–19 | Median / p95 ms |
|---|---:|---:|---:|---:|
| Separate mesh capture | — | — | — | 17.10 / 17.91 |
| Both | 1.146 | 1.459 | 1.772 | 16.35 / 16.84 |
| Color only | 0 | 0 | 0 | 16.70 / 18.12 |
| Velocity only | 1.146 | 1.459 | 1.772 | 16.40 / 17.10 |
| Neither | 0 | 0 | 0 | 15.30 / 18.42 |

The velocity and combined runs matched on every recorded error statistic. The color-only result applies to this pose. [Changing color throughout the sequence](SWAP.md) did affect the output. The [previous input capture](results/inputs-512.json) counted 21 changed RGB pixels and 3,838 changed velocity pixels at pose 2. This run used live instanced textures at that pose.

## Method and limits

The [replay](SWAP.md) setup, software versions and timing boundaries are unchanged. All five warmups and both measured frames before the pulse use baseline inputs. Both pre-pulse frames matched exactly. The temporal metric averages the absolute change in signed displayed RGB error at fixed coordinates, including the transition back to matched inputs. It measures divergence from the same approximate full OpenDLSS-NR WebGPU network at 512 × 320. This comparison excludes compact shaders and official NVIDIA DLSS.

All 100 measured frames finished under 20 ms. These short fixed-order diagnostics include texture copies and pause for readback between frames. They establish neither sustained throughput nor a rendering speedup. Keep instancing optional. Next repeat with paired history resets immediately after the pulse, comparing to a baseline with the same reset, to test whether reset clears the divergence.

## Reproduce

```sh
node speed.mjs --width 512 --height 320 --first 2 --scenes 1 --modes turbo-fused32-stream,turbo-fused32-boxes-stream --blocks 1 --frames 20 --swap pulse --out pulse
node verify-pulse.mjs
```

The command writes local pulse.json. The verifier checks the [committed aggregate archive](results/pulse-512.json). No images or weights are included.
