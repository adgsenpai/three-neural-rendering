# History reset clears motion divergence but changes the clean output

On 1 January 2027, a reset on frame 3 eliminated the effect of the [frame 2 velocity change](PULSE.md) in the paired reset comparison. With and without the disturbance, every displayed RGB byte matched from frame 3 through 19 after both runs called pass.resetHistory(). The direct comparison uses the two images in memory. Only summary metrics leave the browser.

The uninterrupted baseline tells a different story. Discarding history increased the peak channel difference from 18 to 28 and the average change in signed residuals from 1.772 to 1.834 levels. Keep the reset diagnostic opt-in. Next test whether matching the transform arithmetic for instanced velocity avoids the original disturbance while retaining history.

| Sequence | RGB MAE / peak | Temporal MAE | Median / p95 ms | Below 20 ms |
|---|---:|---:|---:|---:|
| Uninterrupted baseline | — | — | 17.15 / 17.98 | 20/20 |
| Identical replay | 0 / 0 | 0 | 16.55 / 17.63 | 19/20 |
| Changed velocity | 1.547 / 18 | 1.772 | 16.50 / 17.20 | 19/20 |
| Reset alone | 1.512 / 28 | 1.817 | 16.60 / 21.18 | 18/20 |
| Changed velocity then reset | 1.512 / 28 | 1.834 | 15.65 / 18.74 | 20/20 |

Errors compare frames 3–19 with uninterrupted output on the 0–255 scale. Temporal MAE includes the transition from frame 2 to 3. Timings include all 20 measured frames per run, with five warmups before each sequence. The two reset frames took 16.2 and 15.9 ms respectively. Fixed order, texture copies, and readbacks between frames limit performance conclusions. These are short diagnostics of the approximate full independent OpenDLSS-NR network at 512 × 320, excluding compact shaders and official NVIDIA DLSS.

## Reproduce

Same RTX 5060 Laptop GPU, Chrome 157.0.8103.38, driver 615.71.09 and [replay setup](SWAP.md). The harness checks the reported history reset flag on every frame. Both uninterrupted controls reproduced the prior pulse archive's error summaries.

```sh
node speed.mjs --width 512 --height 320 --first 2 --scenes 1 --modes turbo-fused32-stream,turbo-fused32-boxes-stream --blocks 1 --frames 20 --swap reset --out reset
node verify-reset.mjs
```

The benchmark writes reset.json locally. The verifier checks the [committed data](results/reset-512.json), including the separate vsCleanReset comparison.
