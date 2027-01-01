# Both scene inputs affect temporal stability

On 1 January 2027, replaying the separate boxes' scene color and velocity together reproduced every displayed RGB byte in the instanced run. Restoring either input alone left substantial differences. Even the sparse [color changes](INPUTS.md) were sufficient to produce a mean difference of 1.47 levels. The two effects do not add linearly. Keep instancing opt-in.

| Inputs taken from instanced boxes | RGB MAE / peak | Adjacent residual MAE / peak | Median / p95 ms | Under 20 ms |
|---|---:|---:|---:|---:|
| Separate mesh baseline (capture) | — | — | 18.10 / 19.44 | 19/20 |
| Both | 1.436 / 20 | 1.676 / 24 | 17.15 / 18.50 | 19/20 |
| Color only | 1.472 / 19 | 1.675 / 21 | 17.50 / 18.58 | 19/20 |
| Velocity only | 1.545 / 19 | 1.796 / 26 | 17.35 / 18.58 | 19/20 |
| Neither (both restored) | 0 / 0 | 0 / 0 | 17.25 / 18.72 | 20/20 |

The baseline and all four replays use the same approximate full independent OpenDLSS-NR network with streamed fused kernels at 512 × 320. This tests scene batching, excluding compact shaders and official NVIDIA DLSS. Errors compare displayed RGB on a 0–255 scale against the separate mesh baseline. Temporal error measures changes in signed differences at fixed screen coordinates across 19 transitions. It cannot establish perceptual quality or identify which network stage amplifies differences.

Each run primes scene 2, resets history and seed, then renders five warmups and 20 measured poses. A diagnostic hook on the upstream pass's private runNetwork method copies selected RGBA16F textures after scene rendering and before inference, including warmups. The untouched instanced run matched all corresponding archived RGB and temporal summaries. Only [aggregate metrics and timings](results/swap-512.json) leave the browser.

Wall time spans pass.render through queue completion, including any texture copies. Readback and comparison happen between frames. Fixed order, different copy counts and short sequences preclude sustained throughput or speedup claims. Next test a single perturbed pose followed by identical inputs to measure how long history retains each disturbance.

## Reproduction

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Use local weights and the repository setup. The swap flag selects this fixed diagnostic instead of the normal benchmark loop.

```sh
node speed.mjs --width 512 --height 320 --first 2 --scenes 1 --modes turbo-fused32-stream,turbo-fused32-boxes-stream --blocks 1 --frames 20 --swap 1 --out swap
node verify-swap.mjs
```

The verifier checks the committed archive against the prior input test. A fresh run writes swap.json separately.
