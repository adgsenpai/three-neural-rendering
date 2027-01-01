# Streamed FP8 fusion across four scenes • 1 January 2027

Keep [fusion](FUSION.md) opt-in. The 512 × 320 median improved by 0.45 ms, but misses doubled from 6 to 12 in this sample. At 640 × 384 every scene median improved and the overall median fell by 0.80 ms. Both configurations missed the deadline on every frame at that size.

| Size | Streamed mode | Median ms | p95 ms | Worst ms | Under 20 ms |
|---|---|---:|---:|---:|---:|
| 512 × 320 | Turbo | 17.80 | 19.92 | 22.30 | 114/120 |
| 512 × 320 | Fused | 17.35 | 20.30 | 21.80 | 108/120 |
| 640 × 384 | Turbo | 24.60 | 26.61 | 28.10 | 0/120 |
| 640 × 384 | Fused | 23.80 | 25.10 | 26.60 | 0/120 |

| Scene | 512 baseline → fused median ms | 512 misses | 640 baseline → fused median ms |
|---|---:|---:|---:|
| Knot | 17.90 → 17.50 | 0 → 3 | 23.75 → 23.10 |
| Spheres | 17.25 → 15.85 | 0 → 0 | 24.70 → 23.80 |
| Boxes | 17.60 → 17.95 | 1 → 3 | 25.00 → 24.20 |
| Cones | 18.15 → 17.70 | 5 → 6 | 24.20 → 23.70 |

Both modes run the independent approximate full OpenDLSS-NR graph. The benchmark now resolves the stream suffix before compiling and selecting kernels, so the fused mode actually combines ten expansion and contraction pairs. The reference path and viewer defaults remain unchanged. Compact rendering and official NVIDIA DLSS are excluded.

For each size, block zero compared 60 displayed RGB images and 56 adjacent signed residual changes against unfused turbo. All were exactly zero. This tests parity with turbo on these poses. Its [reference discrepancies](WIDE.md) still matter.

## Method and data

[512 samples](results/stream-fusion-512.json) and [640 samples](results/stream-fusion-640.json) came from separate bounded runs on an RTX 5060 Laptop GPU, driver 615.71.09, Linux, headless Chrome 157.0.8103.38 and upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Each mode resets history and warms up five poses per block. Blocks one and two reverse mode order and time 15 poses each per scene through queue completion. Streaming omits network timestamps. Display latency is excluded. The CLI pools all blocks. The verifier excludes block zero to remove image readback effects and interpolates percentiles.

```sh
node speed.mjs --width 512 --height 320 --modes turbo-stream,turbo-fused32-stream --blocks 3 --frames 15 --every 1 --out stream512
node speed.mjs --width 640 --height 384 --modes turbo-stream,turbo-fused32-stream --blocks 3 --frames 15 --every 1 --out stream640
node verify-stream-fusion.mjs
```

These short samples cannot establish a persistent change in late-frame frequency. Next, repeat the 512 box and cone blocks with submission and queue-wait timing separated to locate the misses before changing defaults.
