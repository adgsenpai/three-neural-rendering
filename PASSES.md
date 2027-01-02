# Where frame time goes at 640 × 384

On 2 January 2027, padding all 62 attention passes reduced the pooled median frame time by 2.70 ms across four scenes. Both modes use the same fused FP8 projections. The comparator here is unpadded, unlike the [last incremental comparison](PADALL.md).

| Padding | Frame median / p95 ms | Network median / p95 ms | Frames under 20 ms | Network under 20 ms |
|---|---:|---:|---:|---:|
| None | 24.40 / 27.33 | 20.357 / 22.045 | 0/64 | 30/64 |
| All | 21.70 / 24.37 | 18.092 / 19.863 | 8/64 | 62/64 |

| Scene | Unpadded frame ms | Padded frame ms | Padded scene GPU ms | Padded presentation GPU ms | Padded frames under 20 ms |
|---|---:|---:|---:|---:|---:|
| Knot | 22.10 | 19.95 | 0.018 | 0.010 | 8/16 |
| Spheres | 22.65 | 21.35 | 0.024 | 0.010 | 0/16 |
| Boxes | 24.75 | 23.60 | 0.018 | 0.011 | 0/16 |
| Cones | 25.70 | 22.25 | 0.013 | 0.010 | 0/16 |

Scene table timings are medians. Subtracting the two render passes and network interval from each padded frame leaves a median 3.473 ms. This remainder can include host work, submission gaps, other GPU commands and queue completion notification. The timestamps cannot apportion those costs. Next instrument the input and output compute passes and submission gaps before changing scene geometry.

## Method and limits

The optional renderTimes flag adds timestamp writes to WebGPU render passes before and during the presentation quad, using the pinned pass implementation. Every frame recorded one of each. Queries resolve after all scenes. Wall timing includes instrumentation and ends at queue completion, excluding physical display. GPU and host intervals may overlap.

Each scene used five warmups per mode per block. Block zero captured eight poses per mode and was excluded from timings. All 32 RGB comparisons and 28 adjacent residual changes were zero. Two timed blocks reversed order per scene. Scenes ran in fixed order. Fifteen of sixteen timed block-end samples reported a power cap and none reported thermal slowdown. Sampling pauses and short runs prevent sustained performance claims.

Both paths run the approximate independent full OpenDLSS-NR network. This comparison excludes compact shaders and official NVIDIA DLSS. Reference mode remains available. RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651.

```sh
node speed.mjs --width 640 --height 384 --scenes 4 --modes turbo-fused32-stream,turbo-fused32-padall-stream --blocks 3 --frames 8 --every 1 --renderTimes 1 --telemetry 1 --out passes
node verify-passes.mjs
```

The verifier checks [archived aggregate data](results/passes-640.json), pass timing arithmetic and cleanup on error.
