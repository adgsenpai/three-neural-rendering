# Where time passes outside inference at 640 × 384

On 2 January 2027 the fully padded network finished under 20 ms on 64 of 64 frames. Only 31 GPU spans and four complete frames met that deadline. The longest median gap between passes was 0.797 ms between input preparation and inference. The input and output passes themselves took 0.165 and 0.155 ms at the median.

| Interval in ms | Unpadded median | Padded median | Padded p95 |
|---|---:|---:|---:|
| Frame through queue completion | 23.900 | 22.050 | 24.470 |
| Scene start to presentation end on GPU | 21.366 | 20.101 | 21.107 |
| Input features | 0.156 | 0.165 | 0.182 |
| Inference | 19.921 | 18.270 | 19.745 |
| Composition and unpack | 0.150 | 0.155 | 0.173 |
| All four intervals between passes | 1.183 | 0.976 | 1.673 |
| Frame time outside GPU span | 2.278 | 2.025 | 3.536 |

Rows overlap. The verifier checks the sum of five pass durations and four intervening intervals against each frame's GPU span before aggregation. The outside interval is wall time minus that span. It includes work before the scene starts on GPU and after the presentation pass ends. These measurements cannot separate host encoding, queue notification, scheduling and other work. Gaps do not prove GPU idleness. Next test whether submitting input preparation and inference together reduces the pre-inference gap while preserving queue ordering and temporal output.

## Method

The optional traceGpu flag extends [render timestamps](PASSES.md) with two compute pass pairs and checks the pinned graph's pass order. Deferred query readback happens after all scenes. Instrumentation adds overhead. The benchmark excludes physical display.

Both modes use the approximate full independent OpenDLSS-NR graph and fused FP8 projections. They differ in attention row padding. The reference path is unchanged. Compact shaders and official NVIDIA DLSS are outside this comparison.

Four scenes ran in fixed order. The capture block matched every displayed RGB byte over 32 paired poses with zero change in signed error over 28 transitions. Two subsequent blocks per scene reversed mode order with five warmups and eight timed frames per mode. All 16 timed block-end samples showed a software power cap and neither thermal flag. The pauses between blocks preclude a sustained performance claim.

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651.

```sh
node speed.mjs --width 640 --height 384 --scenes 4 --modes turbo-fused32-stream,turbo-fused32-padall-stream --blocks 3 --frames 8 --every 1 --traceGpu 1 --telemetry 1 --out gaps
node verify-gaps.mjs
```

The verifier checks the [archive](results/gaps-640.json) against synthetic timestamps and the preceding trial's comparison summaries.
