# Combining input and inference moved the delay earlier

Keep separate submissions. On 2 January 2027 the combined path reduced the median gap before inference to 0.448 microseconds. The median gap before input preparation rose to 1.090 ms. The complete frame median increased by 0.50 ms and p95 by 1.685 ms.

| Metric at 640 × 384 | Separate | Combined |
|---|---:|---:|
| Scene end to input start, median ms | 0.007584 | 1.090256 |
| Input end to inference start, median ms | 0.789456 | 0.000448 |
| Inference median ms | 18.575 | 18.819 |
| GPU span median ms | 20.009 | 20.428 |
| Frame median / p95 ms | 22.40 / 25.110 | 22.90 / 26.795 |
| Complete frames below 20 ms | 5/64 | 0/64 |

The benchmark-only hook ends the Three.js input compute pass, encodes inference in the same command encoder and submits once. This delays input submission until inference encoding finishes. The [trace](GAPS.md) measures intervals between GPU passes, which cannot establish why each delay occurred. Next test preparing the inference command buffer before scene rendering and submitting it immediately after the separate input pass. Preserve queue order and compare complete wall time including encoding.

Both modes use the same approximate independent full OpenDLSS-NR network with fused FP8 projections and padded attention. The reference path and viewer are unchanged. The experiment excludes compact shaders and official NVIDIA DLSS.

## Reproduction

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. The hook depends on the pinned Three.js backend and full graph. Each recorded candidate frame consumed one joined submission and each control frame consumed zero.

Four scenes ran in fixed order. Capture block zero produced exact RGB matches for 32 poses and zero adjacent residual differences for 28 transitions. Two timed blocks reversed order per scene, each with five warmups and eight timed poses per mode. Frame timing ends at queue completion. All 16 timed block-end samples showed a power cap and neither thermal flag. Short blocks with telemetry pauses cannot establish sustained performance.

```sh
node speed.mjs --width 640 --height 384 --scenes 4 --modes turbo-fused32-padall-stream,turbo-fused32-padall-join-stream --blocks 3 --frames 8 --every 1 --traceGpu 1 --telemetry 1 --out join
node verify-join.mjs
```

The verifier checks submission ordering with a mock backend and compares [archived results](results/join-640.json) with the previous trace's frame order and error summaries.
