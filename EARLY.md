# Recording inference before the scene

Keep the current submission path. On 2 January 2027 early recording shortened the gap before inference but increased median complete frame time by 0.50 ms. Neither path delivered a frame below 20 ms in the timed blocks.

| 640 × 384, milliseconds | Normal recording | Early recording |
|---|---:|---:|
| Input end to inference start, median | 0.910 | 0.383 |
| Network median / p95 | 18.919 / 21.311 | 19.267 / 21.185 |
| Scene start to presentation pass end, median | 20.333 | 20.103 |
| Wall minus GPU span, median | 2.091 | 2.837 |
| Frame median / p95 | 22.600 / 25.540 | 23.100 / 25.855 |
| Network below 20 ms | 56/64 | 54/64 |
| Complete frame below 20 ms | 0/64 | 0/64 |

The experiment records a fresh command buffer inside the wall timer before rendering the scene. It submits that buffer after input preparation, keeping queue order and fixed graph bindings. The trace checks the changed encoding order and the verifier checks nonnegative GPU gaps. Wall time ends at queue completion. Wall minus span includes work before the first pass and after the last pass, so it cannot isolate CPU encoding cost. Medians are calculated independently.

Both paths use the same approximate full independent OpenDLSS-NR network with fused FP8 projections and padded attention. RGB MAE and maximum error were zero for 32 captured poses. All 28 adjacent frame residual comparisons also matched exactly. This tests scheduling equivalence against the optimized control only. The reference and viewer defaults remain unchanged. No compact shader or official NVIDIA DLSS was tested.

## Reproduction

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Four scenes, five warmups per mode per block, eight poses. Unlike the console summary, the table excludes capture block zero. Blocks one and two reverse mode order per scene. All 16 timed block-end samples indicated power capping and neither thermal flag. Short blocks cannot establish sustained performance.

```sh
node speed.mjs --width 640 --height 384 --scenes 4 --modes turbo-fused32-padall-stream,turbo-fused32-padall-early-stream --blocks 3 --frames 8 --every 1 --traceGpu 1 --telemetry 1 --out early
node verify-early.mjs
```

The verifier uses the [archived run](results/early-640.json) and checks the pose order and error summaries against the [previous experiment](JOIN.md). Next test reducing command encoding itself by batching consecutive compatible FP8 dispatches that share pipeline state. Keep the same arithmetic and check full-frame p95 alongside the network timer.
