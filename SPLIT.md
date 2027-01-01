# Separate output storage slowed the fused FP8 kernel

Keep the existing [fused kernel](FUSION.md). On 1 January 2027 at 640 × 384, the ten fused pairs took 10.9% longer in the median isolated profile with separate output storage. All three paired profiles and all four network block medians favored the existing implementation. Frame medians were close, and neither mode met 20 ms on any timed frame.

| Workgroup storage | Frame median / p95 ms | Network median / p95 ms | Ten fused pairs, profiled median ms |
|---|---:|---:|---:|
| Reuse residual tile | 23.10 / 24.84 | 19.223 / 20.531 | 2.244 |
| Separate output tile | 23.20 / 24.93 | 19.619 / 20.913 | 2.489 |

The optional split variant adds a 512-element FP16 workgroup array (1 KiB) for contraction results. This removes the barrier protecting residual reads from output writes. The barrier before cooperative packing remains. The test measures the combined tradeoff. It does not establish why the GPU slowed down.

Both paths use the approximate full independent OpenDLSS-NR graph with packed FP8 activations and pre-expanded FP16 weights. The reference path and viewer are unchanged. This comparison excludes compact shaders and official NVIDIA DLSS.

## Measurement

Rotating boxes, five warmups per block and mode. Block zero compared 15 displayed RGB images and 14 adjacent signed residual changes. All differences were zero. Four alternating timed blocks gave 60 frames per mode, ending at queue completion with deferred network timestamps. Separate per-dispatch profiles add overhead. Use those for ranking only. The existing kernel's three profiles showed a median 5.708 ms across 62 window attention passes, including 1.501 ms for just two 640 × 384 C32 passes. Target those two next.

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651.

```sh
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --modes turbo-fused32-stream,turbo-fused32-split-stream --blocks 5 --frames 15 --every 1 --deferred 1 --profile 1 --out split
node verify-split.mjs
```

The benchmark writes split.json locally. The CLI includes capture frames in its summary. The verifier excludes those frames from the [archived measurements](results/split-640.json) to reproduce the table.
