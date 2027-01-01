# Padding attention scores reduced full-resolution pass time by 38%

On 1 January 2027, increasing the shared score row stride from 64 to 72 half values cut the median combined time for two 640 × 384 C32 passes by 0.573 ms. Every paired profile improved. The new mode also reduced median network time in all four timed blocks. Wall time improved in three of four blocks. No complete frame finished below 20 ms.

| Score stride | Frame median / p95 ms | Network median / p95 ms | Network under 20 ms | Two passes, profiled median ms |
|---|---:|---:|---:|---:|
| 64 | 23.00 / 27.01 | 19.116 / 20.573 | 49/60 | 1.505 |
| 72 | 22.80 / 24.10 | 18.751 / 19.889 | 58/60 | 0.932 |

During normalization, pairs of lanes process consecutive rows. The extra 16 bytes per row change how those accesses map to shared memory banks at a cost of 1 KiB per workgroup. The experiment did not measure bank conflicts directly. The 64 × 64 score domain, normalization arithmetic and packed FP8 projections are unchanged.

Keep this variant opt-in until tested on more scenes and sizes. Next extend padding to the eight half-resolution C32 passes, with the current padded full-resolution mode as the control.

## Method

Rotating boxes, RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Both modes run the approximate independent full OpenDLSS-NR network. The viewer and reference path are unchanged. This test excludes compact shaders and official NVIDIA DLSS.

Block zero matched all displayed RGB bytes across 15 poses and had zero adjacent residual change across 14 transitions. The table excludes that capture block. Four alternating timed blocks each used five warmups and 15 measured poses per mode. Wall timing ends at queue completion. Network timestamps were read back after timing. Three separate per-dispatch profiles per mode include profiling overhead and should not be added to frame timings.

```sh
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --modes turbo-fused32-stream,turbo-fused32-pad-stream --blocks 5 --frames 15 --every 1 --deferred 1 --profile 1 --out pad
node verify-pad.mjs
```

The benchmark writes pad.json locally. The verifier checks generated shader indexing and the [archived aggregate measurements](results/pad-640.json).
