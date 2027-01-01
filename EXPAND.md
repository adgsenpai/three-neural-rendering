# FP8 expansion tiles at 640 × 384 • 1 January 2027

Keep the current 32 × 128 workgroup tile. Neither smaller option improved the median or p95 in this short rotating-box trial. The largest aggregate FP8 group in the prior local profile comprised ten K32 N128 single-batch expansions with E4 output and no residual. Only these calls change. Both trials use the existing packed FP8 activation decoder and pre-expanded FP16 weights.

| Workgroup / subgroup tile in outputs | Frame median | Frame p95 | Network GPU median | Ten expansions, profiled median |
|---|---:|---:|---:|---:|
| Turbo 32 × 128 / 32 × 32 | 24.90 ms | 26.21 ms | 20.867 ms | 1.309 ms |
| expand-2 16 × 128 / 16 × 32 | 24.95 ms | 27.20 ms | 21.165 ms | 1.354 ms |
| expand-4 16 × 128 / 16 × 64 | 25.50 ms | 27.01 ms | 21.423 ms | 1.313 ms |

Each mode had 60 timed poses across four blocks, five warmups per block, active history and queue completion per frame. None finished below 20 ms. Order reverses each block, leaving expand-2 in the middle. Baseline block medians ranged from 23.9 to 25.5 ms. Small differences are within that variation. Three separate timestamp profiles per mode add pass overhead and are useful for ranking only.

Block zero was reserved for image readback and excluded from timings above. Both candidates matched turbo in every RGB byte across 15 poses and had zero change in signed RGB error across 14 transitions each. The comparator is the approximate full OpenDLSS-NR turbo path. [Reference discrepancies](ISOLATE.md) remain. This trial excludes compact shaders and official NVIDIA DLSS.

## Reproduction

RTX 5060 Laptop GPU, driver 615.71.09, Linux, headless Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Run with local weights.

```sh
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --modes turbo,turbo-expand-2,turbo-expand-4 --blocks 5 --frames 15 --every 1 --profile 1 --out expand
node verify-expand.mjs
```

The CLI summary includes block zero. The verifier recomputes this table from the [archive](results/expand-640.json), which keeps all frame timings, comparisons against turbo and the FP8 total and expansion subset from each profile. Next, test the paired K128 N32 contraction and measure whether combining the two operations can avoid intermediate memory traffic while preserving FP8 rounding.
