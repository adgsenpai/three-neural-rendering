# Quarter-resolution attention at 640 × 384

On 1 January 2027 the eight 160 × 96 C64 window passes took 37.8% less GPU time in the median profile. Their combined time fell from 0.872 to 0.542 ms. All three paired profiles improved. The candidate adds a 72-value FP16 score stride in those eight passes to the [full and half-resolution configuration](PADHALF.md). Both use identical packed FP8 projections.

| Padding through | Frame median / p95 ms | Network median / p95 ms | Network under 20 ms |
|---|---:|---:|---:|
| Half resolution | 22.80 / 25.20 | 18.303 / 20.868 | 48/60 |
| Quarter resolution | 22.45 / 24.20 | 18.529 / 19.199 | 60/60 |

No complete frame met 20 ms. The candidate improved the pooled frame median while the pooled network median increased. Frame medians by block were 25.0, 21.8, 21.8 and 23.3 ms for the control versus 22.9, 21.8, 21.9 and 23.0 ms for the candidate. The first block accounts for the biggest difference. Keep this opt-in pending tests across scenes. Next test the twelve 80 × 48 C128 passes, which took 0.757 ms combined in the median candidate profile.

## Method

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. The rotating boxes scene ran on the approximate full independent OpenDLSS-NR graph. The reference path remains available. Compact shaders and official NVIDIA DLSS are outside this comparison.

All displayed RGB bytes matched across 15 poses and all 14 adjacent signed residual changes were zero. The table excludes this capture block. Four alternating blocks used five warmups and 15 timed frames each per mode. Wall time ends at queue completion. Network timestamps use deferred readback. Separate per-dispatch profiles add overhead.

```sh
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --modes turbo-fused32-padhalf-stream,turbo-fused32-padquarter-stream --blocks 5 --frames 15 --every 1 --deferred 1 --profile 1 --out padquarter
node verify-pad.mjs
```

The benchmark writes padquarter.json locally. The verifier checks the resolution and channel selection logic and [archived aggregate measurements](results/padquarter-640.json).
