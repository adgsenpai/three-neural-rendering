# Padding all 62 window attention passes

On 2 January 2027 the last 32 passes took 34.9% less GPU time when their score stride increased from 64 to 72 FP16 values. The median combined time across three separate profiles fell from 1.006 to 0.655 ms. The candidate adds sixteen 40 × 24 C256 and sixteen 20 × 12 C512 passes to the [previous configuration](CLOCK.md). Both use the same fused FP8 projections.

| Padded passes | Frame median / p95 ms | Network median / p95 ms | Frames below 20 ms |
|---|---:|---:|---:|
| 30 | 21.80 / 23.97 | 17.533 / 19.301 | 1/64 |
| 62 | 21.60 / 23.925 | 17.200 / 18.519 | 1/64 |

Network medians improved in all eight paired blocks and complete frame medians improved in seven. Every measured network execution finished under 20 ms in both modes. Complete frame deadline misses remained unchanged. Keep the candidate opt-in. Next compare scene rendering and presentation costs across four scenes with all attention passes padded, measuring GPU time outside inference separately.

## Method

Rotating boxes at 640 × 384 on the RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. The independent approximate full OpenDLSS-NR network produced identical displayed RGB bytes in eight paired poses and zero adjacent residual differences over seven transitions. This comparison excludes compact shaders and official NVIDIA DLSS. Reference mode is unchanged.

The table excludes capture block zero. Eight alternating blocks used five warmups and eight measured poses per mode. Wall time ends at queue completion. Deferred timestamps measure network GPU time. Separate per-dispatch profiles include profiling overhead. All 16 timed block-end samples indicated a software power cap, with no thermal slowdown flags. Temperatures ranged from 61 to 66 °C and graphics clocks from 1905 to 2332 MHz. Sampling pauses between blocks limit sustained-performance conclusions.

```sh
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --modes turbo-fused32-padeighth-stream,turbo-fused32-padall-stream --blocks 9 --frames 8 --every 1 --deferred 1 --telemetry 1 --profile 1 --out padall
node verify-clock.mjs
```

The benchmark writes padall.json locally. The verifier checks [archived timing, profiles and error summaries](results/padall-640.json).
