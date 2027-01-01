# Eighth-resolution attention at 640 × 384

On 2 January 2027 the twelve 80 × 48 C128 passes took 36.1% less time in the median profile. Their combined time fell from 0.833 to 0.532 ms. All three paired profiles improved. The candidate extends the [quarter-resolution configuration](PADQUARTER.md) by changing only these score rows from 64 to 72 FP16 values. Both use the same packed FP8 projections.

| Padding through | Frame median / p95 ms | Network median / p95 ms | Network under 20 ms |
|---|---:|---:|---:|
| Quarter | 25.15 / 27.01 | 21.241 / 22.345 | 12/60 |
| Eighth | 24.75 / 27.00 | 20.864 / 22.803 | 16/60 |

No complete frame met 20 ms. Network medians improved in all four blocks, but network p95 increased. Frame medians by block were 23.4, 25.4, 25.5 and 25.7 ms for the control versus 23.1, 24.3, 25.6 and 26.3 ms for the candidate. Both slowed over time. The same control reached 22.45 ms in the previous trial. This run began at 59°C versus 46°C previously. These data cannot isolate the cause of the slowdown. Keep the option experimental and repeat under stable conditions with shorter alternating blocks and clock and temperature samples before extending padding further.

## Method

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Both modes ran the approximate full independent OpenDLSS-NR network on rotating boxes. The reference path remains available. This comparison excludes compact shaders and official NVIDIA DLSS.

Block zero matched every displayed RGB byte across 15 poses with zero adjacent residual change over 14 transitions. The table excludes this capture block. Four alternating blocks each used five warmups and 15 timed frames per mode. Frame timing ends at queue completion. Network timestamps use deferred readback. Separate per-dispatch profiles include profiling overhead.

```sh
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --modes turbo-fused32-padquarter-stream,turbo-fused32-padeighth-stream --blocks 5 --frames 15 --every 1 --deferred 1 --profile 1 --out padeighth
node verify-pad.mjs
```

The benchmark writes padeighth.json locally. The verifier checks resolution and channel selection and the [archived aggregate measurements](results/padeighth-640.json).
