# Window attention score stride at 768 × 448

Keep the 72-value layout. On 2 January 2027 increasing the row stride to 80 half values slowed the ten targeted passes in each of three paired profiles. Their combined median rose 4.9%. Full frames were slower in four paired blocks, faster in three and tied in one, with no frames below 20 ms in either mode.

| Median time in ms unless indicated | 72 halves | 80 halves |
|---|---:|---:|
| Two full-resolution C32 passes | 1.355 | 1.426 |
| Eight half-resolution C32 passes | 1.390 | 1.455 |
| Ten targeted passes combined | 2.745 | 2.881 |
| All 62 window passes | 5.085 | 5.207 |
| Network median / p95 | 25.201 / 27.354 | 25.305 / 27.511 |
| Complete frame median / p95 | 28.90 / 31.73 | 29.10 / 32.89 |

Both modes run the independent approximate full OpenDLSS-NR graph with [padded fused FP8 projections](PITCH.md). The benchmark changes only shared score storage for 32-channel windows at 768 × 448 and 384 × 224. Each row still holds 64 active scores. The wider layout adds 1 KiB per workgroup. The measurements do not identify the hardware cause. The viewer and reference path are unchanged. Compact shaders and official NVIDIA DLSS are outside this comparison.

The [archive](results/score80-768.json) contains 64 capture comparisons with zero RGB mean and maximum error and 60 exact adjacent residual matches against the 72-value control. Four scenes ran in reverse order with five warmups per mode and block. Block zero captured images. Two alternating timed blocks of 16 poses provided 128 frames per mode through queue completion. Separate per-dispatch profiles add overhead. All 16 timed block-end samples showed power capping and no thermal slowdown flags. Graphics clocks ranged from 1815 to 2415 MHz at 68–72 °C.

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651.

```sh
node speed.mjs --width 768 --height 448 --scenes 4 --reverseScenes 1 --modes turbo-fused32-padall-pitch-stream,turbo-fused32-padall-pitch-score80-stream --blocks 3 --frames 16 --every 1 --deferred 1 --profile 1 --telemetry 1 --out score80
node verify-score80.mjs
```

Next test the 16 batched K256 × N128 FP8 projections with a different matrix tile, retaining the 72-value control and checking complete frame p95 and temporal residuals.
