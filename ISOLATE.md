# Window attention and FP8 on rotating boxes • 1 January 2027

The [previous replay](WIDE.md) showed the largest average RGB discrepancy on scene 2. At 640 × 384, restoring either entire kernel family to reference arithmetic reduced that discrepancy modestly and pushed the median past 90 ms. Keep both optimized families enabled. The experiment changes only the benchmark harness.

| Full network | Frame median, ms | RGB MAE | Peak RGB | Adjacent residual MAE |
|---|---:|---:|---:|---:|
| Upstream reference | 174.2 | 0 | 0 | 0 |
| Turbo | 26.8 | 3.961 | 32 | 2.683 |
| Turbo with reference windows | 94.5 | 3.697 | 30 | 2.491 |
| Turbo with reference FP8 GEMMs | 93.1 | 3.805 | 29 | 2.366 |

Each substitution keeps the other turbo kernels and edge projections active. The RGB columns compare 15 poses with mode 0 in block zero. The last column measures absolute changes in signed RGB error at fixed coordinates over 14 transitions. It includes moving edges. These are interacting substitutions, so their effects cannot be added. All turbo error summaries reproduced the earlier streamed box sequence exactly. Matching summaries alone cannot prove pixel equality.

Frame medians use only block one, with 15 samples per mode, reversed order and no image captures. Each mode reset history and warmed up five poses. Times run through GPU queue completion. Block zero included per-frame captures outside the timer. Its turbo median was 42.1 ms versus 26.8 ms in block one. Order, readbacks and clock changes may all affect timings. This short nonstreamed trial cannot establish sustained performance.

## Separate dispatch profiling

| Mode | 358 FP8 calls, ms | 62 window calls, ms |
|---|---:|---:|
| Reference | 80.95 | 77.96 |
| Turbo | 15.70 | 5.95 |
| Reference windows | 16.11 | 75.84 |
| Reference FP8 GEMMs | 87.79 | 6.39 |

These are medians of three summed GPU timestamp profiles per mode. Separate compute passes add overhead, so avoid subtracting these figures from ordinary frame times. FP8 accounts for about 73% of the two turbo families combined. Next, rank the FP8 shapes by total time and test one alternate tile on the costliest shape with identical poses.

## Reproduce

RTX 5060 Laptop GPU, driver 615.71.09, Linux, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. The test uses the independent full OpenDLSS-NR graph. Compact rendering and official NVIDIA DLSS are excluded.

```sh
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --modes 0,turbo,turbo-ref-window,turbo-ref-gemm --blocks 2 --frames 15 --every 1 --profile 1 --out isolate
node verify-isolate.mjs
```

The [archive](results/isolate-640.json) retains all frame timings, comparisons against mode 0 and the two family totals for each profile. Verification requires no weights.
