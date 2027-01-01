# Does turbo sustain 20 ms? • 1 January 2027

The [512 × 320 trace](results/speed-round1-512.json) passes the median target but misses one deadline in ten. This analysis reuses [round one](SPEED.md) on the RTX 5060 Laptop GPU. It covers the independent approximate full OpenDLSS-NR graph. The compact shader and official NVIDIA DLSS are outside this comparison.

| Size | Frames below 20 ms | Network GPU below 20 ms | Longest miss streak within a block | Worst frame |
|---|---:|---:|---:|---:|
| 320 × 320 | 98/120 | 105/120 | 15 | 60.90 ms |
| 512 × 320 | 72/80 | 80/80 | 2 | 21.80 ms |

Frame time ends at queue completion and excludes display. Streaks reset between blocks because other modes run between them. Both traces have four scenes and two blocks per scene, with different block lengths. Do not infer resolution scaling from these separate runs.

In the [320 × 320 trace](results/speed-round1-320.json), all 15 frames in the second cone block missed. Median wall time was 48.50 ms, median network time 23.16 ms and median per-frame difference 25.30 ms. The difference includes scene work, scheduling and synchronization. Its cause is unresolved. In 14 frames the difference alone reached 20 ms.

## Sensitivity experiment

For each observed frame, subtract a fixed fraction of its network GPU time from its wall time. Hold all other costs fixed. This is a projection and assumes each saved GPU millisecond translates to an equal wall saving.

| Assumed network reduction | 320 × 320 hits | 512 × 320 hits |
|---|---:|---:|
| 2% | 100/120 | 76/80 |
| 5% | 100/120 | 79/80 |
| 10% | 103/120 | 79/80 |

At 512 × 320, the worst frame took 21.80 ms including 17.19 ms network time. Under this model a uniform reduction over 10.47% would cover every observed frame. The 320 × 320 trace cannot reach 95% through network savings alone under the same assumption. The JSON records the sorted breakpoints (wall − 20) / GPU. Values above one indicate infeasible reductions.

## Image checks against reference mode 0

| Size | Mode | RGB mean absolute error | Peak | Channels differing by over 8 levels |
|---|---|---:|---:|---:|
| 320 × 320 | 15 | 1.295 | 23 | 0.575% |
| 320 × 320 | turbo | 1.256 | 21 | 0.536% |
| 512 × 320 | 15 | 1.307 | 22 | 0.991% |
| 512 × 320 | turbo | 1.162 | 22 | 0.769% |

Each row uses the first and last poses of block zero across four scenes, eight images total. For each scene, absolute change in endpoint MAE divided by the number of transitions bounds mean adjacent RGB residual change from below by the reverse triangle inequality. Averaging these bounds gives 0.01082 levels per transition for turbo at 512 × 320. Intermediate errors can cancel. These sparse checks cannot establish temporal stability.

Run `node frame-budget.mjs` to verify the [derived data](results/frame-budget.json) or add `--json` to print it. Next, isolate scene submission and queue wait in repeated blocks, then capture every pose in a separate turbo versus reference replay. Keep the original timing path free of additional readbacks.
