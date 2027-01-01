# Where streamed frames exceeded 20 ms • 1 January 2027

In this 512 × 320 repeat, fusion improved median frame time by 0.80 ms. It reduced deadline misses on boxes and increased them on cones. Keep it opt-in. The [previous four-scene sample](STREAM-FUSION.md) showed more misses overall with fusion, so a general reliability improvement remains unproven.

| Streamed mode | Median ms | p95 ms | Below 20 ms | Boxes missed | Cones missed |
|---|---:|---:|---:|---:|---:|
| Turbo | 17.90 | 21.10 | 136/160 | 23/80 | 1/80 |
| Turbo with ten fused pairs | 17.10 | 20.105 | 150/160 | 6/80 | 4/80 |

## Host timing

The optional `--phases 1` flag samples the clock immediately after awaiting `pass.render()`. The first interval covers the render call through its return. The second ends when the browser resumes after `queue.onSubmittedWorkDone()`. The GPU can execute during both intervals. Waiting includes outstanding GPU work, browser scheduling and callback delivery. These measurements cannot distinguish those causes or establish queue contention.

| Mode and frame group | Count | Median render ms | Median wait ms | Median total ms |
|---|---:|---:|---:|---:|
| Turbo below 20 ms | 136 | 0.60 | 16.90 | 17.60 |
| Turbo at least 20 ms | 24 | 0.70 | 19.90 | 20.65 |
| Fused below 20 ms | 150 | 0.60 | 16.50 | 17.10 |
| Fused at least 20 ms | 10 | 0.75 | 19.85 | 20.55 |

Each column takes its own median. The wait rose by 3.00 and 3.35 ms respectively, while the render median rose by at most 0.15 ms. Twenty of the 23 baseline box misses came from the first and fourth timed blocks. Next, sample GPU timestamps in a separate box replay with deferred readback to distinguish longer device execution from host delays.

## Method

Both modes use the independent approximate full OpenDLSS-NR graph. Compact shaders and official NVIDIA DLSS are excluded. The viewer defaults and upstream reference remain unchanged. On these poses the two modes matched in every displayed RGB byte across 40 captures and all 38 adjacent error changes. [Reference arithmetic discrepancies](WIDE.md) still apply.

RTX 5060 Laptop GPU, driver 615.71.09, Linux Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Both modes reset history and warm up for five poses per block. Block zero captures all poses for comparison. The four remaining blocks alternate order and time 20 frames each per mode per scene. No display refresh or compilation time is included. The CLI pools all blocks. The verifier excludes capture and interpolates percentiles from the [archive](results/phases-512.json), with host times rounded to 0.001 ms for storage. Browser clock precision is coarser.

```sh
node speed.mjs --width 512 --height 320 --first 2 --scenes 2 --modes turbo-stream,turbo-fused32-stream --blocks 5 --frames 20 --every 1 --phases 1 --out phases
node verify-phases.mjs
```
