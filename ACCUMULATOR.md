# FP8 accumulator experiment • 1 January 2027

**Status: CPU scheduling and shader generation checked. GPU compilation, timing and image parity pending.** The viewer and full reference path retain their previous behavior.

The [last 512 × 320 profile](ACCELERATION.md) attributed 47.32 ms to the approximate FP8 path. This experiment tries to reduce synchronization and workgroup memory transfers while preserving the existing sequence of FP16 subgroup multiplies on decoded E4M3 operands. It targets the independent full network.

## Static results

[Trace data](results/tile-count.json) comes from replaying the pinned upstream Graph and Recorder with shape-only stand-ins for GPU buffers and weights. All three resolutions recorded 451 dispatches including 358 FP8 projections. Of those, 302 use more than one 32-channel tile without partitioned summation. The candidate keeps each such accumulator in a subgroup matrix across tiles. Single-tile and partitioned projections keep the original kernel.

| Valid size | Baseline accumulator traffic | Candidate | Estimated reduction | Workgroup barrier calls removed |
|---|---:|---:|---:|---:|
| 320 × 320 | 6.490 GB | 2.763 GB | 57.4% | 352,480 |
| 512 × 320 | 8.869 GB | 3.706 GB | 58.2% | 474,304 |
| 1280 × 720 | 51.807 GB | 21.260 GB | 59.0% | 2,764,320 |

These are logical workgroup-memory accesses per frame in decimal GB. A 32 × 32 tile holds 1,024 half values. Writing and reading the prior and result accounts for 8,192 bytes per iteration. The candidate does that once per eligible workgroup. For T iterations there are 2T + 2 barriers instead of 3T. The count excludes operand loads, decoding, output publication, caches and compiler effects. This does not predict VRAM bandwidth or frame time. Longer accumulator lifetimes could reduce occupancy or cause spills.

## Reproduction

After the [standard setup](README.md), run `npm run test:retain`. It checks 12 generated shader variants, lane coverage, barrier placement, partition guards and reproducibility of the three graph traces. Use `node verify-retain.mjs --json` to print the counts.

On a free, compatible RTX system with authorized local weights, run `npm run retain`. This uses the continuous-motion harness at 320 × 320. Mask 7 is the previous approximate full network and mask 15 adds only accumulator retention. Each scene has five warmups followed by 30 timed poses per mode. The order flips between scenes. History resets once per mode and stays active through the sequence. The harness records frame and network GPU times plus RGB error at three poses per scene in local `retain-motion.json`.

Compare medians, p95 and frames below 20 ms per mode. Check pixel deltas before considering viewer integration. The intended result is zero changed RGB bytes against mask 7. If pixels change, bisect the first differing layer. If results agree, repeat at 512 × 320 with isolated dispatch profiling. The previous 36.35 ms median at 320 × 320 remains the historical baseline until a paired GPU test is available.
