# Padding the fused FP8 intermediate tile

On 2 January 2027, adding eight half values per row reduced the median profiled time for ten fused projection pairs by 24.3%. The complete frame median fell by 0.65 ms. Only 12 of 64 candidate frames finished below 20 ms. Keep this mode opt-in pending replication.

| 640 × 384 | 128 halves per row | 136 halves per row |
|---|---:|---:|
| Ten fused pairs, profiled median ms | 2.349 | 1.779 |
| Network median / p95 ms | 18.007 / 20.759 | 17.779 / 19.509 |
| Frame median / p95 ms | 22.250 / 26.385 | 21.600 / 23.685 |
| Network below 20 ms | 54/64 | 63/64 |
| Complete frame below 20 ms | 9/64 | 12/64 |

Both variants run the same approximate full independent OpenDLSS-NR graph with packed FP8 activations, pre-expanded FP16 weights and padded window attention. Neither compact shaders nor official NVIDIA DLSS are involved. Reference and viewer defaults are unchanged.

The 32 → 128 → 32 kernel stores 16 expanded rows in workgroup memory. Padding costs 256 bytes per workgroup. The expansion store, lookup and contraction load agree on row stride. The lookup visits only the 128 live values per row. This changes shared memory access patterns without changing the matrix arithmetic. The timings cannot identify bank conflicts directly.

## Stability and quality

The candidate won all three isolated profile comparisons, six of eight paired network block medians and five of eight complete frame block medians. In scene 2 both complete frame medians rose by 0.40 ms. Scene 3 improved by 2.00 and 2.40 ms. All 16 timed block-end samples reported power capping and neither thermal flag. Graphics clocks ranged from 1815 to 2355 MHz. Fixed scene order and varying clocks limit attribution. Per-dispatch profiling adds overhead and runs separately from frame timing.

All 32 displayed RGB comparisons had zero mean and maximum absolute error. All 28 adjacent signed residual comparisons were identical. This establishes agreement with the optimized control on these poses only.

## Reproduction

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Four scenes, five warmups per mode per block, eight poses. The verifier excludes capture block zero from the [recorded timings](results/pitch-640.json), unlike the console summary. Blocks one and two reverse mode order per scene. Frame time ends at queue completion.

```sh
node speed.mjs --width 640 --height 384 --scenes 4 --modes turbo-fused32-padall-stream,turbo-fused32-padall-pitch-stream --blocks 3 --frames 8 --every 1 --deferred 1 --profile 1 --telemetry 1 --out pitch
node verify-pitch.mjs
```

Next repeat this comparison with reversed scene order and longer contiguous blocks to check whether the scene 2 regression and scene 3 gain persist before testing a higher resolution.

## How much does the last scene matter?

On 2 January 2027 we reanalyzed the same archived run. The laptop showed ongoing GPU activity, so the reversed hardware comparison remains pending. No new GPU timings are included here.

For each timed scene and block, subtract the control median from the padded median. Average the paired differences with equal weight. Negative values favor padding. This statistic differs from subtracting two pooled medians in the first table.

| Included pairs | Frame change (ms) | Network change (ms) |
|---|---:|---:|
| All eight | −0.675 | −0.555 |
| Padded first | −0.863 | −0.565 |
| Padded last | −0.488 | −0.545 |
| Omit scene 0 | −0.867 | −0.621 |
| Omit scene 1 | −0.633 | −0.626 |
| Omit scene 2 | −1.033 | −0.838 |
| Omit scene 3 | −0.167 | −0.134 |

The mean favors padding under every single-scene omission, but removing scene 3 cuts the estimated frame benefit by about 75%. Scene 3 ran last, so this sample cannot separate scene content from changing clocks or elapsed time. Keep padding optional.

Run `node verify-pitch.mjs` to reproduce the analysis. The output gives pooled median, p95 and count below 20 ms for control and candidate in that order. The arrays `scenes` and `omit` use scene IDs 0 through 3. The synthetic 16-frame fixture checks ordering and duplicate detection only.

For the next idle GPU window, reverse the scene order and double the block length. This tests robustness under both changes together. Keep the paired mode order within each scene and exclude capture block zero.

```sh
node speed.mjs --width 640 --height 384 --scenes 4 --reverseScenes 1 --modes turbo-fused32-padall-stream,turbo-fused32-padall-pitch-stream --blocks 3 --frames 16 --every 1 --deferred 1 --profile 1 --telemetry 1 --out pitch-reverse
node verify-pitch.mjs --reverse pitch-reverse.json
```
