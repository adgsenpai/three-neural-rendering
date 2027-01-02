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

On 2 January 2027 we reanalyzed the same archived run. The laptop was busy during that analysis. The hardware replication follows below.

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

To replicate the comparison, reverse the scene order and double the block length. This tests robustness under both changes together. Keep the paired mode order within each scene and exclude capture block zero.

```sh
node speed.mjs --width 640 --height 384 --scenes 4 --reverseScenes 1 --modes turbo-fused32-padall-stream,turbo-fused32-padall-pitch-stream --blocks 3 --frames 16 --every 1 --deferred 1 --profile 1 --telemetry 1 --out pitch-reverse
node verify-pitch.mjs --reverse pitch-reverse.json
```

## Reversed scene order on the RTX 5060 Laptop GPU

On 2 January 2027 the [hardware replication](results/pitch-reverse-640.json) at commit 8c3cac6 reproduced the fused kernel gain. Padding cut median profiled time for the ten pairs by 24.1%. It improved all eight paired frame medians and seven of eight paired network medians. Use padding as the control for the next performance experiment. The viewer and reference path remain unchanged.

| 640 × 384, scenes 3 through 0 | 128 halves per row | 136 halves per row |
|---|---:|---:|
| Ten fused pairs, profiled median ms | 2.285 | 1.736 |
| Network median / p95 ms | 19.132 / 21.399 | 18.442 / 20.470 |
| Frame median / p95 ms | 22.700 / 26.155 | 22.000 / 25.800 |
| Network below 20 ms | 96/128 | 115/128 |
| Complete frame below 20 ms | 0/128 | 1/128 |

The mean paired frame change was −0.925 ms. Changes by scene ID 0 through 3 were −0.825, −0.525, −1.300 and −1.050 ms. Scene 2's earlier slowdown did not recur. Omitting scene 3 still yielded a 0.883 ms gain. Changing both order and block length prevents attributing the difference to either factor alone.

Same driver, browser and upstream revision as above. Five warmups preceded each 16-pose block per mode. Capture block zero had zero RGB mean and maximum error on 64 poses and zero temporal residual differences on 60 transitions versus the optimized control. The two timed blocks exclude capture and end at queue completion. All 16 timed block-end samples showed power capping, no thermal slowdown flags, 67–71 °C and 1717–2287 MHz. These short blocks do not demonstrate sustained sub-20 ms frames.

Run `node verify-pitch.mjs --reverse results/pitch-reverse-640.json` to check the archive. Next test the padded and unpadded fused kernels at 768 × 448 with matched scene order and block length to check scaling before changing defaults.
