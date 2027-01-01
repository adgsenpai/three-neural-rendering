# Streamed GPU timestamps at 512 × 320 • 1 January 2027

All 320 timed network passes finished in under 20 ms. Twelve complete frames missed that deadline, eleven on rotating boxes. The sample supports profiling work outside the neural compute pass next.

| Streamed full network | Median GPU pass | Median frame | Frame p95 | Frames below 20 ms | Box / cone misses |
|---|---:|---:|---:|---:|---:|
| Turbo | 14.172 ms | 17.70 ms | 19.705 ms | 153/160 | 6 / 1 |
| Ten fused FP8 pairs | 13.675 ms | 17.00 ms | 18.415 ms | 155/160 | 5 / 0 |

## What changed on late frames

The remainder is each frame's wall interval minus its network GPU interval. It includes scene work, other GPU passes, submission and callback delays. Browser scheduling alone cannot be inferred. Each column reports an independent median.

| Group | Frames | GPU pass ms | Remainder ms |
|---|---:|---:|---:|
| Turbo on time | 153 | 14.170 | 3.578 |
| Turbo late | 7 | 14.566 | 6.034 |
| Fused on time | 155 | 13.665 | 3.292 |
| Fused late | 5 | 13.801 | 7.670 |

On fused misses the median network interval rose by 0.136 ms while the median remainder rose by 4.378 ms. The small late sample and [earlier variation](STREAM-FUSION.md) warrant keeping fusion optional. Next, timestamp the scene and presentation passes separately on boxes and check whether reducing draw calls changes the remainder.

## Method

The optional deferred mode brackets the existing single network compute pass with a fresh pair of GPU queries per measured pose. It resolves and maps the entire batch once after the scene loop. The usual per-frame queue completion wait remains. Timestamps can affect execution. This run does not measure display scanout or isolate the instrumentation cost.

Both paths run the independent approximate full OpenDLSS-NR graph. The compact shader and official NVIDIA DLSS are excluded. The default viewer and reference arithmetic are unchanged. Block zero compared 40 RGB frames and 38 adjacent signed-error changes between modes with zero differences. This checks fusion parity only. The remaining four blocks per scene alternate order with five warmups and 20 timed frames per mode per block. The CLI pools all blocks. The verifier excludes capture and interpolates percentiles from the [samples](results/deferred-512.json). Host times were rounded to 0.001 ms for storage, beyond browser clock precision.

RTX 5060 Laptop GPU, driver 615.71.09, Linux, headless Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651.

```sh
node speed.mjs --width 512 --height 320 --first 2 --scenes 2 --modes turbo-stream,turbo-fused32-stream --blocks 5 --frames 20 --every 1 --deferred 1 --out deferred
node verify-phases.mjs
```
