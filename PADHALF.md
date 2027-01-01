# Half-resolution attention took 39.7% less GPU time

On 1 January 2027 the eight 320 × 192 C32 window passes fell from 1.568 to 0.945 ms combined in the median of three profiles. Both modes used [full-resolution padding](PAD.md) and identical fused FP8 kernels. The candidate also increased the half-resolution score stride from 64 to 72 FP16 values. It remains opt-in.

| Padding | Frame median / p95 ms | Network median / p95 ms | Network under 20 ms |
|---|---:|---:|---:|
| Full | 22.65 / 24.22 | 18.687 / 20.142 | 54/60 |
| Full and half | 21.80 / 23.50 | 18.300 / 19.480 | 60/60 |

No complete frame finished below 20 ms. All four paired frame medians improved. Network medians improved in three blocks, then rose from 18.840 to 19.425 ms in the last block. The short trial cannot establish sustained performance. Next test the eight 160 × 96 C64 passes, which took 0.869 ms combined in the candidate's median profile.

## Method

The rotating boxes scene ran at 640 × 384 on the RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Block zero matched every displayed RGB byte over 15 frames with zero change in signed error across 14 transitions. This measures equivalence between two approximate full independent OpenDLSS-NR configurations. The reference path remains available. Compact shaders and official NVIDIA DLSS were outside this comparison.

The table excludes capture block zero. Four alternating blocks each used five warmups and 15 timed poses per mode. Frame timing ends at queue completion. Network timestamps use deferred readback. Separate per-dispatch profiles include profiling overhead.

```sh
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --modes turbo-fused32-pad-stream,turbo-fused32-padhalf-stream --blocks 5 --frames 15 --every 1 --deferred 1 --profile 1 --out padhalf
node verify-pad.mjs
```

The benchmark writes padhalf.json locally. The verifier checks the selection logic and [archived measurements](results/padhalf-640.json).
