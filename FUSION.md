# Fused FP8 expansion and contraction • 1 January 2027

At 640 × 384 on rotating boxes, ten fused pairs lowered median frame time by 0.95 ms (3.8%). All four paired block medians improved. No timed frame finished under 20 ms. The experiment stays opt-in pending broader testing.

Two subgroups process 16 rows. Each computes 64 of the 128 expanded channels, stores its FP16 results in shared memory, and cooperatively applies the existing SiLU lookup and FP8 decode. After synchronization each subgroup contracts to 16 output channels. The shader preserves residual scaling and writes both packed and half outputs. This skips ten dispatches and avoids storing and reloading the intermediate activation in GPU storage. It still allocates the original buffers so switching back works. It targets the pinned graph and assumes the intermediate has no other consumer.

| Trial and mode | Median frame | Frame p95 | Median network GPU | Profiled pair groups |
|---|---:|---:|---:|---:|
| Three pairs, turbo | 24.60 ms | 28.01 ms | 21.039 ms | 2.654 ms |
| Three pairs, fused | 24.30 ms | 25.60 ms | 20.759 ms | 2.380 ms |
| Ten pairs, turbo | 25.10 ms | 27.10 ms | 21.271 ms | 2.698 ms |
| Ten pairs, fused | 24.15 ms | 25.71 ms | 20.626 ms | 2.247 ms |

Compare within trials. The [first prototype](results/fuse3-640.json) accepted only FP16 residuals. The [published version](results/fuse10-640.json) adds seven E4 residual pairs. The final column takes the median of three separately instrumented sums across all ten expansion and contraction slots, including skipped slots. Profiling adds pass overhead.

Each mode resets history and warms up five poses per block. Block zero captures all 15 images. Both trials had zero changed RGB bytes against turbo and zero adjacent error over 14 transitions. This preserves the approximate independent full network's [existing reference error](WIDE.md) on this sequence. Compact shaders and official NVIDIA DLSS are outside the comparison. Blocks one through four alternate order and measure 60 frames per mode through queue completion without readback. The CLI includes block zero in its summary. Use the verifier for table statistics.

RTX 5060 Laptop GPU, driver 615.71.09, Linux Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Run with local weights.

```sh
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --modes turbo,turbo-fused32 --blocks 5 --frames 15 --every 1 --profile 1 --out fuse
node verify-expand.mjs
```

The archives retain timings, RGB summaries and focused profile totals. Next, compare fused and unfused streaming across all four scenes at 512 × 320 and 640 × 384.
