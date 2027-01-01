# Faster kernels for the full 451-dispatch network

RTX 5060 Laptop GPU, headless Chrome 157, 1 January 2027. **The full network now takes a median 18.1 ms per frame at 512 × 320 and 13.6 ms at 320 × 320.** In the same test the previous best (mask 7) took 47.5 ms and 35.9 ms.

## Result

120 samples per row: four scenes, two blocks, 15 timed frames after five warm-up frames, history active, mode order reversed from block to block. Frame time runs from the scene render to GPU completion. It leaves out screen refresh, readback and compilation. Quantiles use linear interpolation.

| Size | Mode | Network GPU median | Frame median | Frame p95 | Frames under 20 ms |
|---|---|---:|---:|---:|---:|
| 320 × 320 | 0, reference | 87.26 ms | 90.80 ms | 97.64 ms | 0 |
| 320 × 320 | 7, previous best | 32.62 ms | 35.90 ms | 38.40 ms | 0 |
| 320 × 320 | 15, retained accumulators | 29.19 ms | 32.60 ms | 34.90 ms | 0 |
| 320 × 320 | turbo | 11.46 ms | 14.20 ms | 16.20 ms | 119 |
| 320 × 320 | turbo, streamed | not measured | 13.60 ms | 15.21 ms | 120 |
| 512 × 320 | 0, reference | 121.08 ms | 125.15 ms | 143.48 ms | 0 |
| 512 × 320 | 7, previous best | 43.92 ms | 47.45 ms | 52.71 ms | 0 |
| 512 × 320 | 15, retained accumulators | 38.92 ms | 42.45 ms | 45.70 ms | 0 |
| 512 × 320 | turbo | 15.35 ms | 18.45 ms | 20.10 ms | 112 |
| 512 × 320 | turbo, streamed | not measured | 18.10 ms | 19.00 ms | 119 |

Compare rows within one size only. The older 76.75 ms at 512 × 320 came from another session with history reset before each frame. The laptop changes its clocks with heat and power.

## Pixels

RGB error against the reference arithmetic, 0 to 255 scale, first and last timed frame of each scene:

| Size | Mode 7 mean / peak | Turbo mean / peak |
|---|---:|---:|
| 320 × 320 | 1.30 / 23 | 1.26 / 21 |
| 512 × 320 | 1.25 / 20 | 1.12 / 18 |

- Turbo does not give the same pixels as the reference or as mode 7. It differs from mode 7 by about as much as mode 7 differs from the reference.
- One dispatch at a time, on reference tensors, the projections and window attention outside the global blocks show the same error as mode 7. The pooling and merge steps match the reference exactly. The global attention now uses matrix arithmetic, with 0.5 to 0.7 % RMS error per dispatch.
- Mode 15 gives the same bytes as mode 7. Streaming gives the same bytes as turbo.
- Repeated sequences gave the same bytes in all 5,904 repeated frames at 320 × 320 and all 2,448 at 512 × 320.

## What helped

| Change | Effect |
|---|---|
| Weights expanded once at load to FP16 blocks, read directly by the matrix unit; activations decoded by moving bits; one matrix accumulator for the whole product; whole 8 × 8 windows with matrix products | Network 32.2 to 15.3 ms at 320 × 320 |
| Tile size chosen per projection shape | Projections 12.5 to about 9.5 ms in the profile. Included above |
| Global attention with matrix products, normalisation fused into it | 15.4 to 11.9 ms |
| Partitioned sums run side by side, native FP16 pooling and merging | 12.3 to 11.7 ms |
| Streaming: no wait for the GPU in the middle of a frame | Frame 0.4 to 0.7 ms shorter |

These rows come from separate short runs, so they do not add up exactly. The cost is 292 MB more GPU memory for the expanded weights. They exist only on the GPU.

## What failed

- **FP16 activations read directly from storage by the matrix unit.** This was the fastest version, about 10 ms at 320 × 320. Between about 4 and 48 % of repeated frames came out different, in long runs, with a mean error up to about 15 levels. New bind groups, copied buffers, read-write bindings, a storage barrier and two subgroups per workgroup did not fix it. The cause is unknown, so this version is not in the repository. A short pixel check did not show the fault. The repeat test did. Its raw samples were not kept.
- Eight subgroups per window instead of four: 2.5 % on attention, within noise. Removed.
- Rounding FP8 codes with FP16 addition: the compiler removed the rounding and attention error rose to several percent. Removed.
- Recording the command buffer once is not possible: WebGPU command buffers can be submitted only once.

## Not tested

- Lower internal size with guided upsampling as a speed option. That is a different amount of work.
- Fusing expand and contract projections into one dispatch. Many small dispatches now take 10 to 20 µs each, so this is the next thing to try.
- Other GPUs, a visible browser window, sizes above 640 × 384, long thermal runs, and perceptual flicker. See [640 × 384 temporal measurements](WIDE.md). Above 128 global tokens the old global attention is used.

## Run it

`npm run speed -- --width 512 --modes 7,turbo,turbo-stream --blocks 2 --frames 15` needs local weights and an idle GPU. Add `--kernels 1` for error per dispatch, `--profile 1` for time per dispatch and `--repeat 20` for the repeat test. `node verify-speed.mjs` recomputes the tables.

In your own page: `const t = await turboKernels(backend); t.set(7);` and, for streaming, `streamFrames(backend)(true)`. Call `t.set(0)` before you change to the kernels in hot.js.

Code: [turbo.js](turbo.js), [speed.js](speed.js), [speed.mjs](speed.mjs). Samples: [320](results/speed-320.json), [512](results/speed-512.json), [repeats 320](results/speed-repeat-320.json), [repeats 512](results/speed-repeat-512.json). First round: [320](results/speed-round1-320.json), [512](results/speed-round1-512.json).
