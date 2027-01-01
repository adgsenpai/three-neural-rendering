# Faster full-network rendering in Three.js

The new **Full · Tuned** option runs the streamed OpenDLSS-NR graph at 512 × 320 in the viewer. The benchmark can also run the same kernels at 640 × 384. It needs experimental NVIDIA subgroup matrices and compatible local weights. The [paper](paper/main.pdf) describes the paired trials in Section 8.

## Results on the RTX 5060 Laptop GPU

Each row compares 320 timed frames per mode, evenly split among four scenes. Times are milliseconds. The control is the [previous accelerated configuration](PADQUARTER.md) with the same fused layers, arithmetic and history. The two 640 × 384 trials ran in separate browser sessions with opposite starting orders.

| Size and trial | Median frame, control → tuned | Reduction | Tuned p95 | Tuned network median | Frames below 20 ms, control → tuned |
|---|---:|---:|---:|---:|---:|
| [512 × 320](results/tuned-512.json) | 18.20 → 14.80 | 18.7% | 17.10 | 11.50 | 293 → 318 |
| [640 × 384 A](results/tuned-640.json) | 25.10 → 19.70 | 21.5% | 21.60 | 16.05 | 0 → 191 |
| [640 × 384 B](results/replicate-640.json) | 22.00 → 17.05 | 22.5% | 19.00 | 13.65 | 0 → 310 |

Tuned lowered the median in all 48 matched scene and block pairs. Absolute times varied substantially across sessions with unlocked GPU clocks. In trial A the slowest network interval was 18.06 ms. Of 129 late frames, 95 came from relief and radial fins. The median time outside the network rose from 3.28 ms on early frames to 4.42 ms on late frames. This includes other GPU work, submission and the queue callback.

## Comparison with the newer eighth-resolution control

A [subsequent change](PADEIGHTH.md) extended padding to twelve more attention passes. We compared it directly with Tuned in a separate [four-scene trial](results/eighth-tuned-640.json), using eight blocks of ten timed poses per scene and mode. At 640 × 384 the frame median fell from 23.70 to 18.90 ms (20.3%), p95 from 26.70 to 21.00 ms and network median from 20.30 to 15.71 ms. The number of complete frames below 20 ms rose from 0 to 260 out of 320. All 40 paired images and 36 adjacent changes matched. The starting kernel and block length differ from trials A and B.

## Which changes helped?

We tested seven cumulative configurations on the rotating relief scene. Each configuration took each position once across seven timed blocks of 12 frames. The table reports the medians from the intact network and complete frame. Individual dispatch profiles are instrumented separately. [Raw layout trial](results/layout-640.json) · [Online research and source links](RESEARCH.md)

| Mode suffix | Change added | Network | Frame |
|---|---|---:|---:|
| padquarter | Existing score padding through quarter resolution | 20.43 | 24.35 |
| padall | Extend the 72-half score pitch to all 62 window passes | 20.18 | 24.05 |
| padqkv | Store 32 query, key or value channels in rows of 40 halves | 19.37 | 23.00 |
| fusionpitch | Pad the ten fused intermediate tiles to 136 halves per row | 18.89 | 22.60 |
| pfull | Pad staged input and output tiles when they fit within 32 KiB | 16.97 | 20.80 |
| retile | Share activation loads across more output channels and retune wide products | 16.50 | 20.10 |
| tuned | Cap the reduction stage at 64 channels, preserving matrix order | 15.80 | 19.90 |

The largest single change in the intact network was padding the projection tiles. The layout also changes memory use and potentially occupancy. We have no direct bank-conflict measurements. Exploratory variants that widened the activation lookup table or removed a store barrier gave inconsistent end-to-end gains and were dropped.

## Accuracy and repeatability

The three paired trials together had **zero differing RGB bytes** across 240 corresponding frames and zero adjacent residual changes across 228 transitions. The repeat test compares rounds two and three with the first round within each mode, with zero mismatches in 960 comparisons. These are checks of displayed RGB.

Against the [original arithmetic](results/tuned-reference-640.json), 80 additional captures at 640 × 384 averaged 2.066 absolute RGB levels of error with a peak of 41. Across 76 transitions, the mean absolute change in signed error was 1.582 levels with a peak of 38. The measure uses fixed screen coordinates, so moving edges can contribute. There is no perceptual or official NVIDIA reference in this test.

## Reproduction

We used Ubuntu, Chrome 157.0.8103.38 in headless Vulkan mode, driver 615.71.09, Three.js 0.186.0 and upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. Use the [standard setup](README.md) and run each command separately. All measurements below use the same four scenes except the seven-layout trial. The last command captures images only for comparison. All six commands write JSON in the project root.

```sh
node speed.mjs --width 512 --height 320 --scenes 4 --blocks 5 --frames 20 --repeat 3 --profile 1 --modes turbo-fused32-padquarter-stream,turbo-fused32-tuned-stream --every 1 --deferred 1 --out tuned-512
node speed.mjs --width 640 --height 384 --scenes 4 --blocks 5 --frames 20 --repeat 3 --profile 1 --modes turbo-fused32-padquarter-stream,turbo-fused32-tuned-stream --every 1 --deferred 1 --out tuned-640
node speed.mjs --width 640 --height 384 --scenes 4 --blocks 5 --frames 20 --repeat 3 --profile 1 --modes turbo-fused32-tuned-stream,turbo-fused32-padquarter-stream --every 1 --deferred 1 --out replicate-640
node speed.mjs --width 640 --height 384 --scenes 4 --blocks 9 --frames 10 --profile 1 --modes turbo-fused32-padeighth-stream,turbo-fused32-tuned-stream --every 1 --deferred 1 --out eighth-tuned-640
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --blocks 8 --frames 12 --profile 1 --rotate 1 --modes turbo-fused32-padquarter-stream,turbo-fused32-padall-stream,turbo-fused32-padqkv-stream,turbo-fused32-fusionpitch-stream,turbo-fused32-pfull-stream,turbo-fused32-retile-stream,turbo-fused32-tuned-stream --every 1 --deferred 1 --out layout-640
node speed.mjs --width 640 --height 384 --modes 0,turbo-fused32-tuned-stream --blocks 1 --frames 20 --every 1 --out tuned-reference-640
```

For each timed comparison, block zero captures every image and is excluded from timing. Subsequent blocks reset history once per mode and use five warmups. The pair order alternates by scene and block. GPU timestamps bracket the single network compute pass and are resolved after the scene loop. Wall time starts before rendering and ends after queue completion. It excludes model loading, compilation, readback, display refresh and compositing. Percentiles use linear interpolation.

Run `npm test` to check the committed trials and shader layouts. With the viewer running, `node check.mjs --tuned` exercises mode switches. Rebuild the paper with `bash paper/build.sh` using Python 3, latexmk, pdfLaTeX and BibTeX.
