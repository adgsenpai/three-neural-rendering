# Faster kernels for the full 451-dispatch network

RTX 5060 Laptop GPU, headless Chrome 157, 1 January 2027. All modes run in the same page, in alternating order, with history active and five warm-up frames per block. Frame time runs from the scene render to GPU queue completion. Screen refresh, readback and compilation are not included.

| Size | Mode | Network GPU median | Frame median | Frame p95 | Samples |
|---|---|---:|---:|---:|---:|
| 320 × 320 | 0, reference | 96.03 ms | 99.55 ms | 105.51 ms | 120 |
| 320 × 320 | 7, previous best | 35.79 ms | 39.40 ms | 63.14 ms | 120 |
| 320 × 320 | 15, retained accumulators | 32.16 ms | 35.40 ms | 63.32 ms | 120 |
| 320 × 320 | turbo | 13.40 ms | 16.70 ms | 49.50 ms | 120 |
| 512 × 320 | 0, reference | 112.35 ms | 116.00 ms | 119.10 ms | 80 |
| 512 × 320 | 7, previous best | 41.36 ms | 45.10 ms | 47.00 ms | 80 |
| 512 × 320 | 15, retained accumulators | 37.08 ms | 40.60 ms | 42.30 ms | 80 |
| 512 × 320 | turbo | 16.03 ms | 19.05 ms | 20.21 ms | 80 |

The older 76.75 ms at 512 × 320 came from another session. Compare only rows measured together. The laptop changes its clocks and power limit during the day.

Raw samples: [320](results/speed-round1-320.json), [512](results/speed-round1-512.json).

Code: [turbo.js](turbo.js) (kernels), [speed.js](speed.js) and [speed.mjs](speed.mjs) (test).
