# Three.js neural rendering lab

[Updated paper (PDF)](paper/main.pdf) · [Tuned renderer and reproduction commands](TUNING.md) · [Raw results](results/)

On an RTX 5060 Laptop GPU, the opt-in **Full · Tuned** renderer reduced median frame time from **18.20 to 14.80 ms at 512 × 320** and from **25.10 to 19.70 ms at 640 × 384** in paired four-scene trials. A second 640 × 384 run fell from 22.00 to 17.05 ms. The two larger trials finished 191 and 310 of 320 frames below 20 ms, respectively. The control used score padding through quarter resolution. Against the newer eighth-resolution control, Tuned reduced the median from 23.70 to 18.90 ms at 640 × 384. Both paths approximate the original network. [Results and limitations](TUNING.md)

<details>
<summary>Earlier experiments</summary>

[Eighth-resolution attention at 640 × 384](PADEIGHTH.md)

[Quarter-resolution attention at 640 × 384](PADQUARTER.md)

[Half-resolution attention at 640 × 384](PADHALF.md)

[Padded window attention at 640 × 384](PAD.md)

[Fused FP8 output storage at 640 × 384](SPLIT.md)

[Render bundles and motion precision](BUNDLE.md)

[History reset after a motion change](RESET.md)

[Single-frame motion and temporal stability](PULSE.md)

[Color and motion replay](SWAP.md)

[Color and motion differences before inference](INPUTS.md)

[Box instancing and deadline misses](BOXES.md)

[Streamed network GPU timestamps and frame deadlines](DEFERRED.md)

[Where streamed frames exceeded 20 ms](PHASES.md)

[Streamed FP8 fusion across four scenes](STREAM-FUSION.md)

[Fused FP8 expansion and contraction at 640 × 384](FUSION.md)

[FP8 expansion tile comparison at 640 × 384](EXPAND.md)

[640 × 384 window attention and FP8 comparison](ISOLATE.md)

[Third generation kernels and median timings](SPEED.md)

[How others integrate neural rendering](RESEARCH.md)

[RTX 5060 paired FP8 timings and temporal replay](PAIRED.md)

[Guided neural pass at 1080p: pictures, controls and flicker test](QUALITY.md)

[Adjacent-frame RGB error experiment](SEQUENCE.md)

[FP8 accumulator experiment and CPU trace](ACCUMULATOR.md)

[Latest FP8 and window attention benchmarks](ACCELERATION.md)

[Full network subgroup benchmarks and numerical checks](PROJECTIONS.md)

[Read the RTX 5060 test report](REPORT.md) · [Raw frame times](results/) · [Experimental matrix test](matrix.mjs)

</details>

A WebGPU comparison viewer with four procedural scenes. The compact pass fits a small colour and edge model. The full pass runs the community OpenDLSS-NR implementation with a compatible local model. This is independent research by ADGSTUDIOS and has no NVIDIA endorsement.

## Run locally

Use Node 22+, npm, Python 3, Git, Bash and a recent WebGPU browser. The setup script fetches pinned source code. It does not retrieve any model.

```bash
git clone https://github.com/adgsenpai/three-neural-rendering.git
cd three-neural-rendering
npm ci
npm run prepareNR
npm test
npm start
```

Open [localhost on port 8056](http://127.0.0.1:8056/). Pick a scene, freeze rotation and switch modes. Stop with Ctrl+C. The server listens on loopback. Use a trusted machine since other local clients can read files served by this process.

| Mode | Input | What you see |
|---|---|---|
| Original | No model | Three.js with the reference display transform |
| Compact | Included example.json or your local.json | 64 ReLU units fitted to an analytic contrast and colour curve by default |
| Full | Authorized local weights | 451 WebGPU dispatches and temporal history |
| Split | Same as full | Original left, full output right |
| Full · subgroup projections | Local weights and supported experimental NVIDIA WebGPU device | Two faster FP16 kernels with possible pixel differences |
| Full · approximate FP8 + attention | Local weights and experimental NVIDIA WebGPU | Modified arithmetic throughout the full graph |
| Full · Tuned | Local weights, experimental NVIDIA subgroup matrices and about 292 MB of extra GPU memory | Streamed full network with padded attention and fused projections at 512 × 320 |

The bundled example is independent of the private benchmark checkpoint. It demonstrates the same compact architecture with a different appearance. Regenerate it with `python3 train.py --public`. For full mode put a compatible manifest in `weights/manifest.json` and binaries in `weights/model/stages/`. Use only models you have rights to use. Expect a long initial compile. The full path requires shader-f16 and 32 KiB of workgroup storage.

## Reproduce the experiments

The browser scripts target Linux with Google Chrome and the NVIDIA Vulkan ICD. They use Playwright's temporary headless profile with experimental WebGPU flags. Run only on trusted local code in an isolated environment. No extensions or permanent browser changes are required. Install NumPy and Pillow in a Python virtual environment for fitting and comparisons.

```bash
# With the viewer running, in another terminal
node check.mjs
# Add --full for split and full or --tuned for the accelerated mode and switching checks
# Independent matrix microbenchmark
npm run matrix
# With your own compatible model
npm run full
OPENBLAS_NUM_THREADS=1 python3 train.py
npm run compact
```

These commands generate local measurements and fitted parameters outside the tracked results directory. Restart the viewer or reload to use local.json. The matrix script expects the experimental Chromium subgroup matrix API and a 32-lane NVIDIA subgroup. It reports errors on unsupported systems. The benchmark uses an internal presentation method from the pinned library for pixel readback. Keep the upstream pin when reproducing results.

The `npm test` command recalculates timing summaries from the archived observations. It does not invoke the GPU. See [the report](REPORT.md) for the exact scope and failure cases.

## Credits

[Three.js](https://github.com/mrdoob/three.js), [bhouston/three-dlss-nr](https://github.com/bhouston/three-dlss-nr) and [maanHimself/OpenDLSS-NR](https://github.com/maanHimself/OpenDLSS-NR) retain their respective licences and notices. The viewer, scenes, compact model fitting, matrix experiment and benchmark harness live in this repository.

Made with love by ADGSTUDIOS.
