# GPU power limits during the 640 × 384 attention replay

On 2 January 2027 all 16 timed block-end samples reported an active software power cap. None reported software or hardware thermal slowdown. Graphics clocks ranged from 1702 to 2347 MHz, memory stayed at 9001 MHz, power ranged from 35.71 to 50.41 W and temperature ranged from 60 to 65 °C. The GPU started at 49 °C.

These are snapshots after queue completion. Counters can repeat across samples and sampling pauses the benchmark between blocks. The data cannot identify the cause of any individual miss or establish what limited the [previous trial](PADEIGHTH.md). No power or clock settings changed.

| Attention padding through | Frame median / p95 ms | Network median / p95 ms | Network under 20 ms |
|---|---:|---:|---:|
| Quarter | 23.55 / 27.27 | 19.655 / 22.171 | 39/64 |
| Eighth | 23.05 / 26.59 | 18.624 / 21.220 | 49/64 |

Eighth-resolution padding improved the frame median in five of eight paired blocks. Neither mode finished a complete frame below 20 ms. Keep the candidate optional. Next compare padding the remaining C256 and C512 windows together against the eighth-resolution control, tracking the same counters.

## Reproduction

RTX 5060 Laptop GPU, driver 615.71.09, Chrome 157.0.8103.38, upstream caaf519ff0c8c872a6d7c02d73b5509b14276651. The rotating boxes replay compares two approximate full independent OpenDLSS-NR configurations. The reference implementation remains unchanged. Compact shaders and official NVIDIA DLSS are outside this experiment.

Block zero matched every displayed RGB byte across eight poses with zero change in signed error over seven adjacent transitions. The table excludes capture and uses eight alternating blocks per mode with five warmups and eight timed frames each. Network timestamps use deferred readback. The optional telemetry flag requires one NVIDIA GPU with the queried nvidia-smi fields. Each synchronous query runs after the final timed frame in its block and exits before rendering resumes.

```sh
node speed.mjs --width 640 --height 384 --first 2 --scenes 1 --modes turbo-fused32-padquarter-stream,turbo-fused32-padeighth-stream --blocks 9 --frames 8 --every 1 --deferred 1 --telemetry 1 --out clock
node verify-clock.mjs
```

The benchmark writes clock.json locally. The verifier checks the [archive](results/clock-640.json) against the previous image statistics and recomputes the timing and counter summaries.
