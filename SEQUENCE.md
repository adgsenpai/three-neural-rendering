# Adjacent-frame RGB error experiment

The archived [320 × 320 trace](results/motion.json) checks frames 0, 14 and 29. A 24-level pulse in one blue channel on frame 9 passed all three checks in a synthetic CPU experiment. The new meter caught a peak of 24 on transitions 8 → 9 and 9 → 10. It also detected a sign flip from +2 to −2 despite constant absolute error, ignored alpha changes and measured zero temporal error for a constant bias over changing inputs. Reproduce with `node verify-sequence.mjs`.

## What the archive establishes

Let e(t) be candidate RGB minus reference RGB in signed byte units at fixed screen coordinates. Compute mean absolute e(t) for spatial error and mean absolute [e(t) − e(t−1)] for temporal error. The latter captures changes in the discrepancy between renders, including motion of biased edges. It cannot establish perceptual flicker or distinguish it from misregistration. A constant bias still needs the spatial check.

For archived spatial means a, b, c at the three checks, (|b−a| + |c−b|)/29 bounds mean temporal error from below by the triangle inequality. Rounded results for reference mask 0 versus approximate full graph mask 7 follow.

| Scene | Lower bound in RGB levels per step |
| --- | ---: |
| Torus knot | 0.019011 |
| Spheres | 0.025486 |
| Boxes | 0.009144 |
| Cones | 0.008341 |

These bounds cannot rank actual temporal quality. The archive lacks intermediate signed errors. No new GPU measurements were made.

## Paired GPU replay

With the existing local setup, run `npm run sequence` for masks 0 and 7 or `npm run sequence -- --retain` for masks 7 and 15. The retention comparison alternates order by scene. Absolute metrics are symmetric under swapping both sequences. Each mode resets history, warms up for five poses and captures 30 consecutive poses per scene. The first pose has no predecessor. Each run yields 120 spatial comparisons and 116 transitions across four scenes.

Only aggregates go to local `sequence.json` or `retain-sequence.json`. Readback every frame disturbs pacing, so collect timings separately with `npm run motion` or `npm run retain`. For retention expect zero changed RGB channels throughout. Inspect the first disagreement before enabling the candidate. See the [paired retention results](PAIRED.md) for GPU validation at 320 × 320.
