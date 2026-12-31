import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const data = JSON.parse(
  readFileSync(process.argv[2] || "results/hotbench.json"),
);
assert.equal(data.results.length, 4);
assert.deepEqual(data.counts, [358, 62]);
const median = (xs) => {
  const a = xs.slice().sort((x, y) => x - y);
  assert.ok(a.length && a.every(Number.isFinite));
  return (a[Math.floor(a.length / 2)] + a[Math.floor((a.length - 1) / 2)]) / 2;
};
for (const mask of [0, 1, 2, 3, 7]) {
  const frames = data.results.flatMap((r) =>
    r.frames.filter((t) => t.mask === mask),
  );
  assert.equal(frames.length, 20);
  assert.ok(frames.every((t) => t.gpu > 0 && t.wall > 0));
  const image = data.results.map(
    (r) => r.checks.find((v) => v.mask === mask).diff.image,
  );
  assert.ok(
    image.every(
      (i) =>
        Number.isFinite(i.mae) && i.count === 512 * 320 * 4 && i.max <= 255,
    ),
  );
  if (mask === 0) assert.ok(image.every((i) => i.different === 0));
  console.log(
    mask,
    "GPU",
    median(frames.map((t) => t.gpu)),
    "wall",
    median(frames.map((t) => t.wall)),
    "RGBA MAE",
    image.map((i) => i.mae.toFixed(3)).join(", "),
  );
}
for (const mask of [0, 7]) {
  const profiles = data.profiles.filter((p) => p.mask === mask);
  assert.equal(profiles.length, 2);
  for (const name of ["gemm_fp8", "window_attend"]) {
    const ms = median(
      profiles.map((p) => p.times.find((k) => k.name === name).milliseconds),
    );
    console.log(mask, name, ms);
  }
}
