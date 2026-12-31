import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const x = JSON.parse(readFileSync(process.argv[2] || "results/motion.json"));
assert.equal(x.width, 320);
assert.equal(x.height, 320);
assert.equal(x.results.length, 4);
for (const mask of [0, 7]) {
  const frames = x.results.flatMap((r) =>
    r.frames.filter((f) => f.mask === mask),
  );
  assert.equal(frames.length, 120);
  assert.ok(frames.every((f) => f.wall > 0 && f.gpu > 0));
  const t = frames.map((f) => f.wall).sort((a, b) => a - b);
  console.log(
    mask,
    (t[59] + t[60]) / 2,
    t[113] * 0.95 + t[114] * 0.05,
    t[119],
    t.filter((v) => v < 20).length,
  );
}
const checks = x.results.flatMap((r) => r.checks);
assert.equal(checks.length, 12);
assert.ok(checks.every((c) => c.mae >= 0 && c.max <= 255));
console.log(
  "range",
  Math.min(...checks.map((c) => c.mae)),
  Math.max(...checks.map((c) => c.mae)),
  Math.max(...checks.map((c) => c.max)),
);
