import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { sequenceMeter } from "./sequence.js";

const pixel = (v, a = 255) => Uint8Array.of(v, v, v, a);
const measure = sequenceMeter(1, 1);
assert.throws(() => measure(pixel(0), new Uint8Array(3)));
assert.equal(measure(pixel(2), pixel(4)).temporal, null);
assert.deepEqual(measure(pixel(80), pixel(82, 0)).temporal,
  { mae: 0, max: 0, changed: 0 });
assert.deepEqual(measure(pixel(80), pixel(78)).temporal,
  { mae: 4, max: 4, changed: 3 });
measure(pixel(255), pixel(0));
assert.equal(measure(pixel(0), pixel(255)).temporal.max, 510);

// A single-frame pulse between sparse checks must register twice.
const meter = sequenceMeter(320, 320);
const base = new Uint8Array(320 * 320 * 4);
const test = base.slice();
const trace = Array.from({ length: 30 }, (_, i) => {
  test[test.length - 2] = i === 9 ? 24 : 0;
  test[3] = i;
  return meter(base, test);
});
assert.ok([0, 14, 29].every(i => trace[i].max === 0));
assert.deepEqual(trace.filter(f => f.temporal?.changed).map(f => f.i), [9, 10]);
assert.equal(trace[9].temporal.mae, 24 / (320 * 320 * 3));
assert.equal(trace[10].temporal.max, 24);
console.log("Synthetic sequence checks passed");

// Reverse triangle inequality applied to archived mean absolute RGB errors.
const archive = JSON.parse(readFileSync("results/motion.json"));
for (const { id, checks } of archive.results) {
  assert.deepEqual(checks.map(c => c.i), [0, 14, 29]);
  const [a, b, c] = checks.map(f => f.mae);
  console.log("scene", id, "mean adjacent residual change lower bound",
    ((Math.abs(b - a) + Math.abs(c - b)) / 29).toFixed(6));
}
