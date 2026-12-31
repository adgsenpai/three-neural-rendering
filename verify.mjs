import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
const load = (name) =>
  JSON.parse(readFileSync("results/" + name + ".json", "utf8"));
const teacher = load("teacher"),
  compact = load("compact"),
  comparison = load("comparison"),
  matrix = load("matrix");
const stats = (values) => {
  assert.ok(values.every((x) => Number.isFinite(x) && x > 0));
  const v = [...values].sort((a, b) => a - b);
  return [
    ...[0.5, 0.95, 1].map((p) =>
      Number(v[Math.ceil(v.length * p) - 1].toFixed(2)),
    ),
    v.filter((x) => x >= 20).length,
  ];
};
assert.equal(teacher.results.length, 4);
assert.equal(compact.length, 12);
for (const [i, s] of teacher.results.entries()) {
  assert.equal(i, s.id);
  assert.equal(s.frames.length, 30);
  for (const k of ["gpu", "wall"])
    assert.deepEqual(stats(s.frames.map((f) => f[k])), comparison[i][k]);
  console.log("full", i, comparison[i].wall, comparison[i].mae);
}
for (const [w, expected] of [
  [512, [3, 4.6, 7.3, 0]],
  [1280, [3.1, 3.7, 8.2, 0]],
  [1920, [3.3, 4, 7.7, 0]],
]) {
  const rows = compact.filter((r) => r.width === w);
  assert.deepEqual(
    rows.map((r) => r.id),
    [0, 1, 2, 3],
  );
  assert.ok(rows.every((r) => r.samples.length === 120));
  const s = stats(rows.flatMap((r) => r.samples));
  assert.deepEqual(s, expected);
  console.log("compact", w, s);
}
assert.equal(matrix.maxError, 0);
assert.equal(matrix.times.length, 10);
console.log("matrix", stats(matrix.times));
