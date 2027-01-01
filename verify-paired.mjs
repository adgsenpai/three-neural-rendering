import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

function verify(sequence) {
  const name = sequence ? "sequence" : "motion";
  const data = JSON.parse(readFileSync(`results/retain-${name}.json`));
  assert.deepEqual([data.width, data.height, data.trial, data.sequence],
    [320, 320, true, sequence]);
  assert.equal(data.results.length, 4);
  for (const [id, s] of data.results.entries()) {
    assert.equal(s.id, id);
    assert.deepEqual(s.order, id % 2 ? [15, 7] : [7, 15]);
    const poses = Array.from({ length: 30 }, (_, i) => i);
    assert.deepEqual(s.frames.map(f => [f.mask, f.i]),
      sequence ? [] : s.order.flatMap(m => poses.map(i => [m, i])));
    assert.deepEqual(s.checks.map(c => c.i), sequence ? poses : [0, 14, 29]);
    for (const c of s.checks) {
      assert.deepEqual([c.max, c.mae, c.changed], [0, 0, 0]);
      if (sequence) assert.deepEqual(c.temporal,
        c.i ? { max: 0, mae: 0, changed: 0 } : null);
    }
  }
  return data.results;
}

const scenes = verify(false);
verify(true);
for (const mask of [7, 15]) {
  for (const key of ["wall", "gpu"]) {
    const times = s => s.frames.filter(f => f.mask === mask).map(f => f[key]);
    const all = scenes.flatMap(times);
    assert.ok(all.every(t => Number.isFinite(t) && t > 0));
    function quantile(values, p) {
      const sorted = [...values].sort((a, b) => a - b);
      const x = p * (sorted.length - 1);
      const i = Math.floor(x);
      return sorted[i] + (x - i) * (sorted[Math.ceil(x)] - sorted[i]);
    }
    console.log(mask, key, {
      median: quantile(all, 0.5), p95: quantile(all, 0.95),
      under20: all.filter(t => t < 20).length,
      sceneMedians: scenes.map(s => quantile(times(s), 0.5)),
    });
  }
}
