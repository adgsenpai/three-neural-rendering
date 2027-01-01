import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = name => JSON.parse(readFileSync(`results/${name}-512.json`));
const { width, height, frames, modes, pulse, runs } = read("pulse");
assert.deepEqual([width, height, frames, pulse], [512, 320, 20, 2]);
assert.deepEqual(modes, read("swap").modes);
assert.deepEqual(runs.map(r => r.name), ["baseline", "instanced", "colorOnly", "velocityOnly", "restored"]);
assert.deepEqual(runs[1].errors, runs[3].errors);
assert.deepEqual(runs[2].errors, runs[4].errors);
const channels = width * height * 3;
for (const {name, wall, errors} of runs) {
  assert.equal(wall.length, frames);
  assert.ok(wall.every(ms => Number.isFinite(ms) && ms > 0));
  assert.equal(errors.length, name === "baseline" ? 0 : frames);
  for (const [i, e] of errors.entries()) {
    assert.equal(e.i, i);
    if (!i) assert.equal(e.temporal, null);
    if (i === pulse) assert.deepEqual(e.temporal, {mae:e.mae, max:e.max, changed:e.changed});
    const active = i >= pulse && (name === "velocityOnly" || name === "instanced");
    for (const r of i ? [e, e.temporal] : [e]) {
      if (!active) assert.deepEqual([r.mae, r.max, r.changed], [0, 0, 0]);
      else {
        assert.ok(Number.isInteger(r.changed) && r.changed > 0 && r.changed <= channels);
        assert.ok(Number.isInteger(r.max) && r.max <= (r === e ? 255 : 510));
        assert.ok(r.mae >= r.changed / channels && r.mae <= r.max * r.changed / channels);
      }
    }
  }
  const t = [...wall].sort((a,b) => a-b);
  console.log(name, (t[9]+t[10])/2, t[18]*0.95+t[19]*0.05, t.filter(ms => ms < 20).length);
}
const tail = runs[3].errors.slice(pulse + 1);
console.log("Matching-input frames", tail.length, "final RGB MAE", tail.at(-1).mae,
  "mean temporal MAE", tail.reduce((s,e) => s + e.temporal.mae, 0) / tail.length);
