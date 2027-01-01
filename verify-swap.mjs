import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = name => JSON.parse(readFileSync(`results/${name}-512.json`));
const { width, height, frames, modes, runs } = read("swap");
const prior = read("inputs");
assert.deepEqual([width, height, frames], [512, 320, 20]);
assert.deepEqual(modes, prior.modes);
assert.deepEqual(runs.map(r => r.name), ["baseline", "instanced", "colorOnly", "velocityOnly", "restored"]);
assert.deepEqual(runs[1].errors, prior.checks.map(({ frame, mae, max, changed, temporal }) =>
  ({ i: frame, mae, max, changed, temporal })));
for (const { name, wall, errors } of runs) {
  assert.equal(wall.length, frames);
  assert.ok(wall.every(ms => Number.isFinite(ms) && ms > 0));
  assert.equal(errors.length, name === "baseline" ? 0 : frames);
  for (const [i, e] of errors.entries()) {
    assert.equal(e.i, i);
    if (!i) assert.equal(e.temporal, null);
    for (const r of i ? [e, e.temporal] : [e]) {
      assert.ok(Number.isInteger(r.changed) && r.changed >= 0 && r.changed <= width * height * 3);
      assert.ok(Number.isInteger(r.max) && r.max <= (r === e ? 255 : 510));
      assert.ok(r.mae >= 0 && r.mae <= r.max);
      if (name === "restored") assert.deepEqual([r.changed, r.max, r.mae], [0, 0, 0]);
      else assert.ok(r.mae > 0 && r.changed > 0);
    }
  }
  const t = [...wall].sort((a,b) => a-b);
  console.log(name, (t[9]+t[10])/2, t[18]*0.95+t[19]*0.05, t.filter(ms => ms < 20).length);
  if (errors.length) for (const rows of [errors, errors.slice(1).map(e => e.temporal)])
    console.log(rows.reduce((s,r) => s+r.mae, 0)/rows.length, Math.max(...rows.map(r => r.max)));
}
