import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

for (const name of ["phases", "deferred"]) verify(name);

function verify(name) {
  const d = JSON.parse(readFileSync(`results/${name}-512.json`));
  console.log(name);
  const poses = Array.from({ length: 20 }, (_, i) => i);
  assert.deepEqual(d.info.full, [512, 320]);
  assert.deepEqual(d.modes, ["turbo-stream", "turbo-fused32-stream"]);
  assert.equal(d.results.length, 400);
  assert.equal(d.checks.length, 40);
  for (const id of [2, 3]) {
    for (let block = 0; block < 5; block++) {
      const order = (id + block) % 2 ? [...d.modes].reverse() : d.modes;
      const rows = d.results.filter(f => f.id === id && f.block === block);
      assert.deepEqual(rows.map(f => [f.mode, f.i]), order.flatMap(m => poses.map(i => [m, i])));
      for (const f of rows) {
        if (name === "deferred") {
          assert.ok(Number.isFinite(f.gpu) && f.gpu > 0 && f.gpu <= f.wall);
          f.remainder = f.wall - f.gpu;
        } else assert.equal(f.gpu, null);
        assert.ok(f.render >= 0 && f.wait >= 0 && f.wall > 0);
        assert.ok(Math.abs(f.render + f.wait - f.wall) < 0.002);
      }
    }
    const checks = d.checks.filter(c => c.id === id);
    assert.deepEqual(checks.map(c => c.frame), poses);
    for (const c of checks) {
      assert.equal(c.mode, d.modes[1]);
      assert.equal(c.ref, d.modes[0]);
      assert.deepEqual([c.max, c.mae, c.changed, c.over8], [0, 0, 0, 0]);
      assert.deepEqual(c.temporal, c.frame ? {mae:0, max:0, changed:0} : null);
    }
  }

  function summary(rows) {
    if (!rows.length) return { count: 0 };
    function q(key, p = 0.5) {
      const a = rows.map(f => f[key]).sort((x,y) => x-y);
      const x = (a.length-1)*p, i = Math.floor(x);
      return +(a[i]+(x-i)*(a[Math.ceil(x)]-a[i])).toFixed(3);
    }
    return { count: rows.length, wall: q("wall"), p95: q("wall", .95),
      ...(name === "deferred" ? { gpu: q("gpu"), remainder: q("remainder"),
        gpuMisses: rows.filter(f => f.gpu >= 20).length } : {}),
      render: q("render"), wait: q("wait"), misses: rows.filter(f => f.wall >= 20).length };
  }
  for (const mode of d.modes) {
    const rows = d.results.filter(f => f.mode === mode && f.block > 0);
    console.log(mode, summary(rows));
    console.log("hits", summary(rows.filter(f => f.wall < 20)));
    console.log("misses", summary(rows.filter(f => f.wall >= 20)));
    for (const id of [2, 3]) console.log(id, summary(rows.filter(f => f.id === id)));
  }
}
