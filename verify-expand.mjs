import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
for (const name of ["expand","fuse3","fuse10"]) verify(name);

function verify(name) {
  const d = JSON.parse(readFileSync(`results/${name}-640.json`));
  const fused = name !== "expand";
  console.log(name);
  const poses = Array.from({length:15},(_,i)=>i);
  function quantile(values,p=0.5) {
    const a = [...values].sort((x,y)=>x-y);
    const x = (a.length-1)*p, i = Math.floor(x);
    return a[i]+(x-i)*(a[Math.ceil(x)]-a[i]);
  }
  assert.deepEqual(d.info.full,[640,384]);
  assert.deepEqual(d.modes,fused ? ["turbo","turbo-fused32"] : ["turbo","turbo-expand-2","turbo-expand-4"]);
  assert.equal(d.results.length,75*d.modes.length);
  assert.equal(d.checks.length,15*(d.modes.length-1));
  assert.equal(d.profiles.length,3*d.modes.length);
  for (let b=0;b<5;b++) {
    const order = b%2 ? [...d.modes].reverse() : d.modes;
    assert.deepEqual(d.results.filter(f=>f.block===b).map(f=>[f.id,f.mode,f.i]),
      order.flatMap(m=>poses.map(i=>[2,m,i])));
  }
  for (const mode of d.modes) {
    const rows = d.results.filter(f=>f.mode===mode && f.block>0);
    assert.ok(rows.every(f=>Number.isFinite(f.wall) && f.wall>=f.gpu && f.gpu>0));
    const wall = rows.map(f=>f.wall);
    const profiles = d.profiles.filter(p=>p.mode===mode);
    assert.equal(profiles.length,3);
    const time = profiles.map(({sum})=>{
      assert.equal(sum.gemm_fp8[1],358);
      assert.equal(sum.expansion[1],10);
      assert.ok(sum.expansion[0]>0 && sum.expansion[0]<sum.gemm_fp8[0]);
      if (fused) {
        assert.equal(sum.contraction[1],10);
        return sum.expansion[0]+sum.contraction[0];
      }
      return sum.expansion[0];
    });
    console.log(mode,quantile(wall),quantile(wall,.95),quantile(rows.map(f=>f.gpu)),
      quantile(time),wall.filter(t=>t<20).length,
      [1,2,3,4].map(b=>quantile(rows.filter(f=>f.block===b).map(f=>f.wall))));
    if (mode==="turbo") continue;
    const checks = d.checks.filter(c=>c.mode===mode && c.ref==="turbo" && c.id===2);
    assert.deepEqual(checks.map(c=>c.frame),poses);
    for (const c of checks) {
      assert.deepEqual([c.changed,c.max,c.mae,c.over8],[0,0,0,0]);
      assert.deepEqual(c.temporal,c.frame ? {max:0,mae:0,changed:0} : null);
    }
  }
}
