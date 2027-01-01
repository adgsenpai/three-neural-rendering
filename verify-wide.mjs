import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const mean = a => a.reduce((s,x) => s+x,0)/a.length;
const quantile = (values,p) => {
  const a = [...values].sort((x,y) => x-y);
  const x = p*(a.length-1), i = Math.floor(x);
  return a[i]+(x-i)*(a[Math.ceil(x)]-a[i]);
};
const poses = Array.from({length:15}, (_,i)=>i);
for (const name of ["wide","drift"]) {
  const d = JSON.parse(readFileSync(`results/${name}-640.json`));
  const timed = name === "wide", blocks = timed ? 2 : 1;
  assert.deepEqual(d.info.full,[640,384]);
  assert.deepEqual(d.modes,[timed ? "turbo" : "0","turbo-stream"]);
  assert.equal(d.results.length,120*blocks);
  assert.equal(d.checks.length,timed ? 8 : 60);
  for (let id=0; id<4; id++) {
    for (let b=0; b<blocks; b++) {
      const rows = d.results.filter(f=>f.id===id && f.block===b);
      const order = (id+b)%2 ? [...d.modes].reverse() : d.modes;
      assert.deepEqual(rows.map(f=>[f.mode,f.i]),order.flatMap(m=>poses.map(i=>[m,i])));
      assert.ok(rows.every(f=>Number.isFinite(f.wall) && f.wall>0 &&
        (f.mode==="turbo-stream" ? f.gpu===null : f.gpu>0)));
    }
    const checks = d.checks.filter(c=>c.id===id);
    assert.deepEqual(checks.map(c=>c.frame),timed ? [0,14] : poses);
    for (const c of checks) {
      assert.equal(c.mode,d.modes[1]);
      assert.equal(c.ref,d.modes[0]);
      if (timed) assert.equal(c.changed,0);
      else if (!c.frame) assert.equal(c.temporal,null);
      else assert.ok(c.temporal.mae>=0 && c.temporal.mae<=c.temporal.max && c.temporal.max<=510);
    }
    if (!timed) console.log(id,mean(checks.map(c=>c.mae)),mean(checks.slice(1).map(c=>c.temporal.mae)));
  }
  if (timed) for (const mode of d.modes) {
    const rows = d.results.filter(f=>f.mode===mode), wall = rows.map(f=>f.wall);
    console.log(mode,quantile(wall,.5),quantile(wall,.95),wall.filter(t=>t<20).length,
      mode==="turbo" ? quantile(rows.map(f=>f.gpu),.5) : "no GPU timestamp");
  } else for (const rows of [d.checks,d.checks.map(c=>c.temporal).filter(Boolean)]) {
    console.log(rows.length,mean(rows.map(c=>c.mae)),Math.max(...rows.map(c=>c.max)));
  }
}
