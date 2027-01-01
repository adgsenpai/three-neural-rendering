import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const d = JSON.parse(readFileSync("results/isolate-640.json"));
const previous = JSON.parse(readFileSync("results/drift-640.json")).checks.filter(c => c.id === 2);
const mean = a => a.reduce((s,x) => s+x,0)/a.length;
const median = a => [...a].sort((x,y)=>x-y)[(a.length-1)/2];
const poses = Array.from({length:15},(_,i)=>i);
assert.deepEqual(d.info.full,[640,384]);
assert.deepEqual(d.modes,["0","turbo","turbo-ref-window","turbo-ref-gemm"]);
assert.equal(d.results.length,120);
assert.equal(d.checks.length,45);
assert.equal(d.profiles.length,12);
for (const mode of d.modes) {
  const rows = d.results.filter(f => f.mode===mode);
  assert.ok(rows.every(f=>f.id===2 && f.wall>=f.gpu && f.gpu>0));
  const times = [0,1].map(b=>{
    const block = rows.filter(f=>f.block===b);
    assert.deepEqual(block.map(f=>f.i),poses);
    return median(block.map(f=>f.wall));
  });
  const p = d.profiles.filter(x=>x.mode===mode);
  assert.equal(p.length,3);
  const profile = (key,count) => median(p.map(x=>{
    const [ms,n] = x.sum[key];
    assert.equal(n,count);
    assert.ok(ms>0);
    return ms;
  }));
  console.log(mode,times,profile("gemm_fp8",358),profile("window_attend",62));
  if (mode==="0") continue;
  const checks = d.checks.filter(c=>c.mode===mode);
  assert.deepEqual(checks.map(c=>c.frame),poses);
  assert.equal(checks[0].temporal,null);
  assert.ok(checks.every(c=>c.id===2 && c.ref==="0" && c.mae>=0 && c.mae<=c.max));
  if (mode==="turbo") assert.deepEqual(checks.map(c=>({...c,mode:"turbo-stream"})),previous);
  console.log(mean(checks.map(c=>c.mae)),Math.max(...checks.map(c=>c.max)),
    mean(checks.slice(1).map(c=>c.temporal.mae)));
}
