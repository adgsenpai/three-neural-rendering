import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { inputDiff } from "./input-diff.js";

const zero = new Uint16Array(8);
const sample = Uint16Array.of(0x3c00,0xbc00,0x4000,0x7c00,0x8000,0,0,0);
assert.deepEqual(inputDiff(zero,sample,2),{changed:2,pixels:1,max:1,mae:0.5});
assert.deepEqual(inputDiff(zero,sample,3),{changed:3,pixels:1,max:2,mae:4/6});
assert.throws(()=>inputDiff(zero,sample.slice(4),2));
sample[0]=0x7c00;
assert.throws(()=>inputDiff(zero,sample,2));

const load = name => JSON.parse(readFileSync(`results/${name}-512.json`));
const d = load("inputs"), previous = load("boxes");
assert.deepEqual(d.info.full,[512,320]);
assert.deepEqual(d.modes,previous.modes);
assert.deepEqual(d.checks.map(({inputs,...rest})=>rest),previous.checks);
for (const key of ["rgb","velocity"]) {
  const rows = d.checks.map(c=>c.inputs[key]);
  for (const r of rows) {
    assert.ok(r.pixels>0 && r.pixels<=r.changed && r.changed<=r.pixels*(key==="rgb"?3:2));
    assert.ok(r.mae>0 && r.mae<=r.max && Number.isFinite(r.max));
  }
  console.log(key,rows.reduce((s,r)=>s+r.pixels,0),Math.max(...rows.map(r=>r.max)),
    rows.reduce((s,r)=>s+r.mae,0)/rows.length);
}
assert.equal(d.results.length,120);
for (const mode of d.modes) {
  const rows = d.results.filter(f=>f.mode===mode && f.block>0);
  for (const b of [1,2]) assert.deepEqual(rows.filter(f=>f.block===b).map(f=>f.i),
    Array.from({length:20},(_,i)=>i));
  assert.ok(rows.every(f=>f.id===2 && f.wall>=f.gpu && f.gpu>0));
  const t = rows.map(f=>f.wall).sort((a,b)=>a-b);
  console.log(mode,(t[19]+t[20])/2,t[37]*0.95+t[38]*0.05,t.filter(x=>x<20).length);
}
