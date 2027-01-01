import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { setup } from "./scenes.js";

const { scene, pose, boxInstancing } = setup();
pose(2, 0.25);
const group = scene.children.filter(o => o.isGroup)[2];
const original = group.children.slice();
const toggle = boxInstancing();
toggle(true);
const batches = group.children.filter(o => o.visible);
assert.equal(batches.length, 2);
for (const batch of batches) {
  const boxes = original.filter(o => o.material.color.equals(batch.material.color));
  assert.equal(batch.count, 32);
  assert.equal(boxes.length, batch.count);
  boxes.forEach((o,i) => {
    assert.deepEqual(batch.instanceMatrix.array.slice(16*i,16*i+16), new Float32Array(o.matrix.elements));
    assert.equal(o.material.roughness,batch.material.roughness);
    assert.deepEqual(o.geometry.parameters,batch.geometry.parameters);
  });
}
toggle(false);
assert.ok(original.every(o=>o.visible) && batches.every(o=>!o.visible));

const d = JSON.parse(readFileSync("results/boxes-512.json"));
assert.deepEqual(d.info.full,[512,320]);
assert.deepEqual(d.modes,["turbo-fused32-stream","turbo-fused32-boxes-stream"]);
const poses = Array.from({length:20},(_,i)=>i);
assert.equal(d.results.length,360);
for (let b=0; b<9; b++) {
  const order = b%2 ? [...d.modes].reverse() : d.modes;
  const rows = d.results.filter(f=>f.block===b);
  assert.deepEqual(rows.map(f=>[f.id,f.mode,f.i]),order.flatMap(m=>poses.map(i=>[2,m,i])));
  for (const f of rows) {
    assert.equal(f.draws,f.mode===d.modes[0]?65:3);
    assert.ok(f.gpu>0 && f.gpu<=f.wall && Math.abs(f.wall-f.render-f.wait)<0.002);
  }
}
function q(a,p=0.5) {
  a.sort((x,y)=>x-y);
  const x=(a.length-1)*p, i=Math.floor(x);
  return +(a[i]+(x-i)*(a[Math.ceil(x)]-a[i])).toFixed(4);
}
for (const mode of d.modes) {
  const r = d.results.filter(f=>f.mode===mode && f.block>0);
  console.log(mode,{median:q(r.map(f=>f.wall)),p95:q(r.map(f=>f.wall),.95),
    gpu:q(r.map(f=>f.gpu)),render:q(r.map(f=>f.render)),remainder:q(r.map(f=>f.wall-f.gpu)),
    hits:r.filter(f=>f.wall<20).length,
    blocks:Array.from({length:8},(_,i)=>q(r.filter(f=>f.block===i+1).map(f=>f.wall)))});
}
assert.deepEqual(d.checks.map(c=>c.frame),poses);
assert.equal(d.checks[0].temporal,null);
assert.ok(d.checks.every(c=>c.id===2 && c.ref===d.modes[0] && c.mode===d.modes[1]));
for (const rows of [d.checks,d.checks.slice(1).map(c=>c.temporal)]) {
  assert.ok(rows.every(c=>c.mae>=0 && c.mae<=c.max));
  console.log(rows.length,rows.reduce((s,c)=>s+c.mae,0)/rows.length,Math.max(...rows.map(c=>c.max)));
}
