import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

function quantile(values, p = 0.5) {
  const a = [...values].sort((x,y) => x-y);
  const x = (a.length-1)*p, i = Math.floor(x);
  return a[i]+(x-i)*(a[Math.ceil(x)]-a[i]);
}
const poses = Array.from({length:15}, (_,i)=>i);
for (const [width,height] of [[512,320],[640,384]]) {
  const d = JSON.parse(readFileSync(`results/stream-fusion-${width}.json`));
  assert.deepEqual(d.info.full,[width,height]);
  assert.deepEqual(d.modes,["turbo-stream","turbo-fused32-stream"]);
  assert.equal(d.results.length,360);
  assert.equal(d.checks.length,60);
  for (let id=0;id<4;id++) {
    for (let block=0;block<3;block++) {
      const order = (id+block)%2 ? [...d.modes].reverse() : d.modes;
      const frames = d.results.filter(f=>f.id===id && f.block===block);
      assert.deepEqual(frames.map(f=>[f.mode,f.i]),order.flatMap(m=>poses.map(i=>[m,i])));
      assert.ok(frames.every(f=>f.gpu===null && Number.isFinite(f.wall) && f.wall>0));
    }
    const checks = d.checks.filter(c=>c.id===id);
    assert.deepEqual(checks.map(c=>c.frame),poses);
    for (const c of checks) {
      assert.equal(c.ref,d.modes[0]);
      assert.equal(c.mode,d.modes[1]);
      assert.deepEqual([c.max,c.mae,c.changed,c.over8],[0,0,0,0]);
      assert.deepEqual(c.temporal,c.frame ? {mae:0,max:0,changed:0} : null);
    }
  }
  for (const mode of d.modes) {
    // Block zero reads back every pose and is reserved for equality checks.
    const rows = d.results.filter(f=>f.mode===mode && f.block>0);
    const times = rows.map(f=>f.wall);
    const scenes = [0,1,2,3].map(id=>{
      const t = rows.filter(f=>f.id===id).map(f=>f.wall);
      return [quantile(t),t.filter(x=>x<20).length];
    });
    console.log(width,mode,quantile(times),quantile(times,.95),Math.max(...times),
      times.filter(x=>x<20).length,scenes);
  }
}
