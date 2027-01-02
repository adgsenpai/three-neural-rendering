import assert from "node:assert/strict";

function quantile(values, p) {
  const a = [...values].sort((x,y)=>x-y);
  const i = (a.length-1)*p, lo = Math.floor(i);
  return a[lo] + (i-lo)*(a[Math.ceil(i)]-a[lo]);
}

// One vote per scene/block pair. Negative deltas favor the second mode.
export function analyze(d, reverse, frames, size = [640,384],
    modes = ["turbo-fused32-padall-stream", "turbo-fused32-padall-pitch-stream"]) {
  assert.deepEqual(d.modes, modes);
  assert.deepEqual([d.width,d.height],size);
  assert.deepEqual(d.info.full,size);
  const ids = reverse ? [3,2,1,0] : [0,1,2,3];
  const zero = {mae:0, max:0, changed:0};
  const checks = [], poses = [];
  for (const id of ids) {
    for (let frame=0; frame<frames; frame++)
      checks.push({id, frame, ref:modes[0], mode:modes[1], ...zero, over8:0, temporal:frame ? zero : null});
    for (let block=0; block<3; block++)
      for (const mode of (block+id)%2 ? [...modes].reverse() : modes)
        for (let i=0; i<frames; i++) poses.push([id,block,mode,i]);
  }
  assert.deepEqual(d.checks,checks);
  assert.deepEqual(d.results.map(r=>[r.id,r.block,r.mode,r.i]),poses);
  const timed = d.results.filter(r=>r.block>0);
  assert.ok(timed.every(r=>Number.isFinite(r.wall) && r.wall>=r.gpu && r.gpu>0));
  return ["wall","gpu"].map(field=>{
    const pooled = modes.map(mode=>{
      const t = timed.filter(r=>r.mode===mode).map(r=>r[field]);
      return [quantile(t,.5),quantile(t,.95),t.filter(v=>v<20).length];
    });
    const pairs = [];
    for (const id of ids) for (const block of [1,2]) {
      const rows = timed.filter(r=>r.id===id && r.block===block);
      const [a,b] = modes.map(m=>quantile(rows.filter(r=>r.mode===m).map(r=>r[field]),.5));
      pairs.push({id, first:rows[0].mode===modes[1], delta:b-a});
    }
    const mean = rows => rows.reduce((s,r)=>s+r.delta,0)/rows.length;
    return {field, pooled, wins:pairs.filter(r=>r.delta<0).length, mean:mean(pairs),
      paddedFirst:mean(pairs.filter(r=>r.first)), paddedLast:mean(pairs.filter(r=>!r.first)),
      scenes:[0,1,2,3].map(id=>mean(pairs.filter(r=>r.id===id))),
      omit:[0,1,2,3].map(id=>mean(pairs.filter(r=>r.id!==id)))};
  });
}
