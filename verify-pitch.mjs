import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { analyze } from "./pitch-analysis.mjs";
import { sceneOrder } from "./scene-order.js";

const large = process.argv[2] === "--reverse768";
const reverse = large || process.argv[2] === "--reverse";
const path = reverse ? process.argv[3] : "results/pitch-640.json";
const d = JSON.parse(readFileSync(path));
const stats = analyze(d, reverse, reverse ? 16 : 8, large ? [768,448] : [640,384]);
for (const row of stats) console.log(JSON.stringify(row));
assert.equal(d.profiles.length,6);
const sorted = a => [...a].sort((x,y)=>x-y);
for (const mode of d.modes) {
  const samples = d.profiles.filter(r=>r.mode===mode).map(({sum})=>{
    const [ms,n] = sum["K128 N32 b1 dual skip"];
    assert.equal(n,10);
    assert.ok(Number.isFinite(ms) && ms>0);
    return ms;
  });
  assert.equal(samples.length,3);
  console.log(mode,"fused pairs",samples,"median",sorted(samples)[1]);
}

if (!reverse) {
  assert.deepEqual(sceneOrder(1,2,true),[2,1]);
  assert.deepEqual(sceneOrder(0,4,false),[0,1,2,3]);
  const [wall,gpu] = stats;
  assert.deepEqual([wall.wins,gpu.wins],[5,6]);
  assert.ok(Math.abs(wall.mean + 0.675)<1e-6);
  assert.ok(Math.abs(wall.omit[3] + 1/6)<1e-6);

  // Synthetic order fixture only. Reordering old rows cannot measure clock drift.
  const fixture = { ...d, checks:[], results:[] };
  for (const id of sceneOrder(0,4,true)) {
    const checks = d.checks.filter(r=>r.id===id);
    for (let frame=0; frame<16; frame++)
      fixture.checks.push({...checks[Math.min(frame,7)],frame});
    const rows = d.results.filter(r=>r.id===id);
    for (let start=0; start<rows.length; start+=8)
      for (let i=0; i<16; i++) fixture.results.push({...rows[start+i%8],i});
  }
  assert.throws(()=>analyze(d,true,8));
  assert.deepEqual(analyze(fixture,true,16).map(r=>r.scenes),stats.map(r=>r.scenes));
  fixture.results[1].i = 0;
  assert.throws(()=>analyze(fixture,true,16));
}
