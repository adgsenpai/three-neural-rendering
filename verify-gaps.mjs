import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { renderDurations } from "./render-timing.js";

// Network timestamps occupy the first pair in storage, third in execution.
const ticks = [11,17,1,2,4,7,22,29,37,46].map(v => BigInt(v)*1000000n);
assert.deepEqual(renderDurations(ticks,2,["sceneGpu","inputGpu","outputGpu","presentGpu"]), {
  sceneGpu:1, inputGpu:3, outputGpu:7, presentGpu:9, renderPasses:2, spanGpu:45,
  beforeInput:2, beforeNetwork:4, beforeOutput:5, beforePresent:8
});

const read = name => JSON.parse(readFileSync(`results/${name}-640.json`));
const d = read("gaps"), control = read("passes");
assert.deepEqual(d.modes, control.modes);
assert.deepEqual(d.checks, control.checks);
assert.deepEqual([d.width,d.height,d.results.length],[640,384,192]);
const key = r => [r.id,r.block,r.mode,r.i];
assert.deepEqual(d.results.map(key),control.results.map(key));
const gaps = r => r.beforeInput+r.beforeNetwork+r.beforeOutput+r.beforePresent;
for (const r of d.results) {
  assert.equal(r.renderPasses,2);
  assert.equal(!!r.gpuSample,r.i===7);
  const work = [r.sceneGpu,r.inputGpu,r.gpu,r.outputGpu,r.presentGpu];
  assert.ok(work.every(x => Number.isFinite(x) && x>0));
  assert.ok(Math.abs(work.reduce((s,v)=>s+v,gaps(r))-r.spanGpu)<1e-8);
  assert.ok(r.spanGpu>0 && r.wall>=r.spanGpu);
}
for (const mode of d.modes) {
  const rows = d.results.filter(r => r.mode===mode && r.block);
  assert.equal(rows.length,64);
  console.log(mode);
  for (const field of ["wall","gpu","inputGpu","outputGpu","beforeNetwork","beforeOutput","gaps","spanGpu","outside"]) {
    const t = rows.map(r => field==="gaps" ? gaps(r) : field==="outside" ? r.wall-r.spanGpu : r[field]).sort((a,b)=>a-b);
    console.log(field,(t[31]+t[32])/2,0.15*t[59]+0.85*t[60],t.filter(v=>v<20).length);
  }
}
