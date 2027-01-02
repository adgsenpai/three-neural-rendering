import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { joinInput } from "./join-input.js";

const events = [], node = {};
const encoder = {finish: () => "buffer"};
const gpu = {
  finishCompute: () => events.push("separate"),
  get: () => ({passEncoderGPU:{end:()=>events.push("end")}, cmdEncoderGPU:encoder}),
  device: {queue:{submit: buffers => events.push(...buffers)}}
};
const backend = {network:{validated:true, recorder:{encode: e => {
  assert.equal(e,encoder);
  events.push("network");
}}}, run: () => events.push("run")};
const join = joinInput({backend:gpu},{frame:{kernels:{inputFeatures:[{node}]}}},backend);
join.set(true);
gpu.finishCompute({});
gpu.finishCompute(node);
assert.throws(()=>join.set(false), /pending/);
await backend.run();
assert.equal(join.count,1);
join.set(false);
gpu.finishCompute(node);
await backend.run();
assert.deepEqual(events,["separate","end","network","buffer","separate","run"]);

const read = name => JSON.parse(readFileSync(`results/${name}-640.json`));
const d = read("join"), prior = read("gaps");
assert.deepEqual(d.modes, [prior.modes[1],"turbo-fused32-padall-join-stream"]);
assert.deepEqual([d.width,d.height,d.results.length],[640,384,192]);
assert.deepEqual(d.checks, prior.checks.map(c => ({...c,ref:d.modes[0],mode:d.modes[1]})));
for (const [i,r] of d.results.entries()) {
  const p = prior.results[i], index = prior.modes.indexOf(p.mode);
  assert.deepEqual([r.id,r.block,r.i,r.mode,r.joined],[p.id,p.block,p.i,d.modes[index],index]);
  const span = r.sceneGpu+r.beforeInput+r.inputGpu+r.beforeNetwork+r.gpu+
    r.beforeOutput+r.outputGpu+r.beforePresent+r.presentGpu;
  assert.ok(Math.abs(span-r.spanGpu)<1e-8 && r.wall>=span && r.gpu>0);
}
for (const mode of d.modes) {
  const rows = d.results.filter(r=>r.mode===mode && r.block);
  assert.equal(rows.length,64);
  for (const field of ["wall","gpu","beforeInput","beforeNetwork","spanGpu"]) {
    const t = rows.map(r=>r[field]).sort((a,b)=>a-b);
    console.log(mode,field,(t[31]+t[32])/2,0.15*t[59]+0.85*t[60],t.filter(v=>v<20).length);
  }
}
