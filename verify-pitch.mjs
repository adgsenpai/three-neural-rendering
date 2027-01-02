import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const d = JSON.parse(readFileSync("results/pitch-640.json"));
const modes = ["turbo-fused32-padall-stream", "turbo-fused32-padall-pitch-stream"];
assert.deepEqual(d.modes, modes);
assert.deepEqual([d.width,d.height,d.results.length,d.profiles.length], [640,384,192,6]);
const zero = {mae:0, max:0, changed:0};
const checks = [], poses = [];
for (let id=0; id<4; id++) {
  for (let frame=0; frame<8; frame++)
    checks.push({id, frame, ref:modes[0], mode:modes[1], ...zero, over8:0, temporal:frame ? zero : null});
  for (let block=0; block<3; block++)
    for (const mode of (block+id)%2 ? [...modes].reverse() : modes)
      for (let i=0; i<8; i++) poses.push([id,block,mode,i]);
}
assert.deepEqual(d.checks,checks);
assert.deepEqual(d.results.map(r=>[r.id,r.block,r.mode,r.i]),poses);
const sorted = a => [...a].sort((a,b)=>a-b);
for (const mode of modes) {
  const timed = d.results.filter(r=>r.mode===mode && r.block>0);
  assert.ok(timed.every(r=>Number.isFinite(r.wall) && r.wall>=r.gpu && r.gpu>0));
  for (const field of ["wall","gpu"]) {
    const t = sorted(timed.map(r=>r[field]));
    console.log(mode,field,(t[31]+t[32])/2,0.15*t[59]+0.85*t[60],t.filter(v=>v<20).length);
  }
  const samples = d.profiles.filter(r=>r.mode===mode).map(({sum})=>{
    const [ms,n] = sum["K128 N32 b1 dual skip"];
    assert.equal(n,10);
    assert.ok(Number.isFinite(ms) && ms>0);
    return ms;
  });
  assert.equal(samples.length,3);
  console.log(mode,"fused pairs",samples,"median",sorted(samples)[1]);
}
for (const field of ["wall","gpu"]) {
  const deltas = [];
  for (let id=0; id<4; id++) for (const block of [1,2]) {
    const [base,candidate] = modes.map(mode=>{
      const t = sorted(d.results.filter(r=>r.mode===mode && r.id===id && r.block===block).map(r=>r[field]));
      return (t[3]+t[4])/2;
    });
    deltas.push(candidate-base);
  }
  console.log(field,"paired median changes (ms)",deltas.map(x=>x.toFixed(3)));
}
