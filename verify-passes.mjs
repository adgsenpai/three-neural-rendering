import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { renderDurations, timeRenderPasses } from "./render-timing.js";

assert.deepEqual(renderDurations([0n,0n,1n,1001n,2001n,4001n],2,["sceneGpu","presentGpu"]),
  {sceneGpu:0.001,presentGpu:0.002,renderPasses:2});
assert.throws(() => renderDurations([3n,1n],0,["sceneGpu"]));
const device = Object.create({createCommandEncoder() {}});
const pass = Object.create({present() {}, render() { throw Error("abort"); }});
await assert.rejects(timeRenderPasses(device,pass,null,0,4), /abort/);
assert.ok(!Object.hasOwn(device,"createCommandEncoder") && !Object.hasOwn(pass,"present"));

const d = JSON.parse(readFileSync("results/passes-640.json"));
assert.deepEqual(d.modes, ["turbo-fused32-stream","turbo-fused32-padall-stream"]);
assert.deepEqual([d.width,d.height,d.results.length,d.checks.length],[640,384,192,32]);
const zero = {mae:0,max:0,changed:0};
for (let id = 0; id < 4; id++) {
  for (let frame = 0; frame < 8; frame++)
    assert.deepEqual(d.checks[id*8+frame], {id,frame,mode:d.modes[1],ref:d.modes[0],
      ...zero,over8:0,temporal:frame ? zero : null});
  for (let b = 0; b < 3; b++) {
    const order = (id+b)%2 ? [...d.modes].reverse() : d.modes;
    const rows = d.results.filter(r => r.id===id && r.block===b);
    assert.deepEqual(rows.map(r => [r.mode,r.i]), order.flatMap(m => Array.from({length:8},(_,i)=>[m,i])));
    for (const r of rows) {
      assert.equal(r.renderPasses,2);
      assert.ok([r.gpu,r.sceneGpu,r.presentGpu,r.wall].every(x => Number.isFinite(x) && x>0));
      assert.ok(r.wall >= r.gpu+r.sceneGpu+r.presentGpu);
      assert.equal(!!r.gpuSample,r.i===7);
    }
  }
}
for (const mode of d.modes) for (const scene of [0,1,2,3,"all"]) {
  const rows = d.results.filter(r => r.mode===mode && r.block && (scene==="all" || scene===r.id));
  const q = (f,p=0.5) => {
    const a = rows.map(f).sort((a,b)=>a-b), x = p*(a.length-1), i = Math.floor(x);
    return +(a[i]+(a[i+1]-a[i])*(x-i)).toFixed(5);
  };
  console.log(mode,scene,q(r=>r.wall),q(r=>r.wall,.95),q(r=>r.gpu),q(r=>r.gpu,.95),
    q(r=>r.sceneGpu),q(r=>r.presentGpu),q(r=>r.wall-r.gpu-r.sceneGpu-r.presentGpu),
    rows.filter(r=>r.wall<20).length,rows.filter(r=>r.gpu<20).length);
}
