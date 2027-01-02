import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { streamFrames } from "./stream-frames.js";

const events = [];
let count = 0;
const backend = {
  run: async () => events.push("reference"),
  network: {
    validated: true,
    recorder: { encode: () => events.push("record") },
    device: {
      createCommandEncoder: () => ({ finish: () => ++count }),
      queue: { submit: ([buffer]) => events.push(buffer) }
    }
  }
};
const stream = streamFrames(backend);
assert.throws(stream.prepare);
await backend.run();
stream(true);
stream.prepare();
assert.throws(stream.prepare);
assert.throws(() => stream(false));
await assert.rejects(backend.run({ until: 1 }));
events.push("scene", "input");
await backend.run();
stream.assertConsumed();
await backend.run();
await backend.run({ until: 1 });
assert.deepEqual(events, ["reference","record","scene","input",1,"record",2,"reference"]);

const read = name => JSON.parse(readFileSync(`results/${name}-640.json`));
const d = read("early"), prior = read("join");
assert.deepEqual(d.modes, [prior.modes[0],"turbo-fused32-padall-early-stream"]);
assert.deepEqual([d.width,d.height,d.results.length],[640,384,192]);
assert.deepEqual(d.checks, prior.checks.map(c => ({...c,ref:d.modes[0],mode:d.modes[1]})));
for (const [i,r] of d.results.entries()) {
  const p = prior.results[i], index = prior.modes.indexOf(p.mode);
  assert.deepEqual([r.id,r.block,r.i,r.mode,r.prepared],[p.id,p.block,p.i,d.modes[index],index]);
  for (const gap of [r.beforeInput,r.beforeNetwork,r.beforeOutput,r.beforePresent]) assert.ok(gap >= 0);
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
