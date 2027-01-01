import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = name => JSON.parse(readFileSync(`results/${name}-512.json`));
const {width, height, frames, modes, pulse, runs} = read("reset");
const prior = read("pulse");
assert.deepEqual([width, height, frames, pulse], [512, 320, 20, 2]);
assert.deepEqual(modes, prior.modes);
assert.deepEqual(runs.map(r => r.name), ["baseline", "restored", "velocityOnly", "cleanReset", "velocityReset"]);
const [, control, motion, clean, reset] = runs;
const start = pulse + 1;
for (const r of runs) {
  assert.equal(r.resetAt, r === clean || r === reset ? start : undefined);
  assert.equal(r.wall.length, frames);
  assert.ok(r.wall.every(ms => Number.isFinite(ms) && ms > 0));
  assert.equal(r.errors.length, r === runs[0] ? 0 : frames);
  const t = [...r.wall].sort((a,b) => a-b);
  console.log(r.name, (t[9]+t[10])/2, t[18]*0.95+t[19]*0.05, t.filter(ms => ms < 20).length);
}
for (const r of [control, motion])
  assert.deepEqual(r.errors, prior.runs.find(p => p.name === r.name).errors);
assert.deepEqual(clean.errors.slice(0,start), control.errors.slice(0,start));
assert.deepEqual(reset.errors.slice(0,start), motion.errors.slice(0,start));
assert.equal(reset.vsCleanReset.length, frames);
assert.deepEqual(reset.vsCleanReset.slice(0,start), motion.errors.slice(0,start));
const rgb = ({mae,max,changed}) => ({mae,max,changed});
for (let i = start; i < frames; i++) {
  const paired = reset.vsCleanReset[i];
  assert.equal(paired.i, i);
  assert.deepEqual(rgb(paired), rgb(control.errors[i]));
  // At recovery the residual returns to zero, so its change equals the pulse magnitude.
  assert.deepEqual(paired.temporal, rgb(i === start ? motion.errors[pulse] : control.errors[i]));
  assert.deepEqual(rgb(reset.errors[i]), rgb(clean.errors[i]));
  if (i > start) assert.deepEqual(reset.errors[i], clean.errors[i]);
  assert.ok(clean.errors[i].mae > 0);
}
for (const r of [motion, clean, reset]) {
  const tail = r.errors.slice(start);
  const mean = f => tail.reduce((s,e) => s + f(e), 0) / tail.length;
  console.log(r.name, mean(e => e.mae), Math.max(...tail.map(e => e.max)), mean(e => e.temporal.mae));
}
