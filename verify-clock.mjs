import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = name => JSON.parse(readFileSync(`results/${name}-640.json`));
const d = read("clock"), prior = read("padeighth");
assert.deepEqual(d.modes, prior.modes);
assert.deepEqual([d.width,d.height,d.results.length], [640,384,144]);
assert.deepEqual(d.checks, prior.checks.slice(0,8));
for (let b = 0; b < 9; b++) {
  const rows = d.results.filter(r => r.block === b);
  const order = b % 2 ? [...d.modes].reverse() : d.modes;
  assert.deepEqual(rows.map(r => [r.mode,r.i]), order.flatMap(m => Array.from({length:8}, (_,i) => [m,i])));
  for (const r of rows) {
    assert.ok(r.id === 2 && Number.isFinite(r.wall) && r.wall >= r.gpu && r.gpu > 0);
    assert.equal(!!r.gpuSample, r.i === 7);
    if (!r.gpuSample) continue;
    const {celsius,graphicsMHz,memoryMHz,watts,swThermal,hwThermal,powerCap} = r.gpuSample;
    assert.ok([celsius,graphicsMHz,memoryMHz,watts].every(v => Number.isFinite(v) && v > 0));
    assert.ok([swThermal,hwThermal,powerCap].every(v => typeof v === "boolean"));
  }
}
const timed = d.results.filter(r => r.block > 0);
const samples = timed.filter(r => r.gpuSample).map(r => r.gpuSample);
for (const key of ["celsius","graphicsMHz","memoryMHz","watts"]) {
  const values = samples.map(s => s[key]);
  console.log(key, Math.min(...values), Math.max(...values));
}
for (const key of ["swThermal","hwThermal","powerCap"])
  console.log(key, samples.filter(s => s[key]).length, "of", samples.length);
for (const mode of d.modes) for (const field of ["wall","gpu"]) {
  const t = timed.filter(r => r.mode === mode).map(r => r[field]).sort((a,b) => a-b);
  console.log(mode, field, (t[31]+t[32])/2, t[59]*0.15+t[60]*0.85, t.filter(v => v < 20).length);
}
