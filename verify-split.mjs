import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const variant = process.argv[2] ?? "split";
assert.ok(["split", "pad", "padhalf", "padquarter", "padeighth"].includes(variant));
const d = JSON.parse(readFileSync(`results/${variant}-640.json`));
const control = {
  padeighth: "turbo-fused32-padquarter-stream",
  padquarter: "turbo-fused32-padhalf-stream",
  padhalf: "turbo-fused32-pad-stream"
}[variant] ?? "turbo-fused32-stream";
assert.deepEqual(d.modes, [control, `turbo-fused32-${variant}-stream`]);
assert.deepEqual([d.width,d.height,d.checks.length,d.results.length,d.profiles.length], [640,384,15,150,6]);
const zero = {changed:0, max:0, mae:0};
d.checks.forEach((c, frame) => {
  assert.deepEqual(c, {id:2, mode:d.modes[1], ref:d.modes[0], frame, ...zero, over8:0,
    temporal:frame ? zero : null});
});
const sorted = a => [...a].sort((x,y) => x-y);
for (let b = 0; b < 5; b++) {
  const rows = d.results.filter(r => r.block === b);
  const order = b % 2 ? [...d.modes].reverse() : d.modes;
  assert.deepEqual(rows.map(r => [r.mode,r.i]), order.flatMap(m => Array.from({length:15}, (_,i) => [m,i])));
}
for (const mode of d.modes) {
  const timed = d.results.filter(r => r.mode === mode && r.block > 0);
  assert.ok(timed.every(r => r.id === 2 && Number.isFinite(r.wall) && r.wall >= r.gpu && r.gpu > 0));
  for (const field of ["wall", "gpu"]) {
    const t = sorted(timed.map(r => r[field]));
    console.log(mode, field, (t[29]+t[30])/2, t[56]*0.95+t[57]*0.05, t.filter(v => v < 20).length);
  }
  const profiles = d.profiles.filter(r => r.mode === mode);
  assert.equal(profiles.length, 3);
  for (const [key,count] of [["K128 N32 b1 dual skip",10], ["window_attend",62], ["w 640x384 c32",2], ["w 320x192 c32",8], ["w 160x96 c64",8], ["w 80x48 c128",12]]) {
    const samples = profiles.map(({sum}) => {
      const [ms,n] = sum[key];
      assert.equal(n,count);
      assert.ok(Number.isFinite(ms) && ms > 0);
      return ms;
    });
    console.log(mode, key, sorted(samples)[1]);
  }
}
