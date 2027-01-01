import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { gemmCode, tunedOptions, windowCode } from "./turbo.js";

// Matrix and scalar addressing must agree, including partition offsets.
// Use a reduction that spans several staging loads in each partition.
const projection = {
  K: 1024, N: 128, R: 16, C: 64, r: 1, c: 2, rows: 80,
  inCh: 1024, outCh: 128, batches: 1, partition: 256,
  residual: "e4", output: "dual", padGemm: true, maxChunk: tunedOptions.maxChunk,
};
const code = gemmCode(projection);
for (const part of [
  "base+=64u", "a:array<f16,4608>", "t:array<f16,4608>",
  "part*1152u+(rb+0u)*72u+k,false,72u", "p+q*1152u",
  "part*1152u+(rb+0u)*72u+cb+0u,s00,false,72u",
]) assert.ok(code.includes(part), part);
const atLimit = gemmCode({ ...projection, maxChunk: 128, C: 128 });
assert.match(atLimit, /a:array<f16,8192>/);
assert.match(atLimit, /t:array<f16,8192>/);

for (const shift of [0, 4]) {
  const wgsl = windowCode({ width: 80, height: 48, channels: 128, sx: shift, sy: shift, pad: true, padQkv: true });
  assert.match(wgsl, /tiled\(token\)\*40u/);
  assert.match(wgsl, /token\*40u\+first/);
  assert.match(wgsl, /s:array<f16,4608>/);
  assert.equal(wgsl.match(/array<f16,2560>/g).length, 3);
  const transfers = wgsl.split("\n").flatMap(line => line.split(";"))
    .filter(op => /subgroupMatrix(?:Load|Store).*\(&[qkv],/.test(op));
  assert.equal(transfers.length, 14);
  for (const op of transfers) assert.match(op, /,40u\)/);
}

const zero = { mae: 0, max: 0, changed: 0 };
const modes = names => names.map(name => `turbo-fused32-${name}-stream`);
const series = [
  { file: "tuned-512", size: [512, 320] },
  { file: "tuned-640", size: [640, 384] },
  { file: "replicate-640", size: [640, 384], reverse: true },
  { file: "eighth-tuned-640", size: [640, 384], short: true },
  { file: "layout-640", size: [640, 384], ablation: true },
];
for (const { file, size, ablation, reverse, short } of series) {
  const data = JSON.parse(readFileSync(`results/${file}.json`));
  const names = ablation ? ["padquarter", "padall", "padqkv", "fusionpitch", "pfull", "retile", "tuned"] : ["padquarter", "tuned"];
  if (short) names[0] = "padeighth";
  const order = modes(names);
  if (reverse) order.reverse();
  const scenes = ablation ? [2] : [0, 1, 2, 3];
  const blocks = ablation ? names.length + 1 : short ? 9 : 5;
  const frames = ablation ? 12 : short ? 10 : 20;
  const poses = Array.from({ length: frames }, (_, i) => i);
  assert.deepEqual([data.width, data.height], size);
  assert.deepEqual(data.info.full, size);
  assert.deepEqual(data.modes, order);
  assert.deepEqual(data.repeats, { frames: ablation || short ? 0 : 320, odd: [] });
  assert.equal(data.results.length, scenes.length * blocks * order.length * frames);
  assert.equal(data.checks.length, scenes.length * frames * order.length * (order.length - 1) / 2);
  for (const id of scenes) {
    for (let block = 0; block < blocks; block++) {
      const offset = (id + block) % order.length;
      const sequence = ablation ? [...order.slice(offset), ...order.slice(0, offset)]
        : offset ? [...order].reverse() : order;
      const rows = data.results.filter(row => row.id === id && row.block === block);
      assert.deepEqual(rows.map(row => [row.mode, row.i]), sequence.flatMap(m => poses.map(i => [m, i])));
      for (const row of rows) {
        assert.ok(Number.isFinite(row.wall) && row.gpu > 0 && row.gpu <= row.wall);
        assert.ok(Math.abs(row.render + row.wait - row.wall) < 0.002);
      }
    }
    for (const [index, mode] of order.entries()) for (const ref of order.slice(0, index)) {
      const pairs = data.checks.filter(r => r.id === id && r.mode === mode && r.ref === ref);
      assert.deepEqual(pairs, poses.map(frame => ({ id, mode, ref, frame, ...zero, over8: 0,
        temporal: frame === 0 ? null : zero })));
    }
  }
  for (const mode of order) {
    const profiles = data.profiles.filter(p => p.mode === mode);
    assert.equal(profiles.length, 3);
    for (const { sum } of profiles) {
      for (const [key, count] of [["window_attend", 62], ["gemm_fp8", 358], ["K128 N32 b1 dual skip", 10]]) {
        assert.equal(sum[key][1], count);
        assert.ok(sum[key][0] > 0 && Number.isFinite(sum[key][0]));
      }
    }
    const rows = data.results.filter(row => row.mode === mode && row.block > 0);
    const wall = rows.map(row => row.wall).sort((a, b) => a - b);
    const mid = wall.length / 2;
    console.log(file, mode, "median", ((wall[mid - 1] + wall[mid]) / 2).toFixed(2),
      "under 20 ms", wall.filter(ms => ms < 20).length, "/", wall.length);
  }
}


// Capture-only arithmetic comparison. Do not mix these frames into timings.
const reference = JSON.parse(readFileSync("results/tuned-reference-640.json"));
assert.deepEqual(reference.modes, ["0", ...modes(["tuned"])]);
assert.deepEqual([reference.width, reference.height, reference.checks.length], [640, 384, 80]);
for (const [i, check] of reference.checks.entries()) {
  assert.deepEqual([check.ref, check.mode], reference.modes);
  assert.deepEqual([check.id, check.frame], [Math.floor(i / 20), i % 20]);
  if (!check.frame) assert.equal(check.temporal, null);
  for (const metric of check.frame ? [check, check.temporal] : [check]) {
    assert.ok(metric.mae >= 0 && metric.mae <= metric.max);
    assert.ok(metric.changed > 0 && metric.changed <= 640 * 384 * 3);
  }
}
