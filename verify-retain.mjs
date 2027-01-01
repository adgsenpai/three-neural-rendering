import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { estimate } from "./tile-count.mjs";
import { eligible, retainAccumulator } from "./retain.js";
import { gemmCode } from "./hot.js";
assert(!eligible(32, 1024));
for (const flag of [8192, 16384, 32768]) assert(!eligible(1024, flag));
assert(eligible(128, 1024));
assert.throws(() => retainAccumulator(""), /Unexpected/);
let cases = 0;
for (const output of ["half", "e4", "dual"])
  for (const residual of ["e4", "half"])
    for (const batched of [true, false]) {
      const original = gemmCode({ output, residual, batched });
      const s = retainAccumulator(original);
      const loop = s.indexOf("for (var k_base");
      const init = s.indexOf("var accum=subgroupMatrixLoad");
      const store = s.indexOf("subgroupMatrixStore(&resultTile");
      assert(
        init > 0 &&
          init < loop &&
          loop < s.indexOf("accum=subgroupMatrixMultiplyAccumulate") &&
          store > loop,
      );
      const part = s.slice(loop, store);
      assert.equal(part.match(/workgroupBarrier\(\)/g).length, 2);
      assert(!/priorTile|resultTile|partition_width/.test(part));
      const depth = (t) =>
        [...t].reduce((n, c) => n + (c === "{" ? 1 : c === "}" ? -1 : 0), 0);
      assert.equal(depth(part), 0);
      assert.equal(depth(s), 0);
      assert.equal(
        s.slice(s.lastIndexOf("for (var local_row")),
        original.slice(original.lastIndexOf("for (var local_row")),
      );
      const stride = output === "half" ? 2 : 4;
      const lanes = new Set();
      for (let l = 0; l < 128; l++)
        for (let j = 0; j < 8; j++) {
          const row =
            Math.floor(l / (32 / stride)) * (8 / stride) +
            Math.floor(j / stride);
          const col = (l % (32 / stride)) * stride + (j % stride);
          lanes.add(row * 32 + col);
        }
      assert.equal(lanes.size, 1024);
      assert.equal(Math.max(...lanes), 1023);
      cases++;
    }
const counts = [
  [320, 320],
  [512, 320],
  [1280, 720],
].map(([w, h]) => estimate(w, h));
if (process.argv.includes("--json"))
  console.log(JSON.stringify(counts, null, 2));
else {
  assert.deepEqual(counts, JSON.parse(readFileSync("results/tile-count.json")));
  console.log(
    cases,
    "shader generation checks passed across three graph schedules",
  );
}
