import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { windowCode } from "./turbo.js";

// Both layouts must visit the same 4096 scores, leaving row padding untouched.
for (const pitch of [64, 72]) {
  const indices = new Set();
  for (let lane = 0; lane < 128; lane++) {
    for (let col = lane % 2; col < 64; col += 2) {
      const index = (lane >> 1) * pitch + col;
      assert.ok(index < 64 * pitch);
      indices.add(index);
    }
  }
  assert.equal(indices.size, 4096);
  for (const shift of [0, 4]) {
    const code = windowCode({width:640, height:384, channels:32, sx:shift, sy:shift, pad:pitch === 72});
    assert.ok(code.includes(`s:array<f16,${64*pitch}>`));
    assert.ok(code.includes(`(lane/2u)*${pitch}u+lane%2u`));
    assert.ok(code.includes(`subgroupMatrixLoad<L>(&s,warp*${16*pitch}u+i*16u,false,${pitch}u)`));
    for (let j = 0; j < 64; j += 16)
      assert.ok(code.includes(`subgroupMatrixStore(&s,warp*${16*pitch}u+${j}u,c,false,${pitch}u)`));
  }
}
// The split and padded experiments share the same timing and image protocol.
execFileSync(process.execPath, ["verify-split.mjs", "pad"], {stdio:"inherit"});
