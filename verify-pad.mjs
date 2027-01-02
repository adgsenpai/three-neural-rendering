import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { padWindow, windowCode } from "./turbo.js";

// All layouts must visit the same 4096 scores, leaving row padding untouched.
for (const pitch of [64, 72, 80]) {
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
    const code = windowCode({width:640, height:384, channels:32, sx:shift, sy:shift, pad:pitch !== 64, wideScores:pitch === 80});
    assert.ok(code.includes(`s:array<f16,${64*pitch}>`));
    assert.ok(code.includes(`(lane/2u)*${pitch}u+lane%2u`));
    assert.ok(code.includes(`subgroupMatrixLoad<L>(&s,warp*${16*pitch}u+i*16u,false,${pitch}u)`));
    for (let j = 0; j < 64; j += 16)
      assert.ok(code.includes(`subgroupMatrixStore(&s,warp*${16*pitch}u+${j}u,c,false,${pitch}u)`));
  }
}
// Toggle each resolution independently and reject wrong channel counts.
for (const [fullWidth, fullHeight] of [[768,448], [640,384], [512,320]]) {
  const geometry = { fullWidth, fullHeight };
  for (const quarter of [false, true]) for (const eighth of [false, true]) {
    const check = (w,h,c) => padWindow(geometry, w,h,c,true,true,quarter,eighth);
    assert.equal(check(fullWidth/4,fullHeight/4,64), quarter);
    assert.equal(check(fullWidth/4,fullHeight/4,32), false);
    assert.equal(check(fullWidth/4,fullHeight/2,64), false);
    assert.equal(check(fullWidth/8,fullHeight/8,128), eighth);
    assert.equal(check(fullWidth/8,fullHeight/4,128), false);
    assert.equal(check(fullWidth/4,fullHeight/8,128), false);
    assert.equal(check(fullWidth/8,fullHeight/8,64), false);
    assert.equal(check(fullWidth/16,fullHeight/16,256), false);
    assert.equal(check(fullWidth/2,fullHeight/2,32), true);
    assert.equal(check(fullWidth,fullHeight,32), true);
  }
  for (const full of [false,true]) for (const half of [false,true]) {
    const check = (w,h,c) => padWindow(geometry, w,h,c,full,half);
    assert.equal(check(fullWidth,fullHeight,32), full);
    assert.equal(check(fullWidth/2,fullHeight/2,32), half);
    assert.equal(check(fullWidth/2,fullHeight/2,64), false);
    assert.equal(check(fullWidth/2,fullHeight,32), false);
    assert.equal(check(fullWidth/4,fullHeight/4,32), false);
  }
}
for (const variant of ["pad", "padhalf", "padquarter", "padeighth"])
  execFileSync(process.execPath, ["verify-split.mjs", variant], {stdio:"inherit"});
