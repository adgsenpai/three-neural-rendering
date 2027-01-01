// Frame-budget sensitivity using paired wall and network samples from speed.js.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const mean = xs => xs.reduce((a,b) => a+b, 0) / xs.length;
const median = xs => {
  const a = [...xs].sort((a,b) => a-b);
  return (a[(a.length-1)>>1] + a[a.length>>1]) / 2;
};
const budget = 20;
const count = (xs, reduction = 0) =>
  xs.filter(f => f.wall - f.gpu * reduction < budget).length;

function analyze(width, n) {
  const data = JSON.parse(readFileSync(`results/speed-round1-${width}.json`));
  assert.deepEqual(data.info.full, [width,320]);
  const samples = data.results.filter(f => f.mode === "turbo");
  assert.equal(samples.length, 8*n);
  const blocks = [];
  for (let id=0; id<4; id++) for (let block=0; block<2; block++) {
    const frames = samples.filter(f => f.id === id && f.block === block);
    assert.deepEqual(frames.map(f => f.i), Array.from({length:n}, (_,i) => i));
    assert.ok(frames.every(f => Number.isFinite(f.wall) && f.gpu > 0 && f.wall >= f.gpu));
    let streak = 0, longestMiss = 0;
    for (const f of frames) {
      streak = f.wall >= budget ? streak+1 : 0;
      longestMiss = Math.max(streak, longestMiss);
    }
    blocks.push({id, block, hits:count(frames), longestMiss,
      wall:median(frames.map(f=>f.wall)), gpu:median(frames.map(f=>f.gpu)),
      remainder:median(frames.map(f=>f.wall-f.gpu))});
  }
  const quality = {};
  for (const mode of ["15","turbo"]) {
    const checks = data.checks.filter(c => c.mode === mode && c.ref === "0");
    assert.equal(checks.length,8);
    const lower = [];
    for (let id=0; id<4; id++) {
      const pair = checks.filter(c => c.id === id);
      assert.deepEqual(pair.map(c=>c.frame),[0,n-1]);
      // Reverse triangle inequality on endpoint RGB residuals.
      lower.push(Math.abs(pair[1].mae - pair[0].mae)/(n-1));
    }
    quality[mode] = {mae:mean(checks.map(c=>c.mae)), peak:Math.max(...checks.map(c=>c.max)),
      over8Fraction:mean(checks.map(c=>c.over8))/(width*320*3),
      temporalLowerBound:mean(lower)};
  }
  // Keep each frame's observed wall-minus-GPU remainder fixed.
  const thresholds = samples.map(f => (f.wall-budget)/f.gpu).sort((a,b)=>a-b);
  return {width, frames:samples.length, hits:count(samples),
    remainderMisses:samples.filter(f=>f.wall-f.gpu>=budget).length,
    gpuMisses:samples.filter(f=>f.gpu>=budget).length,
    projectedHits:[1,2,5,10].map(percent=>({percent,hits:count(samples,percent/100)})),
    reductionBoundary95:thresholds[Math.ceil(samples.length*0.95)-1],
    reductionBoundaryAll:thresholds.at(-1), quality, blocks};
}
const report = [analyze(320,15),analyze(512,10)];
if (process.argv.includes("--json")) console.log(JSON.stringify(report,null,2));
else assert.deepEqual(report,JSON.parse(readFileSync("results/frame-budget.json")));
