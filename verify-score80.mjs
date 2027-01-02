import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { analyze } from "./pitch-analysis.mjs";

const d = JSON.parse(readFileSync("results/score80-768.json"));
const modes = ["turbo-fused32-padall-pitch-stream", "turbo-fused32-padall-pitch-score80-stream"];
for (const row of analyze(d,true,16,[768,448],modes)) console.log(JSON.stringify(row));
assert.deepEqual(d.profiles.map(r=>r.mode),[...modes,...modes,...modes]);
for (const mode of modes) {
  const samples = d.profiles.filter(r=>r.mode===mode).map(({sum})=>{
    const values = [["w 768x448 c32",2],["w 384x224 c32",8],["window_attend",62]].map(([key,count])=>{
      const [ms,n] = sum[key];
      assert.equal(n,count);
      assert.ok(Number.isFinite(ms) && ms>0);
      return ms;
    });
    return [...values,values[0]+values[1]];
  });
  for (const [i,key] of ["full","half","all","full+half"].entries()) {
    const times = samples.map(s=>s[i]);
    console.log(mode,key,times,"median",[...times].sort((a,b)=>a-b)[1]);
  }
}
