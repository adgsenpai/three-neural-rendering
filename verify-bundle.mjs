import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { setup } from "./scenes.js";

const { scene, pose, boxBundle } = setup();
const group = scene.children.filter(o => o.isGroup)[2];
const boxes = group.children.slice(), toggle = boxBundle();
const bundle = group.children.at(-1);
assert.ok(bundle.isBundleGroup && !bundle.visible);
assert.equal(bundle.children.length, 64);
for (const enabled of [true, false, true]) {
  toggle(enabled);
  assert.equal(bundle.visible, enabled);
  for (const angle of [0.15, 0.25, 0.63]) {
    pose(2, angle);
    scene.updateMatrixWorld(true);
    boxes.forEach((mesh, i) => {
      const copy = bundle.children[i];
      assert.equal(mesh.visible, !enabled);
      assert.equal(copy.material, mesh.material);
      assert.equal(copy.geometry, mesh.geometry);
      assert.ok(copy.matrixWorld.equals(mesh.matrixWorld));
    });
  }
}

const d = JSON.parse(readFileSync("results/bundle-512.json"));
assert.deepEqual(d.modes, ["turbo-fused32-stream", "turbo-fused32-bundle-stream"]);
assert.deepEqual([d.width,d.height,d.checks.length,d.results.length], [512,320,20,200]);
const zero = {changed:0, max:0, mae:0};
d.checks.forEach((c, frame) => {
  const input = {...zero, pixels:0};
  assert.deepEqual(c, {id:2, mode:d.modes[1], ref:d.modes[0], frame, ...zero, over8:0,
    temporal:frame ? zero : null, inputs:{rgb:input, velocity:input}});
});
for (const mode of d.modes) {
  const rows = d.results.filter(r => r.mode === mode);
  for (let block = 0; block < 5; block++)
    assert.deepEqual(rows.filter(r => r.block === block).map(r => r.i), Array.from({length:20}, (_,i) => i));
  const timed = rows.filter(r => r.block > 0);
  assert.ok(timed.every(r => r.id === 2 && Number.isFinite(r.wall) && r.wall >= r.gpu && r.gpu > 0));
  for (const field of ["wall", "gpu"]) {
    const t = timed.map(r => r[field]).sort((a,b) => a-b);
    console.log(mode, field, (t[39]+t[40])/2, t[75]*0.95+t[76]*0.05, t.filter(v => v < 20).length);
  }
}
