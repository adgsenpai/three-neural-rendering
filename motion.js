import { sequenceMeter } from "./sequence.js";
import * as retain from "./retain.js";
import { hotKernels } from "./hot.js";
import * as T from "three/webgpu";
import {
  createNRRenderer,
  NRModel,
  DlssNrPass,
  backendBuilder,
  tslBackend,
} from "./upstream/packages/three-dlss-nr/src/index.ts";
import { referenceWgslBackend } from "./upstream/packages/three-dlss-nr/src/reference-backend/index.ts";
import { generateSyntheticModel } from "./upstream/packages/three-dlss-nr/src/synthetic/index.ts";
import { setup } from "./scenes.js";
import { matrixDevice, projections } from "./projections.js";
window.bench = main();
async function main() {
  const a = await navigator.gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  if (a.info.vendor !== "nvidia") throw Error("Expected NVIDIA");
  const { renderer, device } = await createNRRenderer({
    device: await matrixDevice(a),
  });
  console.log(device.adapterInfo.vendor, device.adapterInfo.architecture);
  if (device.adapterInfo.vendor !== "nvidia") throw Error("Wrong device");
  const errors = [];
  device.addEventListener("uncapturederror", (e) =>
    errors.push(e.error.message),
  );
  document.body.append(renderer.domElement);
  const { scene, camera, pose } = setup();
  const model = await NRModel.load(location.origin + "/weights");
  const width = 320,
    height = 320,
    results = [];
  renderer.setSize(width, height);
  camera.aspect = 1;
  camera.updateProjectionMatrix();
  const pass = new DlssNrPass({
    renderer,
    scene,
    camera,
    width,
    height,
    view: "on",
  });
  pass.setSettings({ intensity: 0.35 });
  const t = performance.now();
  await pass.setNetwork(backendBuilder(referenceWgslBackend, model));
  const setupMs = performance.now() - t;
  console.log("ready", pass.message, setupMs);

  const backend = pass.backend,
    net = backend.network;
  const sequence = new URLSearchParams(location.search).has("sequence");
  const trial = new URLSearchParams(location.search).has("retain");
  const hot = await hotKernels(backend),
    edges = await projections(backend);
  console.log("compiled", JSON.stringify(hot.counts));
  const candidate = trial ? await hotKernels(backend, retain) : null;
  const opt = {
    set(m) {
      if (candidate) (m === 15 ? candidate : hot).set(3);
      else hot.set(m);
      edges.set(m & 4 ? 3 : 0);
    },
  };
  const target = new T.RenderTarget(width, height, { depthBuffer: false });

  async function picture() {
    renderer.setRenderTarget(target);
    pass.present("on");
    renderer.setRenderTarget(null);
    const raw = await renderer.readRenderTargetPixelsAsync(
      target,
      0,
      0,
      width,
      height,
    );
    return new Uint8Array(
      raw.buffer,
      raw.byteOffset,
      width * height * 4,
    ).slice();
  }
  for (let id = 0; id < 4; id++) {
    const compare = sequence ? sequenceMeter(width, height) : null;
    const frames = [],
      checks = [],
      refs = new Map();
    const order = trial ? (id % 2 ? [15, 7] : [7, 15]) : [0, 7];
    for (const mask of order) {
      opt.set(mask);
      pose(id, 0.15);
      await pass.render();
      pass.resetHistory();
      pass.frameIndex = 0;
      for (let i = -5; i < 30; i++) {
        pose(id, 0.25 + i * 0.02);
        const start = performance.now();
        const stats = await pass.render();
        await device.queue.onSubmittedWorkDone();
        if (!sequence && i >= 0)
          frames.push({
            mask,
            i,
            wall: performance.now() - start,
            gpu: stats.network.gpuMilliseconds,
          });
        if (sequence ? i >= 0 : [0, 14, 29].includes(i)) {
          const pixels = await picture();
          if (mask === order[0]) refs.set(i, pixels);
          else if (sequence) {
            checks.push(compare(refs.get(i), pixels));
            refs.delete(i);
          } else {
            let max = 0,
              total = 0,
              changed = 0;
            for (let j = 0; j < pixels.length; j++)
              if (j % 4 !== 3) {
                const diff = Math.abs(pixels[j] - refs.get(i)[j]);
                max = Math.max(max, diff);
                total += diff;
                changed += Number(diff > 0);
              }
            checks.push({ i, max, changed, mae: total / (width * height * 3) });
          }
        }
      }
    }
    if (errors.length) throw Error(errors[0]);
    console.log(id, JSON.stringify(checks));
    results.push({ id, frames, checks, order });
  }
  target.dispose();
  pass.dispose();
  return { setupMs, results, width, height, trial, sequence };
}
