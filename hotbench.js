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
  const width = 512,
    height = 320,
    results = [];
  renderer.setSize(width, height);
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
  const hot = await hotKernels(backend),
    edges = await projections(backend);
  console.log("compiled", JSON.stringify(hot.counts));
  const opt = {
    set(m) {
      hot.set(m);
      edges.set(m & 4 ? 3 : 0);
    },
  };
  const target = new T.RenderTarget(width, height, { depthBuffer: false });
  async function capture(mask) {
    opt.set(mask);
    pass.resetHistory();
    pass.frameIndex = 0;
    await pass.render();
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

    return { image: raw, head: await backend.readHead() };
  }
  function compare(a, b) {
    if (!a.length || a.length !== b.length) throw Error("bad tensor");
    let different = 0,
      max = 0,
      total = 0;
    for (let i = 0; i < a.length; i++) {
      const v = Math.abs(a[i] - b[i]);
      if (!Number.isFinite(v)) throw Error("nonfinite output");
      different += Number(v !== 0);
      max = Math.max(max, v);
      total += v;
    }
    return { count: a.length, different, max, mae: total / a.length };
  }

  const masks = [0, 1, 2, 3, 7];
  for (let id = 0; id < 4; id++) {
    pose(id, 0.6);
    opt.set(0);
    await pass.render();
    const ref = await capture(0);
    const out = { id, checks: [], frames: [] };
    for (const mask of masks) {
      const test = await capture(mask);
      const diff = Object.fromEntries(
        Object.keys(ref).map((k) => [k, compare(ref[k], test[k])]),
      );
      console.log(id, mask, JSON.stringify(diff));
      out.checks.push({ mask, diff });
    }
    for (let j = 0; j < 5; j++) {
      for (let i = 0; i < 5; i++) {
        const mask = masks[(i + j) % 5];
        opt.set(mask);
        pass.resetHistory();
        pass.frameIndex = 0;
        pose(id, 0.6 + j * 0.01);
        const start = performance.now(),
          stats = await pass.render();
        await device.queue.onSubmittedWorkDone();
        out.frames.push({
          mask,
          wall: performance.now() - start,
          gpu: stats.network.gpuMilliseconds,
        });
      }
    }
    results.push(out);
    if (errors.length) throw Error(errors[0]);
  }
  net.recorder.enableProfiling();
  const profiles = [];
  for (const mask of [0, 7, 7, 0]) {
    opt.set(mask);
    await backend.run();
    profiles.push({ mask, times: await net.recorder.readProfile() });
  }
  console.log(JSON.stringify(profiles[1].times.slice(0, 6)));
  net.recorder.profiling = false;
  if (errors.length) throw Error(errors[0]);
  target.dispose();
  pass.dispose();
  return { setupMs, counts: hot.counts, results, profiles };
}
