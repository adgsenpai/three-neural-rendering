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
window.bench = main();
async function main() {
  const a = await navigator.gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  if (a.info.vendor !== "nvidia") throw Error("Expected NVIDIA");
  const { renderer, device } = await createNRRenderer();
  console.log(device.adapterInfo.vendor, device.adapterInfo.architecture);
  if (device.adapterInfo.vendor !== "nvidia") throw Error("Wrong device");
  device.addEventListener("uncapturederror", (e) =>
    console.error(e.error.message),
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
  const target = new T.RenderTarget(width, height, { depthBuffer: false });
  for (let id = 0; id < 4; id++) {
    pass.resetHistory();
    const frames = [];
    for (let i = -5; i < 30; i++) {
      pose(id, 0.025 * i);
      const start = performance.now();
      const stats = await pass.render();
      await device.queue.onSubmittedWorkDone();
      const wall = performance.now() - start;
      if (!stats?.network) throw Error("no inference");
      if (i >= 0) frames.push({ gpu: stats.network.gpuMilliseconds, wall });
    }
    console.log(id, frames[15].wall);
    results.push({ id, frames });
    for (let j = 0; j < 8; j++) {
      const i = id * 8 + j;
      pose(id, 0.19 * j);
      pass.resetHistory();
      for (let k = 0; k < 3; k++) await pass.render();
      for (const view of ["off", "on"]) {
        renderer.setRenderTarget(target);
        pass.present(view);
        renderer.setRenderTarget(null);
        const raw = await renderer.readRenderTargetPixelsAsync(
          target,
          0,
          0,
          width,
          height,
        );
        const c = document.createElement("canvas");
        c.width = width;
        c.height = height;
        const ctx = c.getContext("2d");
        ctx.putImageData(
          new ImageData(
            new Uint8ClampedArray(
              raw.buffer,
              raw.byteOffset,
              width * height * 4,
            ),
            width,
            height,
          ),
          0,
          0,
        );
        await window.saveImage(view + i, c.toDataURL());
      }
    }
  }
  target.dispose();
  pass.dispose();
  return { setupMs, results };
}
