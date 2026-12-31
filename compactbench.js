import { createStudent } from "./compact.js";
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
import params from "./local.json";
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
  const results = [];
  for (const [width, height] of [
    [512, 320],
    [1280, 720],
    [1920, 1080],
  ]) {
    renderer.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    const pass = createStudent(renderer, scene, camera, width, height, params);
    for (let id = 0; id < 4; id++) {
      const samples = [];
      for (let i = -15; i < 120; i++) {
        pose(id, 0.025 * i);
        const start = performance.now();
        pass.render();
        await device.queue.onSubmittedWorkDone();
        if (i >= 0) samples.push(performance.now() - start);
      }
      const t = [...samples].sort((a, b) => a - b);
      const stats = {
        id,
        width,
        height,
        p50: t[59],
        p95: t[113],
        max: t[119],
        miss: t.filter((x) => x >= 20).length,
      };
      console.log(JSON.stringify(stats));
      results.push({ ...stats, samples });
      if (width === 512) {
        for (const j of [6, 7]) {
          pose(id, 0.19 * j);

          const target = new T.RenderTarget(width, height, {
            depthBuffer: false,
          });
          pass.render(target);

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

          await window.saveImage("student" + (id * 8 + j), c.toDataURL());
          target.dispose();
        }
      }
    }
    pass.dispose();
  }
  return results;
}
