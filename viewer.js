import { hotKernels } from "./hot.js";
import { matrixDevice, projections } from "./projections.js";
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
import example from "./example.json";
const note = document.querySelector("output"),
  mode = document.querySelector("select");
window.bench = main().catch((e) => {
  note.textContent = e.message;
  throw e;
});
async function main() {
  let requested;
  const option = mode.querySelector("[value=matrix]");
  try {
    const adapter = await navigator.gpu?.requestAdapter({
      powerPreference: "high-performance",
    });
    if (adapter?.features.has("chromium-experimental-subgroup-matrix"))
      requested = await matrixDevice(adapter);
  } catch (e) {
    console.warn(e.message);
  }
  option.disabled = !requested;
  if (!requested) option.textContent = "Subgroup matrices unavailable";
  const { renderer, device } = await createNRRenderer({ device: requested });
  let kernels, hot;
  const hotOption = mode.querySelector("[value=hot]");
  hotOption.disabled = !requested;
  const canvas = renderer.domElement;
  document.querySelector("main").prepend(canvas);

  const { scene, camera, pose } = setup();
  const pass = new DlssNrPass({
    renderer,
    scene,
    camera,
    width: 512,
    height: 320,
    view: "off",
  });
  pass.setSettings({ intensity: 0.35 });
  let params = example;
  const local =
    location.hostname === "127.0.0.1" || location.hostname === "localhost";
  if (local) {
    const res = await fetch("./local.json");
    if (res.ok) {
      params = await res.json();
      mode.options[0].textContent = "Compact · local fit";
    }
  }
  const fast = createStudent(renderer, scene, camera, 1280, 800, params);
  const picker = document.querySelector("#scene"),
    notice = document.querySelector("#notice");
  let built = false,
    last = "",
    angle = 0,
    lastId = -1;
  async function tick() {
    let m = mode.value;
    const id = Number(picker.value);
    if (id !== lastId || m !== last) {
      renderer.setSize(
        m === "fast" ? 1280 : 512,
        m === "fast" ? 800 : 320,
        false,
      );
      camera.aspect = 1.6;
      camera.updateProjectionMatrix();
      pass.resetHistory();
      last = m;
      lastId = id;
    }
    if (
      (m === "on" || m === "split" || m === "matrix" || m === "hot") &&
      !built
    ) {
      note.textContent = "Compiling 451 dispatches…";
      mode.disabled = true;
      try {
        if (!local) throw Error("Full mode needs a local server.");
        const check = await fetch("./weights/manifest.json");
        if (!check.ok)
          throw Error("Place an authorized model in weights/ and reload.");
        const model = await NRModel.load(
          new URL("./weights", location.href).href,
        );
        await pass.setNetwork(backendBuilder(referenceWgslBackend, model));
        if (pass.state !== "ready") throw Error(pass.message);
        built = true;
      } catch (e) {
        notice.textContent = e.message;
        mode.value = "off";
        m = "off";
      } finally {
        mode.disabled = false;
      }
    }
    if ((m === "matrix" || m === "hot") && !kernels) {
      try {
        kernels = await projections(pass.backend);
      } catch (e) {
        option.disabled = true;
        notice.textContent = e.message;
        mode.value = "on";
        m = "on";
      }
    }
    if (m === "hot" && !hot) {
      mode.disabled = true;
      note.textContent = "Compiling experimental FP8 and attention kernels…";
      try {
        hot = await hotKernels(pass.backend);
      } catch (e) {
        notice.textContent = e.message;
        hotOption.disabled = true;
        mode.value = "on";
        m = "on";
      } finally {
        mode.disabled = false;
      }
    }
    if (kernels) kernels.set(m === "matrix" || m === "hot" ? 3 : 0);
    if (hot) hot.set(m === "hot" ? 3 : 0);
    if (!document.querySelector("input").checked) angle += 0.012;
    pose(id, angle);
    const start = performance.now();
    if (m === "fast") fast.render();
    else {
      pass.view = m === "matrix" || m === "hot" ? "on" : m;
      await pass.render();
    }
    await device.queue.onSubmittedWorkDone();
    note.textContent =
      canvas.width +
      " × " +
      canvas.height +
      "  /  " +
      (performance.now() - start).toFixed(1) +
      " ms  /  " +
      device.adapterInfo.vendor +
      " / " +
      m;
  }
  await tick();
  async function animate() {
    await tick();
    requestAnimationFrame(() =>
      animate().catch((e) => (note.textContent = e.message)),
    );
  }
  requestAnimationFrame(animate);
  return note.textContent;
}
