import { hotKernels } from "./hot.js";
import { gpuAdapter } from "./adapter.js";
import { matrixDevice, projections } from "./projections.js";
import { streamFrames, tunedOptions, turboKernels } from "./turbo.js";
import { createStudent } from "./compact.js";
import {
  createNRRenderer,
  NRModel,
  DlssNrPass,
  backendBuilder,
} from "./upstream/packages/three-dlss-nr/src/index.ts";
import { referenceWgslBackend } from "./upstream/packages/three-dlss-nr/src/reference-backend/index.ts";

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
    const adapter = navigator.gpu && await gpuAdapter();
    if (adapter?.features.has("chromium-experimental-subgroup-matrix"))
      requested = await matrixDevice(adapter);
  } catch (e) {
    console.warn(e.message);
  }
  option.disabled = !requested;
  if (!requested) option.textContent = "Subgroup matrices unavailable";
  const { renderer, device } = await createNRRenderer({ device: requested });
  let kernels, hot, tuned, stream;
  const experimental = new Set(["matrix", "hot", "tuned"]);
  const supportsFullTile = requested?.adapterInfo.subgroupMatrixConfigs.some(
    (c) => c.M === 16 && c.N === 16 && c.K === 16 &&
      c.componentType === "f16" && c.resultComponentType === "f16",
  );
  mode.querySelector("[value=hot]").disabled = !supportsFullTile;
  mode.querySelector("[value=tuned]").disabled = !supportsFullTile;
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
  const description = notice.textContent;
  let last = "",
    angle = 0,
    lastId = -1;

  function restoreReference() {
    stream?.(false);
    tuned?.set(0);
    hot?.set(0);
    kernels?.set(0);
  }

  function fallback(m, error) {
    restoreReference();
    notice.textContent = error.message;
    if (pass.backend && experimental.has(m)) {
      // All three modes depend on the same projection pair.
      for (const name of experimental) {
        if (!kernels || name === m) mode.querySelector(`[value=${name}]`).disabled = true;
      }
    }
    mode.value = pass.backend ? "on" : "off";
    return mode.value;
  }

  async function switchMode(m) {
    // Both kernel families snapshot the current dispatch list at construction.
    // Restore it before compiling either one or applying a cached variant.
    restoreReference();
    notice.textContent = description;
    if (m === "fast" || m === "off") return m;
    mode.disabled = true;
    try {
      if (!pass.backend) {
        note.textContent = "Compiling 451 dispatches…";
        if (!local) throw Error("Full mode needs a local server.");
        const check = await fetch("./weights/manifest.json");
        if (!check.ok)
          throw Error("Place an authorized model in weights/ and reload.");
        const model = await NRModel.load(new URL("./weights", location.href).href);
        await pass.setNetwork(backendBuilder(referenceWgslBackend, model));
        if (pass.state !== "ready") throw Error(pass.message);
      }
      if (!experimental.has(m)) return m;
      note.textContent = "Preparing experimental kernels…";
      kernels ??= await projections(pass.backend);
      if (m === "hot") {
        hot ??= await hotKernels(pass.backend);
        hot.set(3);
      } else if (m === "tuned") {
        tuned ??= await turboKernels(pass.backend, tunedOptions);
        stream ??= streamFrames(pass.backend);
        tuned.set(7);
        stream(true);
      }
      kernels.set(3);
      return m;
    } catch (error) {
      return fallback(m, error);
    } finally {
      mode.disabled = false;
    }
  }

  async function tick() {
    let m = mode.value;
    if (m !== last) m = await switchMode(m);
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
    if (!document.querySelector("input").checked) angle += 0.012;
    pose(id, angle);
    const start = performance.now();
    if (m === "fast") fast.render();
    else {
      pass.view = experimental.has(m) ? "on" : m;
      try {
        await pass.render();
      } catch (error) {
        if (!experimental.has(m)) throw error;
        last = fallback(m, error);
        pass.resetHistory();
        return;
      }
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
