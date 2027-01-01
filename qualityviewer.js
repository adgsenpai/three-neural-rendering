import * as T from "three/webgpu";
import { createNRRenderer } from "./upstream/packages/three-dlss-nr/src/index.ts";
import { matrixDevice } from "./projections.js";
import { DEFAULTS, GBuffer, NeuralQuality, Picture } from "./quality.js";
import { build } from "./qualityscenes.js";
const $ = (s) => document.querySelector(s), note = $("output"), canvas = $("canvas");
window.bench = main().catch((e) => { note.textContent = e.message; throw e; });
async function main() {
  const W = canvas.width, H = canvas.height;
  let adapter = null, own;
  for (let i = 0; i < 5 && !adapter; i++) { adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }); if (!adapter) await new Promise((r) => setTimeout(r, 500)); }
  if (!adapter) throw Error("WebGPU is unavailable");
  try { own = await matrixDevice(adapter); } catch (e) { console.warn(e.message); }
  const { renderer, device } = await createNRRenderer({ device: own, canvas: document.createElement("canvas") });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  const context = canvas.getContext("webgpu");
  context.configure({ device, format: "rgba8unorm", usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
  const show = (t) => { const e = device.createCommandEncoder(); e.copyTextureToTexture({ texture: t }, { texture: context.getCurrentTexture() }, [W, H]); device.queue.submit([e.finish()]); };
  const scenes = build(renderer), gbuffer = new GBuffer(renderer, W, H), pic = new Picture(renderer, W, H);
  const objects = scenes.map((s) => { const l = []; s.scene.traverse((o) => o.isMesh && l.push([o, o.userData.neural])); return l; });
  let nq, split = 0.5, t = 0, dir = 1, last = -1, lastMode = "";
  for (const k of ["structure", "tone"]) $("#" + k).value = DEFAULTS[k];
  canvas.parentElement.onpointermove = (e) => { if (e.buttons || e.pointerType === "mouse") { const r = canvas.getBoundingClientRect(); split = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)); } };
  async function tick() {
    const id = +$("#scene").value, mode = $("#mode").value, s = scenes[id], began = performance.now();
    if (id !== last) { gbuffer.cut(); t = 0; }
    if (mode !== lastMode) nq?.reset();
    last = id;
    lastMode = mode;
    if (!$("#stop").checked) { t += 0.02 * dir; if (t > 1.6 || t < 0) dir = -dir; }
    s.pose(t, 0);
    // Per-object mask: only what belongs to the car (street) or the sofa cloth (room).
    const only = $("#only").checked;
    for (const [o, own] of objects[id]) o.userData.neural = !only ? own : (id ? o.material.bumpMap?.image.width === 256 : o.parent !== s.scene) ? 1 : 0;
    const picture = pic.render(s.scene, s.camera);
    gbuffer.render(s.scene, s.camera);
    document.querySelectorAll("label .v").forEach((v) => (v.textContent = (+v.previousElementSibling.value).toFixed(2)));
    if (mode === "off") show(picture);
    else {
      nq ??= await NeuralQuality.create({ renderer, width: W, height: H, weights: new URL("./weights", location.href).href, say: (m) => (note.textContent = m) });
      Object.assign(nq.settings, { structure: +$("#structure").value, tone: +$("#tone").value, plain: mode === "plain" });
      nq.split = mode === "split" ? split : 0;
      show(await nq.render({ picture, gbuffer }));
    }
    await device.queue.onSubmittedWorkDone();
    note.textContent = `${W} × ${H} / ${(performance.now() - began).toFixed(0)} ms / ${mode}`;
  }
  await tick();
  const loop = () => tick().then(() => requestAnimationFrame(loop), (e) => { note.textContent = e.message; console.error(e); });
  requestAnimationFrame(loop);
  return note.textContent;
}
