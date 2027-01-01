// Flicker test and still pictures for quality.js. Driven by qualitytest.mjs.
import { createNRRenderer } from "./upstream/packages/three-dlss-nr/src/index.ts";
import { matrixDevice } from "./projections.js";
import { GBuffer, NeuralQuality, Picture, DEFAULTS } from "./quality.js";
import { build } from "./qualityscenes.js";
import * as T from "three/webgpu";

const half = new Float32Array(65536);
for (let i = 0; i < 65536; i++) {
  const s = i >> 15 ? -1 : 1, e = (i >> 10) & 31, m = i & 1023;
  half[i] = e ? (e === 31 ? 0 : s * 2 ** (e - 15) * (1 + m / 1024)) : s * 2 ** -14 * (m / 1024);
}
let W, H, device, renderer, nq, scenes, gb, pic;
const errors = [];
async function read(tex, bytes) {
  const row = Math.ceil((W * bytes) / 256) * 256, b = device.createBuffer({ size: row * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), e = device.createCommandEncoder();
  e.copyTextureToBuffer({ texture: tex }, { buffer: b, bytesPerRow: row }, [W, H]);
  device.queue.submit([e.finish()]);
  await b.mapAsync(GPUMapMode.READ);
  const src = new Uint8Array(b.getMappedRange()), out = new Uint8Array(W * H * bytes);
  for (let y = 0; y < H; y++) out.set(src.subarray(y * row, y * row + W * bytes), y * W * bytes);
  b.destroy();
  return out;
}
window.start = async ({ width = 1920, height = 1080, net, border, settings, network = true, scale = 1, weights = "http://127.0.0.1/weights" }) => {
  W = width;
  H = height;
  let a = null; // the first request after launch can fail while the GPU process starts
  for (let i = 0; i < 5 && !a; i++) { a = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }); if (!a) await new Promise((r) => setTimeout(r, 700)); }
  ({ renderer, device } = await createNRRenderer({ device: await matrixDevice(a) }));
  device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = T.PCFShadowMap;
  renderer.setSize(64, 64);
  scenes = build(renderer);
  gb = new GBuffer(renderer, W * scale, H * scale);
  pic = new Picture(renderer, W, H, scale);
  if (network) nq = await NeuralQuality.create({ renderer, width: W, height: H, weights, net, border, settings, say: console.log });
  return errors;
};
async function frame(s, t, view, run = true) {
  renderer._nodes.nodeFrame.update(); // one engine frame, so that shadows are drawn again
  s.pose(t, view);
  const picture = pic.render(s.scene, s.camera);
  gb.render(s.scene, s.camera);
  if (run) {
    await device.queue.onSubmittedWorkDone();
    const began = performance.now();
    await nq.render({ picture, gbuffer: gb });
    await device.queue.onSubmittedWorkDone();
    nq.wallMs = performance.now() - began;
  }
  if (errors.length) throw Error(errors[0]);
}
const png = async (rgba, x = 0, y = 0, w = W, h = H) => {
  const c = new OffscreenCanvas(w, h);
  c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba.buffer, 0, W * H * 4), W, H), -x, -y);
  const u = new Uint8Array(await (await c.convertToBlob({ type: "image/png" })).arrayBuffer());
  let o = "";
  for (let i = 0; i < u.length; i += 32768) o += String.fromCharCode(...u.subarray(i, i + 32768));
  return btoa(o);
};
// Pictures of pose t after a run-up. `looks` maps a name to settings.
window.stills = async ({ scene, view, looks, t = 0.6, lead = 8, step = 0.02 }) => {
  const s = scenes[scene], out = {};
  for (const [name, look] of Object.entries(looks)) {
    if (nq) {
      nq.settings = { ...DEFAULTS, ...look };
      nq.reset();
    }
    gb.cut();
    for (let i = lead; i >= 0; i--) await frame(s, t - i * step, view, !!nq && !look.off);
    out[name] = await png(await read(nq && !look.off ? nq.t.out : pic.texture, 4));
  }
  return out;
};
// Temporal error. For each pair of frames, the previous one is moved to the current one with the motion buffer;
// surfaces that were hidden, left the screen or are sky do not count. Values are 0..255 code levels, mean over RGB.
function compare(now, was) {
  const { o, p, g, n } = now, P = was, D = (i) => was.depth[i];
  let count = 0, eo = 0, ea = 0, eu = 0, size = 0, ep = 0;
  const hist = new Uint32Array(256 * 4);
  for (let y = 0; y < H; y += 1) for (let x = y & 1; x < W; x += 2) {
    const i = y * W + x, k = i * 4;
    if (half[n[k + 3]] < 0.5) continue;
    const px = x - half[g[k]] * 0.5 * W, py = y + half[g[k + 1]] * 0.5 * H;
    if (!(px >= 0 && py >= 0 && px < W - 1 && py < H - 1)) continue;
    const ix = px | 0, iy = py | 0, fx = px - ix, fy = py - iy, j = iy * W + ix, e = half[g[k + 3]];
    if (Math.max(Math.abs(D(j) - e), Math.abs(D(j + 1) - e), Math.abs(D(j + W) - e), Math.abs(D(j + W + 1) - e)) > 0.02 * e) continue;
    const a = (1 - fx) * (1 - fy), b = fx * (1 - fy), c = (1 - fx) * fy, d = fx * fy;
    let so = 0, sa = 0, sz = 0, sp = 0, su = 0;
    for (let q = 0; q < 3; q++) {
      const J = j * 4 + q, K = J + W * 4;
      const wo = P.o[J] * a + P.o[J + 4] * b + P.o[K] * c + P.o[K + 4] * d, wp = P.p[J] * a + P.p[J + 4] * b + P.p[K] * c + P.p[K + 4] * d;
      so += Math.abs(o[k + q] - wo);
      sp += Math.abs(p[k + q] - wp);
      sa += Math.abs(o[k + q] - p[k + q] - wo + wp);
      sz += Math.abs(o[k + q] - p[k + q]);
      su += Math.abs(p[k + q] - P.p[k + q]);
    }
    count++;
    eo += so / 3;
    ep += sp / 3;
    ea += sa / 3;
    size += sz / 3;
    eu += su / 3;
    hist[Math.min(1023, (sa / 3) * 4) | 0]++;
  }
  let left = count * 0.01, v = 1023;
  while (v > 0 && (left -= hist[v]) > 0) v--;
  return { output: eo / count, picture: ep / count, pictureWithoutMotion: eu / count, added: ea / count, addedP99: v / 4, change: size / count, covered: (2 * count) / (W * H) };
}
// Picture statistics that do not involve time: detail (mean gradient) and colour drift of 40-pixel blocks.
function still({ o, p }) {
  const Y = (a, k) => a[k] * 0.2126 + a[k + 1] * 0.7152 + a[k + 2] * 0.0722;
  let go = 0, gp = 0;
  for (let y = 0; y < H - 1; y++) for (let x = 0; x < W - 1; x++) {
    const k = (y * W + x) * 4;
    go += Math.abs(Y(o, k + 4) - Y(o, k)) + Math.abs(Y(o, k + W * 4) - Y(o, k));
    gp += Math.abs(Y(p, k + 4) - Y(p, k)) + Math.abs(Y(p, k + W * 4) - Y(p, k));
  }
  let drift = 0, hue = 0, n = 0;
  for (let y = 0; y + 40 <= H; y += 40) for (let x = 0; x + 40 <= W; x += 40) {
    const d = [0, 0, 0];
    for (let j = 0; j < 40; j++) for (let i = 0; i < 40; i++) { const k = ((y + j) * W + x + i) * 4; for (let q = 0; q < 3; q++) d[q] += (o[k + q] - p[k + q]) / 1600; }
    const m = (d[0] + d[1] + d[2]) / 3;
    drift += Math.abs(m);
    hue += (Math.abs(d[0] - m) + Math.abs(d[1] - m) + Math.abs(d[2] - m)) / 3;
    n++;
  }
  // Blotches: how much the added change varies, in 8-pixel cells, over blocks where the picture itself is flat.
  let mottle = 0, flat = 0;
  for (let y = 0; y + 40 <= H; y += 40) for (let x = 0; x + 40 <= W; x += 40) {
    const a = [], b = [];
    for (let j = 0; j < 5; j++) for (let i = 0; i < 5; i++) {
      let u = 0, v = 0;
      for (let m = 0; m < 64; m++) { const k = ((y + j * 8 + (m >> 3)) * W + x + i * 8 + (m & 7)) * 4; u += Y(p, k); v += Y(o, k) - Y(p, k); }
      a.push(u / 64);
      b.push(v / 64);
    }
    if (Math.max(...a) - Math.min(...a) > 5) continue;
    const m = b.reduce((s, v) => s + v) / 25;
    mottle += Math.sqrt(b.reduce((s, v) => s + (v - m) ** 2, 0) / 25);
    flat++;
  }
  return { detail: go / gp, blockLight: drift / n, blockHue: hue / n, mottle: mottle / Math.max(1, flat), flat };
}
window.flicker = async ({ scene, look, frames = 16, lead = 6, step = 0.02, still: frozen = false, t0 = 0.3 }) => {
  const s = scenes[scene], rows = [], stats = [];
  let was = null, ms = 0, wall = 0;
  nq.settings = { ...DEFAULTS, ...look };
  nq.reset();
  gb.cut();
  for (let i = -lead; i <= frames; i++) {
    await frame(s, frozen ? t0 : t0 + i * step, 0, !look.off);
    if (i < 0) continue;
    const [g, n] = gb.target.textures.map((t) => renderer.backend.get(t).texture);
    const now = { p: await read(pic.texture, 4) };
    now.o = look.off ? now.p : await read(nq.t.out, 4);
    now.g = new Uint16Array((await read(g, 8)).buffer);
    now.n = new Uint16Array((await read(n, 8)).buffer);
    now.depth = new Float32Array(W * H);
    for (let k = 0; k < W * H; k++) now.depth[k] = half[now.g[k * 4 + 2]];
    if (was) rows.push(compare(now, was));
    if (i % 8 === 0) stats.push(still(now));
    ms += (!look.off && nq.networkMs) || 0;
    wall += (!look.off && nq.wallMs) || 0;
    was = now;
  }
  const mean = (a) => Object.fromEntries(Object.keys(a[0]).map((k) => [k, a.reduce((s, r) => s + r[k], 0) / a.length]));
  return { ...mean(rows), ...mean(stats), networkMs: ms / (frames + 1), passMs: wall / (frames + 1), rows };
};
// A camera cut must leave nothing behind: the frame after it should equal a fresh start.
window.cut = async ({ scene }) => {
  const s = scenes[scene];
  const one = async (flag) => { if (flag) gb.cut(); await frame(s, 0.6, 1); return [await read(nq.t.out, 4), await read(pic.texture, 4)]; };
  const before = async () => { for (let i = 0; i < 4; i++) await frame(s, 0.3 + i * 0.02, 0); };
  const gap = ([a, p], [b, q]) => { let max = 0, sum = 0, input = 0; for (let i = 0; i < a.length; i++) { const d = Math.abs(a[i] - b[i]); max = Math.max(max, d); sum += d; input = Math.max(input, Math.abs(p[i] - q[i])); } return { max, mean: sum / (W * H * 3), input }; };
  nq.settings = { ...DEFAULTS };
  await one(true);
  const fresh = await one(true), repeated = gap(fresh, await one(true));
  await before();
  const flagged = gap(fresh, await one(true));
  await before();
  const detected = gap(fresh, await one(false)); // no flag: the jump of the camera has to be noticed
  await before();
  s.pose(0.6, 1);
  s.camera.updateMatrixWorld();
  gb.last.eye.setFromMatrixPosition(s.camera.matrixWorld);
  s.camera.getWorldDirection(gb.last.look);
  const missed = gap(fresh, await one(false)); // for scale: a cut that goes unnoticed
  return { repeated, flagged, detected, missed };
};
window.ready = true;
