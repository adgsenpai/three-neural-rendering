// Paired timing of the full network with interchangeable kernels. Options come from the page address.
import * as T from "three/webgpu";
import { createNRRenderer, NRModel, DlssNrPass, backendBuilder } from "./upstream/packages/three-dlss-nr/src/index.ts";
import { referenceWgslBackend } from "./upstream/packages/three-dlss-nr/src/reference-backend/index.ts";
import { gpuAdapter } from "./adapter.js";
import { matrixDevice, projections } from "./projections.js";
import { hotKernels } from "./hot.js";
import * as retain from "./retain.js";
import { tiling, turboKernels } from "./turbo.js";
import { setup } from "./scenes.js";
window.bench = main();
async function main() {
  const q = new URLSearchParams(location.search), num = (k, v) => Number(q.get(k) ?? v);
  const width = num("width", 320), height = num("height", 320), modes = (q.get("modes") ?? "7,turbo").split(",");
  const blocks = num("blocks", 2), frames = num("frames", 10), replays = num("replays", 0), scenes = num("scenes", 4);
  const { renderer, device } = await createNRRenderer({ device: await matrixDevice(await gpuAdapter()) });
  const errors = []; device.addEventListener("uncapturederror", (e) => errors.push(e.error.message));
  const check = () => { if (errors.length) throw Error(errors[0]); };
  document.body.append(renderer.domElement);
  const { scene, camera, pose } = setup(), model = await NRModel.load(location.origin + "/weights");
  renderer.setSize(width, height); camera.aspect = width / height; camera.updateProjectionMatrix();
  const pass = new DlssNrPass({ renderer, scene, camera, width, height, view: "on" });
  pass.setSettings({ intensity: 0.35 });
  await pass.setNetwork(backendBuilder(referenceWgslBackend, model));
  const backend = pass.backend, net = backend.network;
  const edges = await projections(backend);
  const needs = (f) => modes.some(f);
  const hot = needs((m) => +m) ? await hotKernels(backend) : null;
  const kept = needs((m) => +m & 8) ? await hotKernels(backend, retain) : null;
  const t0 = performance.now();
  const turbos = {};
  for (const m of modes.filter((m) => m.startsWith("turbo"))) {
    // turbo-RxC-rxc fixes the tiles, for tuning.
    const t = m.match(/^turbo-(\d+)x(\d+)-(\d)x(\d)(w?)/);
    turbos[m] = await turboKernels(backend, t ? { tile: (o) => {
      const [R, C, r, c] = t.slice(1).map(Number), wide = !!t[5];
      return o.N % C ? { R: 32, C: 32, r: 1, c: 1, wide } : { R, C, r, c, wide };
    } } : m === "turbo-math" ? { tile: (o) => ({ ...tiling(o), math: true }) } : {});
  }
  check();
  console.log("turbo ready", Math.round(performance.now() - t0), "ms", JSON.stringify(Object.values(turbos).map((t) => [t.bytes, t.pipelines])));
  const set = (m) => {
    for (const t of Object.values(turbos)) t.set(0);
    if (turbos[m]) { turbos[m].set(m.endsWith("novit") ? 3 : 7); edges.set(3); return; }
    const k = +m; if (hot) hot.set(0); if (k) (k & 8 ? kept : hot).set(k & 3); edges.set(k & 4 ? 3 : 0);
  };
  const target = new T.RenderTarget(width, height, { depthBuffer: false });
  async function picture() {
    renderer.setRenderTarget(target); pass.present("on"); renderer.setRenderTarget(null);
    const raw = await renderer.readRenderTargetPixelsAsync(target, 0, 0, width, height);
    return new Uint8Array(raw.buffer, raw.byteOffset, width * height * 4).slice();
  }
  function compare(a, b) {
    let max = 0, total = 0, changed = 0, big = 0;
    for (let i = 0; i < a.length; i++) if (i % 4 !== 3) {
      const d = Math.abs(a[i] - b[i]); max = Math.max(max, d); total += d; changed += d > 0; big += d > 8;
    }
    return { mae: total / (width * height * 3), max, changed, over8: big };
  }
  const results = [], checks = [];
  for (let id = 0; id < scenes; id++) {
    const shots = {};
    for (let b = 0; b < blocks; b++) for (const mode of (b + id) % 2 ? [...modes].reverse() : modes) {
      set(mode); pose(id, 0.15); await pass.render(); pass.resetHistory(); pass.frameIndex = 0;
      for (let i = -5; i < frames; i++) {
        pose(id, 0.25 + i * 0.02);
        const start = performance.now(), stats = await pass.render();
        await device.queue.onSubmittedWorkDone();
        if (i >= 0) results.push({ id, block: b, mode, i, wall: performance.now() - start, gpu: stats.network.gpuMilliseconds });
        if (b === 0 && (i === 0 || i === frames - 1)) (shots[mode] ??= []).push(await picture());
      }
    }
    check();
    for (const mode of modes) for (const ref of modes) if (ref !== mode && modes.indexOf(ref) < modes.indexOf(mode))
      shots[mode].forEach((s, n) => checks.push({ id, mode, ref, frame: n ? frames - 1 : 0, ...compare(s, shots[ref][n]) }));
  }
  // The same features again and again: network time alone, modes alternating.
  const replay = [];
  for (let i = -2; i < replays; i++) for (const mode of i % 2 ? [...modes].reverse() : modes) {
    set(mode); const s = await backend.run({ timing: true }); if (i >= 0) replay.push({ mode, gpu: s.gpuMilliseconds });
  }
  // One replaced dispatch at a time, on the tensors of the reference run: error without the network amplifying it.
  const kernels = [];
  if (q.has("kernels")) {
    const rec = net.recorder, seen = new Set(), tests = [["turbo", turbos.turbo], ...(hot ? [["7", hot]] : [])];
    const half = (h) => { const e = (h >> 10) & 31, m = h & 1023, v = e === 31 ? NaN : e ? 2 ** (e - 15) * (1 + m / 1024) : m * 2 ** -24; return h & 32768 ? -v : v; };
    const e4 = (b) => { const e = (b >> 3) & 15, m = b & 7, v = (b & 127) === 127 ? NaN : e ? 2 ** (e - 7) * (1 + m / 8) : m / 512; return b & 128 ? -v : v; };
    const read = async (buffer) => {
      const stage = device.createBuffer({ size: buffer.size, usage: 9 }), e = device.createCommandEncoder();
      e.copyBufferToBuffer(buffer, 0, stage, 0, buffer.size); device.queue.submit([e.finish()]);
      await stage.mapAsync(1); const out = stage.getMappedRange().slice(0); stage.destroy(); return out;
    };
    for (const x of turbos.turbo.items) {
      const p = rec.params[x.item.index], window = x.kind !== 1, out = x.item.buffers[window ? 6 : 2];
      const key = x.item.entryPoint + (window ? [p[4], p[5], p[6]] : [p[1], p[2], p[5], p[11]]);
      if (seen.has(key)) continue; seen.add(key);
      set(0); await backend.run({ until: rec.passes.indexOf(x.item) + 1 });
      const bytes = window || p[5] & 32, view = (b) => (bytes ? Uint8Array.from(new Uint8Array(b)) : new Uint16Array(b)), f = bytes ? e4 : half;
      const rows = p[0], want = view(await read(out)), count = rows * (window ? (x.kind === 4 ? p[2] : p[4]) : p[8]), row = { name: key, label: x.item.label };
      for (const [name, t] of tests) {
        t.set(7); if (rec.passes.length) { const e = device.createCommandEncoder(), c = e.beginComputePass(), i = x.item;
          c.setPipeline(i.pipeline); i.bindGroup.turbo ? c.setBindGroup(0, i.bindGroup) : c.setBindGroup(0, i.bindGroup, [i.index * 256]);
          c.dispatchWorkgroups(i.x, i.y, i.z); c.end(); device.queue.submit([e.finish()]); }
        const got = view(await read(out)); t.set(0);
        let err = 0, sum = 0, diff = 0; for (let i = 0; i < count; i++) { const a = f(want[i]), b = f(got[i]); err += (a - b) ** 2; sum += a * a; diff += got[i] !== want[i]; }
        row[name] = { rel: Math.sqrt(err / sum), changed: diff / count };
      }
      kernels.push(row);
    }
  }
  const profiles = [];
  if (q.has("profile")) {
    const rec = net.recorder, n = rec.passes.length, plain = rec.encode;
    rec.enableProfiling(); rec.encode = (e) => rec.profiling ? profiled(e) : plain(e);
    const profiled = (e) => {
      rec.passes.forEach((item, i) => {
        const p = e.beginComputePass({ timestampWrites: { querySet: rec.querySet, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1 } });
        p.setPipeline(item.pipeline); item.bindGroup.turbo ? p.setBindGroup(0, item.bindGroup) : p.setBindGroup(0, item.bindGroup, [item.index * 256]);
        if (!item.skip) p.dispatchWorkgroups(item.x, item.y, item.z); p.end();
      });
      e.resolveQuerySet(rec.querySet, 0, n * 2, rec.queryResolve, 0); e.copyBufferToBuffer(rec.queryResolve, 0, rec.queryRead, 0, n * 16);
    };
    for (const mode of [...modes, ...modes, ...modes]) {
      set(mode); await backend.run();
      await rec.queryRead.mapAsync(GPUMapMode.READ);
      const s = new BigUint64Array(rec.queryRead.getMappedRange().slice(0)); rec.queryRead.unmap();
      const sum = {};
      rec.passes.forEach((item, i) => {
        const p = rec.params[item.index], ms = Number(s[i * 2 + 1] - s[i * 2]) / 1e6;
        const keys = [item.entryPoint]; if (item.entryPoint === "gemm_fp8") keys.push(`K${p[1]} N${p[2]} b${p[11]} ${item.buffers[7] ? "dual" : p[5] & 32 ? "e4" : "half"}${p[5] & 2 ? " skip" : ""}`);
        for (const k of keys) { (sum[k] ??= [0, 0])[0] += ms; sum[k][1]++; }
      });
      profiles.push({ mode, sum });
    }
    rec.profiling = false;
  }
  check();
  return { width, height, modes, results, checks, replay, kernels, profiles, info: { arch: device.adapterInfo.architecture, full: [net.geometry.fullWidth, net.geometry.fullHeight] } };
}
