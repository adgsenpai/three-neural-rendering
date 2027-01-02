import { sceneOrder } from "./scene-order.js";
import { joinInput } from "./join-input.js";
import { timeRenderPasses, renderDurations } from "./render-timing.js";
import { swapInputs } from "./swap.js";
import { inputDiff } from "./input-diff.js";
import { sequenceMeter } from "./sequence.js";
// Paired timing of the full network with interchangeable kernels. Options come from the page address.
import * as T from "three/webgpu";
import { createNRRenderer, NRModel, DlssNrPass, backendBuilder } from "./upstream/packages/three-dlss-nr/src/index.ts";
import { referenceWgslBackend } from "./upstream/packages/three-dlss-nr/src/reference-backend/index.ts";
import { gpuAdapter } from "./adapter.js";
import { matrixDevice, projections } from "./projections.js";
import { hotKernels } from "./hot.js";
import * as retain from "./retain.js";
import { streamFrames, turboKernels, tiling } from "./turbo.js";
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
  const { scene, camera, pose, boxInstancing, boxBundle } = setup(), model = await NRModel.load(location.origin + "/weights");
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
  const turbos = {}, stream = streamFrames(backend);
  // Toggle just one family back to upstream arithmetic. Share the turbo pipelines.
  const maskFor = new Map([["turbo-ref-window", 5], ["turbo-ref-gemm", 6]]);
  const first = num("first", 0);
  if (!Number.isInteger(first) || first < 0 || first + scenes > 4)
    throw Error("Invalid scene range");
  // Resolve the same kernel family during compilation and each mode switch.
  const bundled = modes.includes("turbo-fused32-bundle-stream");
  if (bundled && modes.includes("turbo-fused32-boxes-stream"))
    throw Error("Compare one batching method at a time");
  const batchMode = bundled ? "turbo-fused32-bundle-stream" : "turbo-fused32-boxes-stream";
  const toggleBoxes = modes.includes(batchMode) ? (bundled ? boxBundle() : boxInstancing()) : null;
  if (toggleBoxes) {
    if (first !== 2 || scenes !== 1) throw Error("Use --first 2 --scenes 1 for box batching");
    renderer.info.autoReset = false;
  }
  const earlyMode = "turbo-fused32-padall-early-stream";
  const joinedMode = "turbo-fused32-padall-join-stream";
  const join = modes.includes(joinedMode) ? joinInput(renderer, pass, backend) : null;
  const family = m => m === joinedMode || m === earlyMode ? "turbo-fused32-padall" : m === batchMode ? "turbo-fused32" :
    maskFor.has(m) ? "turbo" : m.replace(/-stream$/, "");
  const variants = modes.filter(m => m.startsWith("turbo"))
    .map(family);
  for (const m of new Set(variants)) {
    const wideScores = m === "turbo-fused32-padall-pitch-score80";
    const padHidden = wideScores || m === "turbo-fused32-padall-pitch";
    const depth = padHidden ? 4 : ["pad", "padhalf", "padquarter", "padeighth", "padall"]
      .findIndex(suffix => m === "turbo-fused32-" + suffix);
    if (m === "turbo-fused32" || m === "turbo-fused32-split" || depth >= 0) {
      turbos[m] = await turboKernels(backend, {
        fuse32: true, padHidden, wideScores, splitOutput: m.endsWith("-split"),
        padScores: depth >= 0, padHalf: depth >= 1,
        padQuarter: depth >= 2, padEighth: depth >= 3, padAll: depth >= 4
      });
      continue;
    }
    // Change only the ten non-residual K32 N128 FP8 expansions.
    const expansion = m.match(/^turbo-expand-([24])$/);
    if (expansion) {
      let hits = 0;
      turbos[m] = await turboKernels(backend, { tile(o) {
        if (o.K !== 32 || o.N !== 128 || o.batches !== 1 || o.residual ||
            o.output !== "e4" || o.partition) return tiling(o);
        hits++;
        return { R: 16, C: 128, r: 1, c: Number(expansion[1]) };
      } });
      if (!hits) throw Error("No matching expansions");
      console.log(m, "matching expansions", hits);
      continue;
    }
    // turbo-RxC-rxc fixes the tiles, for tuning.
    const t = m.match(/^turbo-(\d+)x(\d+)-(\d)x(\d)/);
    turbos[m] = await turboKernels(backend, t ? { tile: (o) => {
      const [R, C, r, c] = t.slice(1).map(Number);
      return o.N % C ? { R: 32, C: 32, r: 1, c: 1 } : { R, C, r, c };
    } } : {});
  }
  check();
  console.log("turbo ready", Math.round(performance.now() - t0), "ms", JSON.stringify(Object.values(turbos).map((t) => [t.bytes, t.pipelines])));
  const set = (m) => {
    m = String(m);
    toggleBoxes?.(m === batchMode);
    join?.set(m === joinedMode);
    stream(m.endsWith("-stream"));
    const mask = maskFor.get(m) ?? 7;
    m = family(m);
    for (const t of Object.values(turbos)) t.set(0);
    if (turbos[m]) { turbos[m].set(mask); edges.set(3); return; }
    const k = +m; if (hot) hot.set(0); if (k) (k & 8 ? kept : hot).set(k & 3); edges.set(k & 4 ? 3 : 0);
  };
  const target = new T.RenderTarget(width, height, { depthBuffer: false });
  async function picture() {
    renderer.setRenderTarget(target); pass.present("on"); renderer.setRenderTarget(null);
    const raw = await renderer.readRenderTargetPixelsAsync(target, 0, 0, width, height);
    return new Uint8Array(raw.buffer, raw.byteOffset, width * height * 4).slice();
  }
  if (q.has("swap")) return swapInputs({
    reset: q.get("swap") === "reset", pulse: ["pulse", "reset"].includes(q.get("swap")) ? 2 : null,
    renderer, device, pass, set, pose, picture, check, modes, width, height, frames });
  function compare(a, b) {
    let max = 0, total = 0, changed = 0, big = 0;
    for (let i = 0; i < a.length; i++) if (i % 4 !== 3) {
      const d = Math.abs(a[i] - b[i]); max = Math.max(max, d); total += d; changed += d > 0; big += d > 8;
    }
    return { mae: total / (width * height * 3), max, changed, over8: big };
  }
  // Repeat the same sequence and require the same bytes each time.
  const repeats = { frames: 0, odd: [] };
  for (let round = 0; round < num("repeat", 0); round++) for (const mode of modes) for (let id = first; id < first + scenes; id++) {
    set(mode); pose(id, 0.15); await pass.render(); pass.resetHistory(); pass.frameIndex = 0;
    for (let i = 0; i < frames; i++) {
      pose(id, 0.25 + i * 0.02); await pass.render();
      const shot = await picture(), key = mode.replace("-stream", "") + id + "/" + i;
      if (!repeats[key]) repeats[key] = shot;
      else { repeats.frames++; const c = compare(shot, repeats[key]); if (c.changed) repeats.odd.push({ round, mode, id, i, ...c }); }
    }
  }
  check();
  // Fixed input, every prefix of the network, several sweeps: which dispatch stops repeating itself?
  const sweeps = [];
  if (q.has("sweep")) {
    set(modes[0]); pose(0, 0.25); await pass.render(); const t = turbos[modes[0]], rec = net.recorder, first = new Map();
    const read = async (b) => {
      const stage = device.createBuffer({ size: b.size, usage: 9 }), e = device.createCommandEncoder();
      e.copyBufferToBuffer(b, 0, stage, 0, b.size); device.queue.submit([e.finish()]);
      await stage.mapAsync(1); const v = new Uint32Array(stage.getMappedRange().slice(0)); stage.destroy(); return v;
    };
    const hash = (v) => { let h = 0; for (let i = 0; i < v.length; i++) h = (Math.imul(h, 31) + v[i]) | 0; return h; };
    const weights = new Map(); for (const x of t.items) if (x.w) weights.set(x, hash(await read(x.w)));
    for (let n = 0; n < num("sweep", 4); n++) {
      const odd = [];
      for (const x of t.items) {
                const out = x.item.buffers[x.kind === 1 ? 2 : 6], at = rec.passes.indexOf(x.item);
        await backend.run({ until: at + 1 });
        const v = await read(out);
        if (!first.has(at)) first.set(at, v); else {
          const f = first.get(at); let diff = 0, lo = -1, hi = 0; for (let i = 0; i < v.length; i++) if (v[i] !== f[i]) { diff++; if (lo < 0) lo = i; hi = i; }
          if (diff) odd.push([at, x.item.label, diff, lo, hi, v.length, x.w ? (hash(await read(x.w)) === weights.get(x) ? "w same" : "W CHANGED") : ""]);
        }
      }
      sweeps.push({ n, t: Math.round(performance.now()), count: odd.length, odd: odd.slice(0, 4), w: odd.filter((o) => o[6] === "W CHANGED").map((o) => o[1]) }); console.log("sweep", JSON.stringify(sweeps.at(-1)));
    }
  }
  // Reserve one query pair per measured frame. Resolve only after the last scene.
  const trace = q.has("traceGpu");
  const slots = trace || q.has("renderTimes") ? 4 : 0;
  const stride = 2 + slots * 2, layouts = [];
  const deferred = q.has("deferred") || slots > 0;
  const inspect = q.has("inputs");
  if (inspect && (!toggleBoxes || !q.has("every") || width % 32 ||
      modes.join() !== "turbo-fused32-stream," + batchMode ||
      frames * width * height > 5000000))
    throw Error("Use paired boxes, --every 1 and aligned, bounded input capture");
  const phases = q.has("phases") || deferred;
  const count = stride * frames * blocks * scenes * modes.length;
  if (deferred && (count < 2 || count > 4096 || !Number.isInteger(count) ||
      !modes.every(m => m.startsWith("turbo") && m.endsWith("-stream"))))
    throw Error("Deferred timestamps need streamed turbo and 1–4096 queries");
  const querySet = deferred ? device.createQuerySet({ type: "timestamp", count }) : null;
  const results = [], checks = [];
  for (const id of sceneOrder(first, scenes, q.get("reverseScenes") === "1")) {
    const shots = {}, inputs = [];
    for (let b = 0; b < blocks; b++) for (const mode of (b + id) % 2 ? [...modes].reverse() : modes) {
      set(mode); pose(id, 0.15); await pass.render(); pass.resetHistory(); pass.frameIndex = 0;
      for (let i = -5; i < frames; i++) {
        pose(id, 0.25 + i * 0.02);
        if (querySet && i >= 0) {
          const index = results.length * stride;
          net.recorder.frameTimestamps = { querySet, beginningOfPassWriteIndex: index,
            endOfPassWriteIndex: index + 1 };
        }
        if (toggleBoxes) renderer.info.reset();
        const priorJoins = join?.count;
        const prepare = mode === earlyMode ? stream.prepare : null;
        const start = performance.now();
        let stats;
        if (slots && i >= 0) {
          const timed = await timeRenderPasses(device, pass, querySet, results.length * stride + 2, slots, trace, prepare);
          layouts.push(timed.labels);
          stats = timed.stats;
        } else { prepare?.(); stats = await pass.render(); }
        if (prepare) stream.assertConsumed();
        const returned = phases ? performance.now() : 0;
        await device.queue.onSubmittedWorkDone();
        if (i >= 0) {
          const end = performance.now();
          const row = { id, block: b, mode, i, wall: end - start, gpu: stats.network.gpuMilliseconds };
          if (modes.includes(earlyMode)) row.prepared = Number(!!prepare);
          if (join) {
            row.joined = join.count - priorJoins;
            if (row.joined !== Number(mode === joinedMode)) throw Error("Unexpected joined frame count");
          }
          if (toggleBoxes) row.draws = renderer.info.render.drawCalls;
          // Host intervals. GPU execution can overlap pass.render().
          if (phases) {
            row.render = returned - start;
            row.wait = end - returned;
          }
          if (querySet) delete net.recorder.frameTimestamps;
          // Sample only after the last queue fence, outside the measured interval.
          if (i === frames - 1 && q.get("telemetry") === "1") row.gpuSample = await window.sampleGPU();
          results.push(row);
        }
        if (inspect && b === 0 && i >= 0) {
          const read = async index => {
            const raw = await renderer.readRenderTargetPixelsAsync(pass.renderTarget, 0, 0, width, height, index);
            if (raw.byteLength !== width * height * 8) throw Error("Unexpected MRT layout");
            return new Uint16Array(raw.buffer, raw.byteOffset, width * height * 4).slice();
          };
          const rgb = await read(0), velocity = await read(1);
          if (mode === modes[0]) inputs.push({ rgb, velocity });
          else inputs[i] = {
            rgb: inputDiff(inputs[i].rgb, rgb, 3),
            velocity: inputDiff(inputs[i].velocity, velocity, 2),
          };
        }
        if (b === 0 && i >= 0 && (q.has("every") || i === 0 || i === frames - 1)) (shots[mode] ??= []).push(await picture());
      }
    }
    check();
    if (blocks) for (const mode of modes) for (const ref of modes) if (modes.indexOf(ref) < modes.indexOf(mode)) {
      const meter = q.has("every") ? sequenceMeter(width, height) : null;
      shots[mode].forEach((s, n) => {
        const base = shots[ref][n];
        const row = { id, mode, ref, frame: meter ? n : n ? frames - 1 : 0, ...compare(s, base) };
        if (meter) row.temporal = meter(base, s).temporal;
        if (inspect) row.inputs = inputs[n];
        checks.push(row);
      });
    }
  }
  if (querySet) {
    const size = count * 8;
    const resolve = device.createBuffer({ size, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const encoder = device.createCommandEncoder();
      encoder.resolveQuerySet(querySet, 0, count, resolve, 0);
      encoder.copyBufferToBuffer(resolve, 0, read, 0, size);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const ticks = new BigUint64Array(read.getMappedRange());
      results.forEach((row, i) => {
        const base = stride * i;
        if (slots) Object.assign(row, renderDurations(ticks, base + 2, layouts[i]));
        const elapsed = ticks[base+1] - ticks[base];
        if (elapsed <= 0n || row.gpu != null) throw Error("Invalid streamed timestamp pair");
        row.gpu = Number(elapsed) / 1e6;
      });
    } finally {
      read.destroy();
      resolve.destroy();
      querySet.destroy();
    }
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
            const p = rec.params[x.item.index], window = x.kind !== 1, op = ["downsample", "upsample_residual", "post_blend"].includes(x.item.entryPoint), out = x.item.buffers[window ? 6 : 2];
      const key = x.item.entryPoint + (op ? [p[1]] : window ? [p[4], p[5], p[6]] : [p[1], p[2], p[5], p[11]]);
      if (seen.has(key)) continue; seen.add(key);
      set(0); await backend.run({ until: rec.passes.indexOf(x.item) + 1 });
      const bytes = window || p[5] & 32, view = (b) => (bytes ? Uint8Array.from(new Uint8Array(b)) : new Uint16Array(b)), f = bytes ? e4 : half;
      const rows = p[0], want = view(await read(out)), count = op ? rows : rows * (window ? (x.kind === 4 ? p[2] : p[4]) : p[8]), row = { name: key, label: x.item.label };
      for (const [name, t] of tests) {
        if (op && name === "7") continue;
        t.set(7); { const e = device.createCommandEncoder(), c = e.beginComputePass(), i = x.item;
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
        const keys = [item.entryPoint]; if (item.entryPoint === "window_attend") keys.push(`w ${p[2]}x${p[3]} c${p[4]}`); if (item.entryPoint === "gemm_fp8") keys.push(`K${p[1]} N${p[2]} b${p[11]} ${item.buffers[7] ? "dual" : p[5] & 32 ? "e4" : "half"}${p[5] & 2 ? " skip" : ""}`);
        for (const k of keys) { (sum[k] ??= [0, 0])[0] += ms; sum[k][1]++; }
      });
      profiles.push({ mode, sum });
    }
    rec.profiling = false;
  }
  check();
  return { width, height, modes, results, checks, replay, kernels, repeats: { frames: repeats.frames, odd: repeats.odd }, profiles, info: { arch: device.adapterInfo.architecture, full: [net.geometry.fullWidth, net.geometry.fullHeight] } };
}
