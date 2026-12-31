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
  const opt = await projections(backend);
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
    const half = await net.readTensorByLabel("adapter f16");
    return {
      image: raw,
      half: new Float16Array(half.bytes.buffer),
      e4: (await net.readTensorByLabel("adapter e4")).bytes,
      head: await backend.readHead(),
    };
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
  async function timed(item) {
    const q = device.createQuerySet({ type: "timestamp", count: 2 });
    const r = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    });
    const h = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const enc = device.createCommandEncoder();
    const p = enc.beginComputePass({
      timestampWrites: {
        querySet: q,
        beginningOfPassWriteIndex: 0,
        endOfPassWriteIndex: 1,
      },
    });
    p.setPipeline(item.pipeline);
    p.setBindGroup(0, item.bindGroup, [item.index * 256]);
    for (let i = 0; i < 4; i++) p.dispatchWorkgroups(item.x, item.y, item.z);
    p.end();
    enc.resolveQuerySet(q, 0, 2, r, 0);
    enc.copyBufferToBuffer(r, 0, h, 0, 16);
    device.queue.submit([enc.finish()]);
    await h.mapAsync(GPUMapMode.READ);
    const [a, b] = new BigUint64Array(h.getMappedRange());
    h.unmap();
    h.destroy();
    r.destroy();
    q.destroy();
    return Number(b - a) / 4e6;
  }
  for (let id = 0; id < 4; id++) {
    pose(id, 0.6);
    opt.set(0);
    await pass.render();
    const ref = await capture(0);
    const out = { id, checks: [], frames: [], frozen: [] };
    // Reissue the exact recorded bindings without rerunning preprocess or temporal composition.
    for (const pair of opt.pairs) {
      async function repeat(item) {
        await timed(item);
        if (item.label === "head") return { head: await backend.readHead() };
        return {
          half: new Float16Array(
            (await net.readTensorByLabel("adapter f16")).bytes.buffer,
          ),
          e4: (await net.readTensorByLabel("adapter e4")).bytes,
        };
      }
      const source = await repeat(pair.base),
        replacement = await repeat(pair.fast);
      const delta = Object.fromEntries(
        Object.keys(source).map((k) => [k, compare(source[k], replacement[k])]),
      );
      console.log("frozen", id, pair.base.label, JSON.stringify(delta));
      out.frozen.push(delta);
    }
    for (const mask of [0, 2, 1, 3]) {
      const test = await capture(mask);
      const diff = Object.fromEntries(
        Object.keys(ref).map((k) => [k, compare(ref[k], test[k])]),
      );
      console.log(id, mask, JSON.stringify(diff));
      out.checks.push({ mask, diff });
    }
    for (let j = 0; j < 4; j++) {
      for (const mask of j % 2 ? [3, 0] : [0, 3]) {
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
  const kernels = [];
  for (const item of opt.pairs) {
    const samples = [];
    for (let i = 0; i < 12; i++) {
      const v = {};
      for (const k of i % 2 ? ["base", "fast"] : ["fast", "base"])
        v[k] = await timed(item[k]);
      samples.push(v);
    }
    kernels.push({ name: item.base.label, samples });
    console.log(item.base.label, JSON.stringify(samples));
  }
  if (errors.length) throw Error(errors[0]);
  opt.set(0);
  net.recorder.enableProfiling();
  const profiles = [];
  for (let i = 0; i < 3; i++) {
    await backend.run();
    profiles.push(await net.recorder.readProfile());
  }
  console.log(JSON.stringify(profiles[1].slice(0, 6)));
  net.recorder.profiling = false;
  target.dispose();
  pass.dispose();
  return { setupMs, results, kernels, profiles };
}
