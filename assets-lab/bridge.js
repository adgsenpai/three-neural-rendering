// WebGPU side of the neural pass. Bundled by tools/neural.mjs from the three-neural-rendering lab
// (OpenDLSS-NR graph + our FP8/attention kernels). Pixels in, pixels out; it never touches the WebGL scene.
import { DataTexture, RGBAFormat, HalfFloatType, NearestFilter } from 'three/webgpu';
import { createNRRenderer, NRModel, DlssNrPass, backendBuilder } from './upstream/packages/three-dlss-nr/src/index.ts';
import { referenceWgslBackend } from './upstream/packages/three-dlss-nr/src/reference-backend/index.ts';
import { matrixDevice, projections } from './projections.js';
import { hotKernels } from './hot.js';

export async function create({ width, height, weights, settings, say = () => {} }) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' }); if (!adapter) throw Error('WebGPU is unavailable');
  let fast = true, device; try { device = await matrixDevice(adapter); } catch (e) { console.warn('Reference kernels only:', e.message); fast = false; }
  const made = await createNRRenderer({ device, canvas: document.createElement('canvas') }), { renderer } = made; device = made.device;
  const tex = () => { const t = new DataTexture(new Uint16Array(width * height * 4), width, height, RGBAFormat, HalfFloatType); t.minFilter = t.magFilter = NearestFilter; t.needsUpdate = true; return t; };
  const color = tex(), motion = tex(), pass = new DlssNrPass({ renderer, scene: null, camera: null, width, height, view: 'on' });
  pass.renderTarget.textures = [color, motion]; pass.setSettings(settings); pass.onStatus = (_, m) => say(m);
  say('Loading network'); const model = await NRModel.load(weights);
  await pass.setNetwork(backendBuilder(referenceWgslBackend, model)); if (pass.state !== 'ready') throw Error(pass.message);
  if (fast) { say('Compiling fast kernels'); const hot = await hotKernels(pass.backend), edges = await projections(pass.backend); hot.set(3); edges.set(3); }
  const size = width * height * 4, read = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  return {
    fast, vendor: device.adapterInfo.vendor + ' ' + device.adapterInfo.architecture, message: pass.message, pass,
    // colour: linear RGBA16F, motion: NDC now - before. Both top row first. Returns BGRA bytes, top row first.
    async run(c, m, reset) {
      color.image.data.set(c); motion.image.data.set(m); color.needsUpdate = motion.needsUpdate = true; if (reset) pass.resetHistory();
      const timing = await pass.runNetwork(), enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(renderer.backend.get(pass.frame.image.attribute).buffer, 0, read, 0, size); device.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ); const out = new Uint8Array(read.getMappedRange()).slice(); read.unmap(); return { out, gpu: timing.gpuMilliseconds };
    },
  };
}
