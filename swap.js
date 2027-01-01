import { sequenceMeter } from "./sequence.js";

// Diagnostic only. Intercept the pass after MRT rendering and before feature extraction.
export async function swapInputs({ reset = false, pulse = null, renderer, device, pass, set, pose, picture, check, modes, width, height, frames }) {
  if (modes.join() !== "turbo-fused32-stream,turbo-fused32-boxes-stream" ||
      width !== 512 || height !== 320 || frames !== 20)
    throw Error("Use the 512x320 paired boxes replay with 20 frames");
  if (pulse !== null && (!Number.isInteger(pulse) || pulse < 1 || pulse >= frames - 1))
    throw Error("Pulse needs a matching prefix and recovery frames");
  const original = pass.runNetwork;
  const saved = [], reference = [], runs = [];
  let slot = null, mask, calls;
  pass.runNetwork = function (...args) {
    if (slot !== null) {
      calls++;
      if (mask) {
        const encoder = device.createCommandEncoder();
        if (mask === -1) saved[slot] = [];
        for (let i = 0; i < 2; i++) {
          if (!(mask & (1 << i))) continue;
          const live = renderer.backend.get(pass.renderTarget.textures[i]).texture;
          if (live.format !== "rgba16float" || live.width !== width || live.height !== height)
            throw Error("Unexpected scene input");
          if (mask === -1) saved[slot][i] = device.createTexture({
            size: [width, height], format: live.format,
            usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST
          });
          const copy = saved[slot][i];
          encoder.copyTextureToTexture({ texture: mask === -1 ? live : copy },
            { texture: mask === -1 ? copy : live }, [width, height]);
        }
        device.queue.submit([encoder.finish()]);
      }
    }
    return original.apply(this, args);
  };
  device.pushErrorScope("validation");
  try {
    if (reset && pulse === null) throw Error("Reset comparison requires a pulse");
    const cleanReset = [];
    const cases = reset
      ? [["baseline", -1], ["restored", 3], ["velocityOnly", 1],
         ["cleanReset", 3, true], ["velocityReset", 1, true]]
      : [["baseline", -1], ["instanced", 0], ["colorOnly", 2],
      ["velocityOnly", 1], ["restored", 3]];
    for (const [name, bits, restart = false] of cases) {
      mask = bits;
      slot = null;
      set(modes[mask === -1 ? 0 : 1]);
      pose(2, 0.15);
      await pass.render();
      pass.resetHistory();
      pass.frameIndex = 0;
      const measure = sequenceMeter(width, height), wall = [], errors = [];
      const run = { name, wall, errors };
      const paired = name === "velocityReset" ? sequenceMeter(width, height) : null;
      if (paired) run.vsCleanReset = [];
      if (restart) run.resetAt = pulse + 1;
      runs.push(run);
      for (let i = -5; i < frames; i++) {
        slot = i + 5;
        // Outside the pulse, replace both instanced inputs, including warmups.
        mask = pulse !== null && bits !== -1 && i !== pulse ? 3 : bits;
        calls = 0;
        pose(2, 0.25 + i * 0.02);
        const start = performance.now();
        if (restart && i === run.resetAt) pass.resetHistory();
        const stats = await pass.render();
        await device.queue.onSubmittedWorkDone();
        const ms = performance.now() - start;
        check();
        if (!stats?.ran || calls !== 1 || stats.historyReset !== (i === -5 || i === run.resetAt))
          throw Error("Invalid network replay");
        if (i < 0) continue;
        wall.push(ms);
        const output = await picture();
        if (name === "cleanReset") cleanReset.push(output);
        if (paired) run.vsCleanReset.push(paired(cleanReset[i], output));
        if (mask === -1) reference.push(output);
        else errors.push(measure(reference[i], output));
      }
    }
    return { width, height, frames, modes, runs, ...(pulse === null ? {} : { pulse }) };
  } finally {
    delete pass.runNetwork;
    for (const pair of saved) for (const texture of pair) texture.destroy();
    const error = await device.popErrorScope();
    if (error) throw Error(error.message);
  }
}
