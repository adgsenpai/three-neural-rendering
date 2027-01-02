// Instrument only encoders made by this device during one benchmark frame.
export async function timeRenderPasses(device, pass, querySet, base, slots, trace = false, prepare = null) {
  const create = device.createCommandEncoder;
  const present = pass.present;
  let displaying = false, network = false;
  const labels = [];
  try {
    pass.present = function (...args) {
      displaying = true;
      return present.apply(this, args);
    };
    device.createCommandEncoder = function (...args) {
      const encoder = create.apply(this, args);
      if (trace) {
        const compute = encoder.beginComputePass;
        encoder.beginComputePass = function (descriptor = {}) {
          const writes = descriptor.timestampWrites;
          if (writes) {
            if (network || writes.querySet !== querySet || writes.beginningOfPassWriteIndex !== base - 2 ||
                writes.endOfPassWriteIndex !== base - 1 || labels.join() !== (prepare ? "" : "sceneGpu,inputGpu"))
              throw Error("Unexpected network timestamp layout");
            network = true;
            return compute.call(this, descriptor);
          }
          if (labels.length >= slots) throw Error("Unexpected compute pass");
          const index = base + labels.length * 2;
          labels.push(network && labels.length > 1 ? "outputGpu" : "inputGpu");
          return compute.call(this, { ...descriptor, timestampWrites: {
            querySet, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1
          } });
        };
      }
      const begin = encoder.beginRenderPass;
      encoder.beginRenderPass = function (descriptor) {
        if (descriptor.timestampWrites || labels.length >= slots)
          throw Error("Unexpected render pass layout");
        const index = base + labels.length * 2;
        labels.push(displaying ? "presentGpu" : "sceneGpu");
        return begin.call(this, { ...descriptor, timestampWrites: {
          querySet, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1
        } });
      };
      return encoder;
    };
    prepare?.();
    const stats = await pass.render();
    if (!stats?.ran || !labels.includes("sceneGpu") || !labels.includes("presentGpu"))
      throw Error("Missing scene, network or presentation");
    if (trace && (!network || labels.join() !== "sceneGpu,inputGpu,outputGpu,presentGpu"))
      throw Error("Unexpected frame pass order");
    return { stats, labels };
  } finally {
    delete device.createCommandEncoder;
    delete pass.present;
  }
}

export function renderDurations(ticks, base, labels) {
  const totals = { sceneGpu: 0, presentGpu: 0, renderPasses: labels.length };
  if (labels.includes("inputGpu")) {
    // The existing network query pair precedes the four new pairs in storage.
    const ms = (end, start) => Number(ticks[base+end] - ticks[base+start]) / 1e6;
    Object.assign(totals, {
      renderPasses: 2, inputGpu: 0, outputGpu: 0, spanGpu: ms(7,0),
      beforeInput: ms(2,1), beforeNetwork: ms(-2,3),
      beforeOutput: ms(4,-1), beforePresent: ms(6,5)
    });
  }
  for (const key of labels) {
    const duration = ticks[base + 1] - ticks[base];
    if (duration < 0n || !ticks[base]) throw Error("Invalid render timestamp");
    totals[key] += Number(duration) / 1e6;
    base += 2;
  }
  return totals;
}
