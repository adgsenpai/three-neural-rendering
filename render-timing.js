// Instrument only encoders made by this device during one benchmark frame.
export async function timeRenderPasses(device, pass, querySet, base, slots) {
  const create = device.createCommandEncoder;
  const present = pass.present;
  let displaying = false;
  const labels = [];
  try {
    pass.present = function (...args) {
      displaying = true;
      return present.apply(this, args);
    };
    device.createCommandEncoder = function (...args) {
      const encoder = create.apply(this, args);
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
    const stats = await pass.render();
    if (!stats?.ran || !labels.includes("sceneGpu") || !labels.includes("presentGpu"))
      throw Error("Missing scene, network or presentation");
    return { stats, labels };
  } finally {
    delete device.createCommandEncoder;
    delete pass.present;
  }
}

export function renderDurations(ticks, base, labels) {
  const totals = { sceneGpu: 0, presentGpu: 0, renderPasses: labels.length };
  for (const key of labels) {
    const duration = ticks[base + 1] - ticks[base];
    if (duration < 0n || !ticks[base]) throw Error("Invalid render timestamp");
    totals[key] += Number(duration) / 1e6;
    base += 2;
  }
  return totals;
}
