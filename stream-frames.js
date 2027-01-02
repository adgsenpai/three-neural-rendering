export function streamFrames(backend) {
  const run = backend.run.bind(backend), net = backend.network;
  let on = false, pending = null;
  function record() {
    const encoder = net.device.createCommandEncoder({ label: "nr frame" });
    net.recorder.encode(encoder);
    return encoder.finish();
  }
  backend.run = async (options = {}) => {
    if (!on || !net.validated || options.until !== undefined) {
      if (pending) throw Error("Expected a full streamed inference");
      return run(options);
    }
    net.device.queue.submit([pending ?? record()]);
    pending = null;
    return { method: "submitted", gpuMilliseconds: null, wallMilliseconds: 0 };
  };
  const stream = value => { stream.assertConsumed(); on = value; };
  stream.assertConsumed = () => {
    if (pending) throw Error("Unconsumed inference buffer");
  };
  // Only for frames with a fixed dispatch list and stable buffer bindings.
  stream.prepare = () => {
    stream.assertConsumed();
    if (!on || !net.validated || net.recorder.profiling) throw Error("Cannot prepare inference");
    pending = record();
  };
  return stream;
}
