// Benchmark only, pinned Three.js WebGPU backend. Keep separate compute passes
// so the input storage writes precede the network reads in the same encoder.
export function joinInput(renderer, pass, backend) {
  const gpu = renderer.backend, net = backend.network;
  const finish = gpu.finishCompute, run = backend.run;
  const inputs = new Set(pass.frame.kernels.inputFeatures.map(k => k.node));
  let pending = false, count = 0;
  function combined(group) {
    if (!inputs.has(group) || !net.validated || net.recorder.profiling)
      return finish.call(this, group);
    if (pending) throw Error("Unconsumed input submission");
    const {passEncoderGPU, cmdEncoderGPU} = this.get(group);
    passEncoderGPU.end();
    net.recorder.encode(cmdEncoderGPU);
    this.device.queue.submit([cmdEncoderGPU.finish()]);
    pending = true;
  }
  async function consume(options = {}) {
    if (!pending) return run.call(this, options);
    pending = false;
    if (options.until !== undefined) throw Error("Joined frames require the complete graph");
    count++;
    return {method:"submitted", gpuMilliseconds:null, wallMilliseconds:0};
  }
  return {
    set(enabled) {
      if (pending) throw Error("Input submission still pending");
      gpu.finishCompute = enabled ? combined : finish;
      backend.run = enabled ? consume : run;
    },
    get count() { return count; }
  };
}
