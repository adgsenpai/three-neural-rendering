import { launch } from "./probe.mjs";
const b = await launch();
try {
  const p = await b.newPage();
  await p.route("**/*", (r) =>
    r.fulfill({ contentType: "text/html", body: "<body></body>" }),
  );
  await p.goto("http://127.0.0.1/");
  const result = await p.evaluate(async () => {
    const a = await navigator.gpu.requestAdapter();
    const m = "chromium-experimental-subgroup-matrix";
    const d = await a.requestDevice({
      requiredFeatures: [m, "shader-f16", "subgroups"],
    });
    const shader = d.createShaderModule({
      code: `
 enable chromium_experimental_subgroup_matrix;
 enable f16;
 enable subgroups;
 @group(0) @binding(0) var<storage,read> a:array<f16>;
 @group(0) @binding(1) var<storage,read> b:array<f16>;
 @group(0) @binding(2) var<storage,read_write> c:array<f32>;
 @compute @workgroup_size(32) fn main(@builtin(workgroup_id) g:vec3u){
 let row=g.y*16u;
 let col=g.x*16u;
 var acc=subgroup_matrix_result<f32,16,16>();
 for(var k=0u;k<256u;k+=16u){
 let x=subgroupMatrixLoad<subgroup_matrix_left<f16,16,16>>(&a,row*256u+k,false,256u);
 let y=subgroupMatrixLoad<subgroup_matrix_right<f16,16,16>>(&b,k*256u+col,false,256u);
 acc=subgroupMatrixMultiplyAccumulate(x,y,acc);
 }
 subgroupMatrixStore(&c,row*256u+col,acc,false,256u);
 }`,
    });
    const errors = (await shader.getCompilationInfo()).messages;
    if (errors.some((e) => e.type === "error"))
      throw Error(errors.map((e) => e.message).join(" "));
    const pipe = await d.createComputePipelineAsync({
      layout: "auto",
      compute: { module: shader, entryPoint: "main" },
    });
    const n = 256 * 256;
    const buffers = [2, 2, 4].map((k) =>
      d.createBuffer({
        size: n * k,
        usage:
          GPUBufferUsage.STORAGE |
          GPUBufferUsage.COPY_DST |
          GPUBufferUsage.COPY_SRC,
      }),
    );
    const x = Float16Array.from(
        { length: n },
        (_, i) => (((i * 7) % 17) - 8) / 8,
      ),
      y = Float16Array.from(
        { length: n },
        (_, i) => (((i * 13) % 23) - 11) / 16,
      );
    d.queue.writeBuffer(buffers[0], 0, x);
    d.queue.writeBuffer(buffers[1], 0, y);
    const group = d.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({
        binding,
        resource: { buffer },
      })),
    });
    const read = d.createBuffer({
      size: n * 4,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const times = [];
    for (let i = -2; i < 10; i++) {
      const enc = d.createCommandEncoder(),
        pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, group);
      for (let k = 0; k < 64; k++) pass.dispatchWorkgroups(16, 16);
      pass.end();
      if (i === 9) enc.copyBufferToBuffer(buffers[2], 0, read, 0, n * 4);
      const t = performance.now();
      d.queue.submit([enc.finish()]);
      await d.queue.onSubmittedWorkDone();
      if (i >= 0) times.push((performance.now() - t) / 64);
    }
    await read.mapAsync(GPUMapMode.READ);
    const z = new Float32Array(read.getMappedRange());
    let maxError = 0;
    for (let i = 0; i < n; i++) {
      let v = 0;
      for (let k = 0; k < 256; k++)
        v += x[(i & ~255) + k] * y[256 * k + (i & 255)];
      maxError = Math.max(Math.abs(z[i] - v), maxError);
    }
    if (maxError !== 0) throw Error("matrix mismatch " + maxError);
    return {
      vendor: a.info.vendor,
      arch: a.info.architecture,
      maxError,
      times,
    };
  });
  console.log(JSON.stringify(result));
} finally {
  await b.close();
}
