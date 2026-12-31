import { SHADERS } from "./upstream/packages/three-dlss-nr/vendor/opendlss-nr/shaders.js";
import { NR_RAISED_LIMITS } from "./upstream/packages/three-dlss-nr/src/device.ts";
export async function matrixDevice(a) {
  const requiredFeatures = [
    "timestamp-query",
    "shader-f16",
    "subgroups",
    "chromium-experimental-subgroup-matrix",
  ];
  if (!requiredFeatures.every((f) => a.features.has(f)))
    throw Error("Missing subgroup or timestamp support");
  const device = await a.requestDevice({
    requiredFeatures,
    requiredLimits: Object.fromEntries(
      NR_RAISED_LIMITS.map((k) => [k, a.limits[k]]),
    ),
  });
  const info = device.adapterInfo;
  if (
    info.vendor !== "nvidia" ||
    info.subgroupMinSize !== 32 ||
    info.subgroupMaxSize !== 32 ||
    !info.subgroupMatrixConfigs.some(
      (c) =>
        c.M === 16 &&
        c.N === 8 &&
        c.K === 8 &&
        c.componentType === "f16" &&
        c.resultComponentType === "f16",
    )
  )
    throw Error("Need 32-lane NVIDIA 16x8x8 FP16");
  return device;
}
function source(head) {
  const k = head ? 32 : 16,
    n = head ? 16 : 32;
  return `enable chromium_experimental_subgroup_matrix;
enable subgroups;
enable f16;
${SHADERS["numerics.wgsl"]}
@group(0) @binding(1) var<storage,read> x:array<f16>;
@group(0) @binding(2) var<storage,read> w:array<f16>;
@group(0) @binding(5) var<storage,read_write> e4:array<u32>;
@group(0) @binding(6) var<storage,read_write> halves:array<u32>;
@group(0) @binding(7) var<storage,read_write> output:array<f32>;
var<workgroup> tile:array<f16,128>;
@compute @workgroup_size(32) fn project(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
 let row=g.x*16u;
 let col=g.y*8u;
 var acc=subgroup_matrix_result<f16,8,16>();
 for(var i=0u;i<${k}u;i+=8u){
 let a=subgroupMatrixLoad<subgroup_matrix_left<f16,8,16>>(&x,row*${k}u+i,false,${k}u);
 let b=subgroupMatrixLoad<subgroup_matrix_right<f16,8,8>>(&w,i*${n}u+col,false,${n}u);
 acc=subgroupMatrixMultiplyAccumulate(a,b,acc);
 }
 subgroupMatrixStore(&tile,0u,acc,false,8u);
 workgroupBarrier();
 ${
   head
     ? `let r=lane/2u;
 let c=(lane%2u)*2u;
 let dst=(row+r)*4u+c;
 output[dst]=f32(tile[r*8u+c]);
 output[dst+1u]=f32(tile[r*8u+c+1u]);`
     : `
 let dst=(row+lane/2u)*32u+col+(lane%2u)*4u;
 let p=lane*4u;
 let ab=bitcast<u32>(vec2h(tile[p],tile[p+1u]));
 let cd=bitcast<u32>(vec2h(tile[p+2u],tile[p+3u]));
 halves[dst/2u]=ab;
 halves[dst/2u+1u]=cd;
 e4[dst/4u]=encode_e4m3(ab&65535u)|(encode_e4m3(ab>>16u)<<8u)|(encode_e4m3(cd&65535u)<<16u)|(encode_e4m3(cd>>16u)<<24u);`
 }
}`;
}
export async function projections(backend) {
  const net = backend.network,
    d = net.device,
    rows = backend.geometry.fullRows;
  if (!Number.isInteger(rows / 16) || rows / 16 > 65535)
    throw Error("Unsupported grid");
  const pairs = [];
  for (const head of [false, true]) {
    const original = net.recorder.passes.find(
      (x) =>
        x.label === (head ? "head" : "input adapter") &&
        x.entryPoint === "gemm_f16",
    );
    if (!original) throw Error("Unexpected graph");
    const module = d.createShaderModule({ code: source(head) });
    const problems = (await module.getCompilationInfo()).messages.filter(
      (x) => x.type === "error",
    );
    if (problems.length) throw Error(problems.map((x) => x.message).join(" "));
    const pipeline = await d.createComputePipelineAsync({
      layout: net.kernels.pipelineLayout,
      compute: { module, entryPoint: "project" },
    });
    pairs.push({
      original,
      base: { ...original },
      fast: { ...original, pipeline, x: rows / 16, y: head ? 1 : 4, z: 1 },
    });
  }
  return {
    pairs,
    set(mask) {
      pairs.forEach(({ original, base, fast }, i) =>
        Object.assign(original, mask & (1 << i) ? fast : base),
      );
    },
  };
}
