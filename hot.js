// Designed for the pinned OpenDLSS-NR generator. Keep its tensor layout and output stages.
import { variantCode } from "./upstream/packages/three-dlss-nr/vendor/opendlss-nr/src/matmul/variants.js";
import { windowAttentionCode } from "./upstream/packages/three-dlss-nr/vendor/opendlss-nr/src/window/variants.js";
import { SHADERS } from "./upstream/packages/three-dlss-nr/vendor/opendlss-nr/shaders.js";
function splice(s, start, end, body) {
  const a = s.indexOf(start),
    b = s.indexOf(end, a + 1);
  if (a < 0 || b < a) throw Error("Unexpected upstream kernel: " + start);
  return s.slice(0, a) + body + "\n" + s.slice(b);
}
export function gemmCode(variant) {
  const stride = variant.output === "half" ? 2 : 4;
  const index = `(local_id.y*${8 / stride}u+i/${stride}u)*32u+local_id.x*${stride}u+i%${stride}u`;
  let s = variantCode({ ...variant, tile128: true });
  s = splice(
    s,
    "fn maximum_half_exponent",
    "@compute",
    `
 var<workgroup> leftTile:array<f16,1024>;
 var<workgroup> rightTile:array<f16,1024>;
 var<workgroup> priorTile:array<f16,1024>;
 var<workgroup> resultTile:array<f16,1024>;`,
  );
  const nx = 32 / stride;
  s = s
    .replace(/@workgroup_size\(\d+, \d+, 1\)/, "@workgroup_size(32, 4, 1)")
    .replace("@builtin(local_invocation_id) local_id: vec3<u32>,", "")
    .replace(
      "if (params.rows == 0u)",
      `let local_id=vec3u(local_index % ${nx}u,local_index / ${nx}u,0u); if (params.rows == 0u)`,
    );
  s = s.replace("fn main(", "fn main(@builtin(subgroup_id) warp:u32,");
  s = splice(
    s,
    "tile_a[tile_index] = loaded_a;",
    "let partition_width = select(",
    `
 for(var i=0u;i<4u;i++){
 leftTile[tile_index*4u+i]=loaded_a[i]*0.25h;
 rightTile[tile_index*4u+i]=loaded_b[i]*0.25h;
 }
 }
 for(var i=0u;i<8u;i++){priorTile[${index}]=f16(sums[i]);}
 workgroupBarrier();
 let row=(warp/2u)*16u;
 let col=(warp%2u)*16u;
 var accum=subgroupMatrixLoad<subgroup_matrix_result<f16,16,16>>(&priorTile,row*32u+col,false,32u);
 for(var i=0u;i<32u;i+=16u){
 let a=subgroupMatrixLoad<subgroup_matrix_left<f16,16,16>>(&leftTile,row*32u+i,false,32u);
 let b=subgroupMatrixLoad<subgroup_matrix_right<f16,16,16>>(&rightTile,col*32u+i,true,32u);
 accum=subgroupMatrixMultiplyAccumulate(a,b,accum);
 }
 subgroupMatrixStore(&resultTile,row*32u+col,accum,false,32u);
 workgroupBarrier();
 for(var i=0u;i<8u;i++){sums[i]=f32(resultTile[${index}]);}
 `,
  );
  return (
    "enable chromium_experimental_subgroup_matrix; enable subgroups;\n" + s
  );
}
export function windowCode() {
  let s = windowAttentionCode();
  s = splice(
    s,
    "fn tiled_qk_0",
    "fn tiled_score",
    `
 fn tiled_qk(query:u32,key:u32,start:u32,accumulator:f32)->f32{
 var sum=accumulator;
 for(var i=0u;i<4u;i++){
 let c=start/4u+i;
 sum+=dot(vec4f(vector_q[query*8u+c]),vec4f(vector_k[key*9u+c]));
 }
 return f32(f16(sum));
 }`,
  );
  s = splice(
    s,
    "fn tiled_value_0",
    "@compute",
    `
 fn tiled_value(query:u32,component:u32,start:u32,accumulator:f32)->f32{
 var sum=accumulator;
 for(var i=0u;i<4u;i++){
 let c=start/4u+i;
 sum+=dot(vec4f(vector_scores[query*16u+c]),vec4f(vector_v[component*17u+c]))*0.0625;
 }
 return f32(f16(sum));
 }`,
  );
  return (
    "enable f16;\n" +
    SHADERS["numerics.wgsl"] +
    "\n" +
    s.replace(/^\s*packed_(scores|k)\[linear\] = .*;$/gm, "")
  );
}
export async function hotKernels(backend, experiment = null) {
  const net = backend.network,
    d = net.device;
  if (
    !d.adapterInfo.subgroupMatrixConfigs.some(
      (c) =>
        c.M === 16 &&
        c.N === 16 &&
        c.K === 16 &&
        c.componentType === "f16" &&
        c.resultComponentType === "f16",
    )
  )
    throw Error("Missing 16x16x16 f16 matrix");
  const cache = new Map(),
    modules = new Map(),
    items = [];
  for (const item of net.recorder.passes) {
    const kind = item.entryPoint;
    if (!["gemm_fp8", "window_attend"].includes(kind)) continue;
    const p = net.recorder.params[item.index];
    const gemm = kind === "gemm_fp8";
    let constants, key, variant;
    if (gemm) {
      const [rows, k, n, offset, bias, flags, wn, , on, , ic, batches] = p;
      const output = item.buffers[7] ? "dual" : flags & 32 ? "e4" : "half";
      variant = {
        output,
        residual: flags & 2 && !(flags & 262144) ? "half" : "e4",
        batched: batches > 1 || ic !== k,
      };
      if (k % 32 || n % 32 || flags & (2048 | 4096))
        throw Error("Unexpected projection shape");
      constants = {
        MATMUL_FLAGS: flags,
        MATMUL_ROWS: rows,
        MATMUL_K: k,
        MATMUL_N: n,
        LAYOUT_WEIGHT_BYTE_OFFSET: offset,
        LAYOUT_BIAS_BYTE_OFFSET: bias,
        LAYOUT_WEIGHT_MATRIX_CHANNELS: wn,
        LAYOUT_WEIGHT_COLUMN_OFFSET: 0,
        LAYOUT_OUTPUT_MATRIX_CHANNELS: on,
        LAYOUT_OUTPUT_COLUMN_OFFSET: 0,
        ...(variant.batched ? { LAYOUT_INPUT_MATRIX_CHANNELS: ic } : {}),
      };
      variant.retain = experiment?.eligible(k, flags) ?? false;
      key = JSON.stringify(variant);
    } else {
      key = "attention";
      constants = {
        WINDOW_WIDTH: p[2],
        WINDOW_HEIGHT: p[3],
        WINDOW_CHANNELS: p[4],
        WINDOW_SHIFT_X: p[5],
        WINDOW_SHIFT_Y: p[6],
        WINDOW_USE_RELATIVE_BIAS: p[7],
      };
    }
    if (!modules.has(key)) {
      let code = gemm ? gemmCode(variant) : windowCode();
      if (variant?.retain) code = experiment.retainAccumulator(code);
      modules.set(key, d.createShaderModule({ code }));
    }
    const id = key + JSON.stringify(constants);
    if (!cache.has(id))
      cache.set(
        id,
        d.createComputePipelineAsync({
          layout: gemm
            ? net.kernels.gemmPipelineLayout
            : net.kernels.pipelineLayout,
          compute: {
            module: modules.get(key),
            entryPoint: gemm ? "main" : "attend_window_tiled",
            constants,
          },
        }),
      );
    items.push({
      item,
      base: item.pipeline,
      fast: cache.get(id),
      bit: gemm ? 1 : 2,
    });
  }
  await Promise.all(
    items.map(async (x) => {
      x.fast = await x.fast;
    }),
  );
  return {
    counts: [1, 2].map((b) => items.filter((i) => i.bit === b).length),
    set(mask) {
      for (const x of items) x.item.pipeline = mask & x.bit ? x.fast : x.base;
    },
  };
}
