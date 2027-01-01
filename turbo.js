// Third generation kernels for the pinned OpenDLSS-NR graph. Same dispatch list, tensors and FP16 grouping as hot.js.
// 1. FP8 weights are expanded once at load into FP16 blocks in the order the matrix unit reads them.
// 2. FP8 activations become FP16 by moving bits. The missing factor 2^8 is stored in the weights.
// 3. Accumulators stay in subgroup matrices for the whole product.
// 4. Window attention handles a whole 8x8 window per workgroup with subgroup matrices.
import { SHADERS } from "./upstream/packages/three-dlss-nr/vendor/opendlss-nr/shaders.js";
const HEAD = `enable f16; enable subgroups; enable chromium_experimental_subgroup_matrix;
alias L=subgroup_matrix_left<f16,16,16>; alias R=subgroup_matrix_right<f16,16,16>; alias A=subgroup_matrix_result<f16,16,16>;
`;
// FP8 codes as FP16 bits, value * 2^-8.
const UNPACK = `
fn unpack(v:u32)->vec4h{
 let e=bitcast<vec2h>(((v&0x007f007fu)<<7u)|((v&0x00800080u)<<8u));
 let u=v>>8u;
 let d=bitcast<vec2h>(((u&0x007f007fu)<<7u)|((u&0x00800080u)<<8u));
 return vec4h(e.x,d.x,e.y,d.y);
}`;
const QUANT = `
fn e4(v:vec4f)->u32{
 let m=min(abs(v),vec4f(448.0)); let b=bitcast<vec4u>(m);
 let n=((b+0x7ffffu+((b>>vec4u(20u))&vec4u(1u)))>>vec4u(20u))-960u;
 let c=select(n,vec4u(round(m*512.0)),m<vec4f(0.015625))|((bitcast<vec4u>(v)>>vec4u(24u))&vec4u(128u));
 return c.x|(c.y<<8u)|(c.z<<16u)|(c.w<<24u);
}
fn q4(v:vec4h)->vec4h{
 let f=vec4f(v); let m=min(abs(f),vec4f(448.0)); let b=bitcast<vec4u>(m);
 let n=bitcast<vec4f>((b+0x7ffffu+((b>>vec4u(20u))&vec4u(1u)))&vec4u(0xfff00000u));
 return vec4h(select(n,round(m*512.0)*0.001953125,m<vec4f(0.015625))*sign(f));
}`;
const range = (n) => Array.from({ length: n }, (_, i) => i);

// K, N, rows, batches, broadcast, silu, residual ("e4" | "half" | null), output ("e4" | "half" | "dual"),
// inCh, outCh, partition. Tuning: R x C outputs per workgroup, r x c blocks of 16 per subgroup.
export function gemmCode(o) {
  const { K, N, rows, outCh, inCh, R, C, r, c } = o;
  // A partitioned sum is a set of independent spans of K: one subgroup per span, added at the end in order.
  const parts = o.partition ? K / o.partition : 1, span = K / parts;
  const warps = (R / 16 / r) * (C / 16 / c) * parts,
    lanes = warps * 32,
    across = C / 16 / c;
  // Each partition traverses K in order. A shorter staging buffer adds
  // barriers but leaves space for more resident workgroups.
  const limit = Math.min(span, 8192 / R / parts, o.maxChunk ?? Infinity);
  if (limit < 16 || limit % 16) throw Error("Invalid matrix staging width");
  const chunk = span % limit === 0 ? limit : 32;
  const words = (R * chunk) / 4;
  const direct = o.output === "half" && !o.residual && parts === 1,
    each = (f) =>
      range(r)
        .flatMap((i) => range(c).map((j) => f(i, j)))
        .join("\n");
  // Keep the packed layouts for any tile that would exceed the 32 KiB limit.
  const rowsPerGroup = R * parts;
  const extra = direct ? 8 : 16;
  const fits = rowsPerGroup * (chunk + (direct ? 0 : C) + extra) <= 16384;
  const inputStride = chunk + (fits && o.padGemm ? 8 : 0);
  const outputStride = C + (fits && o.padGemm ? 8 : 0);
  const address = (width, pitch) => pitch === width ? "i*4u" : `i*4u+(i/${width / 4}u)*8u`;
  const at = (i, j) => `(rb+${i * 16}u)*${outputStride}u+cb+${j * 16}u`;
  const residual =
    o.residual === "e4"
      ? `unpack(skip[at/4u])*256.0h`
      : `vec4h(bitcast<vec2h>(skip[at/2u]),bitcast<vec2h>(skip[at/2u+1u]))`;
  return `${HEAD}${QUANT}${UNPACK}
@group(0) @binding(0) var<storage,read> x:array<u32>;
@group(0) @binding(1) var<storage,read> w:array<f16>;
@group(0) @binding(2) var<storage,read_write> y:array<${o.output === "half" ? "f16" : "u32"}>;
${o.residual ? "@group(0) @binding(3) var<storage,read> skip:array<u32>;" : ""}
${o.silu ? "@group(0) @binding(5) var<storage,read> table:array<u32>;\nfn look(h:u32)->u32{return (table[h>>2u]>>((h&3u)*8u))&255u;}" : ""}
${o.output === "dual" ? "@group(0) @binding(4) var<storage,read_write> raw:array<u32>;" : ""}
var<workgroup> a:array<f16,${R * inputStride * parts}>;
${direct ? "" : `var<workgroup> t:array<f16,${R * outputStride * parts}>;`}
@compute @workgroup_size(${lanes}) fn main(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32,@builtin(subgroup_id) warp:u32){
 let batch=g.x/${N / C}u; let col=(g.x%${N / C}u)*${C}u; let row=(g.y+g.z*65535u)*${R}u;
 let begin=${o.broadcast ? "0u" : `batch*${K}u`};
 let part=warp%${parts}u; let spot=warp/${parts}u;
 let rb=(spot/${across}u)*${16 * r}u; let cb=(spot%${across}u)*${16 * c}u;
 let wb=batch*${K * N}u+(col+cb)*${K}u;
 ${
   o.residual
     ? `for(var i=lane;i<${(R * C) / 4}u;i+=${lanes}u){
  let rr=i/${C / 4}u; let cc=(i%${C / 4}u)*4u; let at=(row+rr)*${outCh}u+col+cc;
  var v=vec4h(0);
  if(row+rr<${rows}u){let s=${K * N * o.batches}u+col+cc; v=vec4h(vec4f(${residual})*vec4f(vec4h(w[s],w[s+1u],w[s+2u],w[s+3u])));}
  let p=${address(C, outputStride)}; t[p]=v.x; t[p+1u]=v.y; t[p+2u]=v.z; t[p+3u]=v.w;
 }`
     : ""
 }
 ${each((i, j) => `var s${i}${j}=A();`)}
 for(var base=0u;base<${span}u;base+=${chunk}u){
  ${chunk < span ? "if(base>0u){workgroupBarrier();}" : ""}
  for(var i=lane;i<${words * parts}u;i+=${lanes}u){
   let j=i%${words}u; let first=(i/${words}u)*${span}u+base;
   let v=unpack(x[((row+j/${chunk / 4}u)*${inCh}u+begin+first)/4u+j%${chunk / 4}u]);
   let p=${address(chunk, inputStride)}; a[p]=v.x; a[p+1u]=v.y; a[p+2u]=v.z; a[p+3u]=v.w;
  }
  workgroupBarrier();
  ${o.residual ? `if(base==0u&&part==0u){${each((i, j) => `s${i}${j}=subgroupMatrixLoad<A>(&t,${at(i, j)},false,${outputStride}u);`)}}` : ""}
  for(var k=0u;k<${chunk}u;k+=16u){
   ${range(r)
     .map(
       (i) =>
         `let a${i}=subgroupMatrixLoad<L>(&a,part*${R * inputStride}u+(rb+${i * 16}u)*${inputStride}u+k,false,${inputStride}u);`,
     )
     .join("\n")}
   ${range(c)
     .map(
       (j) =>
         `let b${j}=subgroupMatrixLoad<R>(&w,wb+${j * 16 * K}u+(part*${span}u+base+k)*16u,false,16u);`,
     )
     .join("\n")}
   ${each((i, j) => `s${i}${j}=subgroupMatrixMultiplyAccumulate(a${i},b${j},s${i}${j});`)}
  }
 }
 ${
   direct
     ? each(
         (i, j) =>
           `subgroupMatrixStore(&y,(row+rb+${i * 16}u)*${outCh}u+batch*${N}u+col+cb+${j * 16}u,s${i}${j},false,${outCh}u);`,
       )
     : `workgroupBarrier();
 ${each((i, j) => `subgroupMatrixStore(&t,part*${R * outputStride}u+${at(i, j)},s${i}${j},false,${outputStride}u);`)}
 workgroupBarrier();
 for(var i=lane;i<${(R * C) / 4}u;i+=${lanes}u){
  let rr=row+i/${C / 4}u; if(rr>=${rows}u){continue;}
  let at=rr*${outCh}u+batch*${N}u+col+(i%${C / 4}u)*4u; let p=${address(C, outputStride)};
  var h=vec4h(t[p],t[p+1u],t[p+2u],t[p+3u]);
  ${parts > 1 ? `for(var q=1u;q<${parts}u;q++){let z=p+q*${R * outputStride}u; h=h+vec4h(t[z],t[z+1u],t[z+2u],t[z+3u]);}` : ""}
  ${
    o.output === "half"
      ? "y[at]=h.x; y[at+1u]=h.y; y[at+2u]=h.z; y[at+3u]=h.w;"
      : `${
          o.silu && !o.math
            ? "let u=bitcast<vec2u>(h); y[at/4u]=look(u.x&65535u)|(look(u.x>>16u)<<8u)|(look(u.y&65535u)<<16u)|(look(u.y>>16u)<<24u);"
            : `var v=vec4f(h);
  ${o.silu ? "let bounded=clamp(v,vec4f(-4.0),vec4f(4.0)); let inner=vec4f(vec4h(-0.055908203125*abs(bounded)+0.447265625)); v=vec4f(vec4h(v*vec4f(vec4h(bounded*inner+0.89453125))));" : ""}
  y[at/4u]=e4(v);`
        }
  ${o.output === "dual" ? "raw[at/2u]=bitcast<u32>(h.xy); raw[at/2u+1u]=bitcast<u32>(h.zw);" : ""}`
  }
 }`
 }
}`;
}

// The stored fragment order becomes [batch][n tile][k tile][16 k][16 n]. k follows the activation byte order.
const EXPAND = `${SHADERS["numerics.wgsl"]}
override K:u32=32u; override N:u32=32u; override BATCHES:u32=1u; override OFFSET:u32=0u; override AUX:u32=0u; override AUXN:u32=0u; override CH:u32=32u;
@group(0) @binding(0) var<storage,read> model:array<u32>;
@group(0) @binding(1) var<storage,read_write> w:array<u32>;
fn stored(k:u32,n:u32)->u32{
 let g=n&15u; let lane=((g&7u)<<2u)|((k&15u)>>2u); let byte=((g>>3u)<<3u)|(((k&31u)>>4u)<<2u)|(k&3u);
 return (k>>5u)*CH*32u+(n>>7u)*4096u+((n&127u)>>6u)*2048u+((n&63u)>>4u)*512u+lane*16u+byte;
}
fn weight(i:u32)->f32{
 let batch=i/(K*N); let r=i%(K*N); let nt=r/(K*16u); let kt=(r%(K*16u))/256u; let p=(r%256u)/16u; let n=nt*16u+r%16u;
 let k=kt*16u+((p&1u)|((p&2u)<<1u)|((p&4u)<<1u)|((p&8u)>>2u));
 let at=OFFSET+batch*K*CH+stored(k,n);
 return decode_e4m3((model[at/4u]>>((at%4u)*8u))&255u)*256.0;
}
fn aux(c:u32)->u32{let h=AUX/2u+c; return (model[h/2u]>>((h%2u)*16u))&65535u;}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3u){
 let i=(id.y*65535u*256u+id.x)*2u; let total=K*N*BATCHES;
 if(i<total){w[i/2u]=pack2x16float(vec2f(weight(i),weight(i+1u)));}
 else if(i<total+AUXN){w[i/2u]=aux(i-total)|(aux(i-total+1u)<<16u);}
}`;

export function padWindow({ fullWidth, fullHeight }, width, height, channels, full, half, quarter = false, eighth = false) {
  if (channels === 128) return eighth && width * 8 === fullWidth && height * 8 === fullHeight;
  if (channels === 64) return quarter && width * 4 === fullWidth && height * 4 === fullHeight;
  return channels === 32 && (
    (full && width === fullWidth && height === fullHeight) ||
    (half && width * 2 === fullWidth && height * 2 === fullHeight)
  );
}

export function windowCode({ width, height, channels, sx, sy, pad = false, padQkv = false }) {
  // Offset successive score rows by four extra 32-bit words during normalization.
  const pitch = pad ? 72 : 64;
  const stride = padQkv ? 40 : 32;
  const tile = 16 * stride;
  return `${HEAD}${QUANT}
@group(0) @binding(0) var<storage,read> qkv:array<vec4h>;
@group(0) @binding(1) var<storage,read> scales:array<f32>;
@group(0) @binding(2) var<storage,read> prior:array<f16>;
@group(0) @binding(3) var<storage,read_write> y:array<u32>;
var<workgroup> q:array<f16,${64 * stride}>; var<workgroup> k:array<f16,${64 * stride}>; var<workgroup> v:array<f16,${64 * stride}>; var<workgroup> s:array<f16,${64 * pitch}>;
fn tiled(t:u32)->u32{let x=t&7u; let y=t>>3u; return (y>>2u)*32u+(x>>2u)*16u+(y&3u)*4u+(x&3u);}
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) g:vec3u,@builtin(subgroup_id) warp:u32,@builtin(subgroup_invocation_id) inv:u32){
 let lane=warp*32u+inv; let window=g.y+g.z*65535u;
 let wx=i32((window%${Math.ceil((width + sx) / 8)}u)*8u)-${sx}; let wy=i32((window/${Math.ceil((width + sx) / 8)}u)*8u)-${sy};
 let token=lane%64u; let tx=wx+i32(token%8u); let ty=wy+i32(token/8u);
 let inside=tx>=0&&ty>=0&&tx<${width}&&ty<${height};
 let pos=u32(ty*${width}+tx); let key=lane>=64u;
 {
  var n:array<vec4h,8>; var val:array<vec4h,4>;
  if(inside){
   let base=pos*${(channels * 3) / 4}u+g.x*24u+select(0u,8u,key);
   for(var i=0u;i<8u;i++){n[i]=qkv[base+i];}
   let z0=vec4h(fma(vec4f(n[0]),vec4f(n[0]),vec4f(n[4]*n[4])))+vec4h(fma(vec4f(n[2]),vec4f(n[2]),vec4f(n[6]*n[6])));
   let z1=vec4h(fma(vec4f(n[1]),vec4f(n[1]),vec4f(n[5]*n[5])))+vec4h(fma(vec4f(n[3]),vec4f(n[3]),vec4f(n[7]*n[7])));
   let z=z0+z1; let z2=z.xy+z.zw; let norm=f16(1.0/sqrt(f32(z2.x+z2.y)));
   let scale=f16(scales[g.x]);
   for(var i=0u;i<8u;i++){var e=n[i]*norm; if(!key){e=e*scale;} n[i]=q4(e);}
   let vb=pos*${(channels * 3) / 4}u+g.x*24u+16u+select(0u,4u,key);
   for(var i=0u;i<4u;i++){val[i]=q4(qkv[vb+i]);}
  }
  let at=tiled(token)*${stride}u;
  for(var i=0u;i<8u;i++){let e=n[i]; let p=i*4u;
   if(key){k[at+p]=e.x;k[at+p+1u]=e.y;k[at+p+2u]=e.z;k[at+p+3u]=e.w;}
   else{let o=token*${stride}u+p; q[o]=e.x;q[o+1u]=e.y;q[o+2u]=e.z;q[o+3u]=e.w;}}
  for(var i=0u;i<4u;i++){let e=val[i]; let o=at+select(0u,16u,key)+i*4u; v[o]=e.x;v[o+1u]=e.y;v[o+2u]=e.z;v[o+3u]=e.w;}
 }
 workgroupBarrier();
 {
  let q0=subgroupMatrixLoad<L>(&q,warp*${tile}u,false,${stride}u); let q1=subgroupMatrixLoad<L>(&q,warp*${tile}u+16u,false,${stride}u);
  ${range(4)
    .map(
      (j) => `{
   var c=subgroupMatrixLoad<A>(&prior,(g.x*64u+warp*16u)*64u+${j * 16}u,false,64u);
   c=subgroupMatrixMultiplyAccumulate(q0,subgroupMatrixLoad<R>(&k,${j * tile}u,true,${stride}u),c);
   c=subgroupMatrixMultiplyAccumulate(q1,subgroupMatrixLoad<R>(&k,${j * tile + 16}u,true,${stride}u),c);
   subgroupMatrixStore(&s,warp*${16 * pitch}u+${j * 16}u,c,false,${pitch}u);}`,
    )
    .join("\n")}
 }
 workgroupBarrier();
 { // Two lanes per query: even and odd keys.
  let at=(lane/2u)*${pitch}u+lane%2u; var e:array<vec4h,8>;
  for(var i=0u;i<8u;i++){
   let p=at+i*8u; let h=vec4h(vec4f(vec4h(s[p],s[p+2u],s[p+4u],s[p+6u]))*0.044921875+1.30078125);
   let b=bitcast<vec2u>(clamp(h,vec4h(1.03125h),vec4h(1.5693359375h)));
   e[i]=bitcast<vec4h>(((b&vec2u(0x07ff07ffu))<<vec2u(5u))^vec2u(0x80008000u));
  }
  let z=(((e[0]+e[1])+(e[2]+e[3]))+(e[4]+e[5]))+(e[6]+e[7]);
  let part=((z.x+z.y)+z.z)+z.w; let other=subgroupShuffleXor(part,1u);
  let inverse=f16(1.0/f32(part+other));
  for(var i=0u;i<8u;i++){let p=at+i*8u; let n=q4(e[i]*inverse); s[p]=n.x;s[p+2u]=n.y;s[p+4u]=n.z;s[p+6u]=n.w;}
 }
 workgroupBarrier();
 {
  var c0=A(); var c1=A();
  for(var i=0u;i<4u;i++){
   let m=subgroupMatrixLoad<L>(&s,warp*${16 * pitch}u+i*16u,false,${pitch}u);
   c0=subgroupMatrixMultiplyAccumulate(m,subgroupMatrixLoad<R>(&v,i*${tile}u,false,${stride}u),c0);
   c1=subgroupMatrixMultiplyAccumulate(m,subgroupMatrixLoad<R>(&v,i*${tile}u+16u,false,${stride}u),c1);
  }
  subgroupMatrixStore(&q,warp*${tile}u,c0,false,${stride}u); subgroupMatrixStore(&q,warp*${tile}u+16u,c1,false,${stride}u);
 }
 workgroupBarrier();
 if(inside){
  let first=select(0u,16u,key);
  for(var i=0u;i<4u;i++){let p=token*${stride}u+first+i*4u; y[pos*${channels / 4}u+g.x*8u+first/4u+i]=e4(vec4f(vec4h(q[p],q[p+1u],q[p+2u],q[p+3u])));}
 }
}`;
}
// The global blocks: normalisation fused into the attention. 32 queries per workgroup, keys re-read from the raw QKV.
export function vitCode({ tokens, padded, channels }) {
  const lanes = 64, tiles = padded / 16;
  return `${HEAD}${QUANT}
@group(0) @binding(0) var<storage,read> qkv:array<vec4h>;
@group(0) @binding(1) var<storage,read> scales:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<u32>;
var<workgroup> q:array<f16,1024>; var<workgroup> k:array<f16,${padded * 32}>; var<workgroup> v:array<f16,${padded * 32}>; var<workgroup> s:array<f16,${padded * 32}>;
fn norm(n:array<vec4h,8>)->f16{
 var r:array<vec4h,4>;
 for(var i=0u;i<4u;i++){r[i]=vec4h(fma(vec4f(n[i]),vec4f(n[i]),vec4f(n[i+4u]*n[i+4u])));}
 let z=(r[0]+r[2])+(r[1]+r[3]); return f16(1.0/sqrt(f32((z.x+z.z)+(z.y+z.w))));
}
fn expo(h:vec4h)->vec4h{
 let a=clamp(vec4h(vec4f(h)*0.08953857421875+1.708984375),vec4h(1.439453125h),vec4h(1.9775390625h));
 return bitcast<vec4h>(((bitcast<vec2u>(a)&vec2u(0x0fff0fffu))<<vec2u(4u))^vec2u(0x40004000u));
}
@compute @workgroup_size(${lanes}) fn main(@builtin(workgroup_id) g:vec3u,@builtin(subgroup_id) warp:u32,@builtin(subgroup_invocation_id) inv:u32){
 let lane=warp*32u+inv; let first=g.y*32u; let scale=f16(scales[g.x]);
 for(var i=lane;i<${padded}u;i+=${lanes}u){
  var n:array<vec4h,8>; var e:array<vec4h,8>;
  if(i<${tokens}u){
   let base=i*${(channels * 3) / 4}u+g.x*24u;
   for(var j=0u;j<8u;j++){n[j]=qkv[base+8u+j];}
   let f=norm(n);
   for(var j=0u;j<8u;j++){n[j]=q4(n[j]*f); e[j]=q4(qkv[base+16u+j]);}
  }
  for(var j=0u;j<8u;j++){let p=i*32u+j*4u; let a=n[j]; let b=e[j];
   k[p]=a.x;k[p+1u]=a.y;k[p+2u]=a.z;k[p+3u]=a.w; v[p]=b.x;v[p+1u]=b.y;v[p+2u]=b.z;v[p+3u]=b.w;}
 }
 if(lane<32u){
  var n:array<vec4h,8>; let i=first+lane;
  if(i<${tokens}u){
   for(var j=0u;j<8u;j++){n[j]=qkv[i*${(channels * 3) / 4}u+g.x*24u+j];}
   let f=norm(n);
   for(var j=0u;j<8u;j++){n[j]=q4(((n[j]*f)*f16(sqrt(32.0)))*scale);}
  }
  for(var j=0u;j<8u;j++){let p=lane*32u+j*4u; let a=n[j]; q[p]=a.x;q[p+1u]=a.y;q[p+2u]=a.z;q[p+3u]=a.w;}
 }
 workgroupBarrier();
 {
  let q0=subgroupMatrixLoad<L>(&q,warp*512u,false,32u); let q1=subgroupMatrixLoad<L>(&q,warp*512u+16u,false,32u);
  for(var j=0u;j<${tiles}u;j++){
   var c=A();
   c=subgroupMatrixMultiplyAccumulate(q0,subgroupMatrixLoad<R>(&k,j*512u,true,32u),c);
   c=subgroupMatrixMultiplyAccumulate(q1,subgroupMatrixLoad<R>(&k,j*512u+16u,true,32u),c);
   subgroupMatrixStore(&s,warp*${padded * 16}u+j*16u,c,false,${padded}u);
  }
 }
 workgroupBarrier();
 // Two lanes per query. Sum in the reference order, then quantise the weights.
 let at=(lane/2u)*${padded}u+lane%2u; var total=0.0h;
 for(var b=0u;b<${padded}u;b+=64u){
  var e:array<vec4h,8>;
  for(var i=0u;i<8u;i++){let p=at+b+i*8u; e[i]=expo(vec4h(s[p],s[p+2u],s[p+4u],s[p+6u])); let n=q4(e[i]); s[p]=n.x;s[p+2u]=n.y;s[p+4u]=n.z;s[p+6u]=n.w;}
  let z=(((e[0]+e[1])+(e[2]+e[3]))+(e[4]+e[5]))+(e[6]+e[7]); let part=((z.x+z.y)+z.z)+z.w;
  total=total+(part+subgroupShuffleXor(part,1u));
 }
 ${padded > tokens ? `total=total-f16(f32(expo(vec4h(0)).x)*${padded - tokens}.0);` : ""}
 let inverse=1.0/f32(total);
 workgroupBarrier();
 {
  var c0=A(); var c1=A();
  for(var i=0u;i<${tiles}u;i++){
   let m=subgroupMatrixLoad<L>(&s,warp*${padded * 16}u+i*16u,false,${padded}u);
   c0=subgroupMatrixMultiplyAccumulate(m,subgroupMatrixLoad<R>(&v,i*512u,false,32u),c0);
   c1=subgroupMatrixMultiplyAccumulate(m,subgroupMatrixLoad<R>(&v,i*512u+16u,false,32u),c1);
  }
  workgroupBarrier();
  subgroupMatrixStore(&q,warp*512u,c0,false,32u); subgroupMatrixStore(&q,warp*512u+16u,c1,false,32u);
 }
 workgroupBarrier();
 let token=first+lane/2u; if(token>=${tokens}u){return;}
 let half=(lane%2u)*16u; let reciprocal=f32(f16(inverse));
 for(var i=0u;i<4u;i++){let p=(lane/2u)*32u+half+i*4u; y[token*${channels / 4}u+g.x*8u+half/4u+i]=e4(vec4f(vec4h(vec4f(vec4h(q[p],q[p+1u],q[p+2u],q[p+3u]))*reciprocal)));}
}`;
}
// The pooling and merge steps in native FP16. Same bytes as the reference, which emulates halves with integers.
export function opCode(name, { count, channels: ch, iw, ih, ow, auxA, auxB, dual }) {
  const publish = `y[i]=e4(vec4f(v));${dual ? " raw[i]=v;" : ""}`;
  const near = `let at=(((pixel/${ow}u)>>1u)*${iw}u+((pixel%${ow}u)>>1u))*${ch / 4}u+c;`;
  const body = {
    downsample: `let sx=(pixel%${ow}u)*2u; let sy=(pixel/${ow}u)*2u; var v=vec4h(0);
 if(sx+1u<${iw}u&&sy+1u<${ih}u){let p=(sy*${iw}u+sx)*${ch / 4}u+c; let d=${(iw * ch) / 4}u;
 v=((a[p]+a[p+${ch / 4}u])+(a[p+d]+a[p+d+${ch / 4}u]))*0.25h;}`,
    upsample_residual: `${near} let v=vec4h(vec4f(a[at])+vec4f(unpack(b[i])*256.0h)*vec4f(aux[c+${auxA / 4}u]));`,
    post_blend: `${near} let u=vec4h(vec4f(unpack(a[at])*256.0h)*vec4f(aux[c+${auxA / 4}u])); let v=vec4h(vec4f(u)+vec4f(unpack(b[i])*256.0h)*vec4f(aux[c+${auxB / 4}u]));`,
  }[name];
  return `enable f16;${QUANT}${UNPACK}
@group(0) @binding(0) var<storage,read> a:array<${name === "post_blend" ? "u32" : "vec4h"}>;
${name === "downsample" ? "" : "@group(0) @binding(1) var<storage,read> b:array<u32>; @group(0) @binding(2) var<storage,read> aux:array<vec4h>;"}
@group(0) @binding(3) var<storage,read_write> y:array<u32>;
${dual ? "@group(0) @binding(4) var<storage,read_write> raw:array<vec4h>;" : ""}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u){
 let i=id.y*4194240u+id.x; if(i>=${count / 4}u){return;}
 let pixel=i/${ch / 4}u; let c=i%${ch / 4}u; ${body} ${publish}
}`;
}
const PRIOR = `enable f16;
@group(0) @binding(0) var<storage,read> model:array<vec2h>;
@group(0) @binding(1) var<storage,read_write> w:array<vec2h>;
fn natural(t:u32)->u32{let b=t>>4u; let i=t&15u; return ((b>>1u)*4u+(i>>2u))*8u+(b&1u)*4u+(i&3u);}
@compute @workgroup_size(256) fn main(@builtin(global_invocation_id) id:vec3u){
 if(id.x>=arrayLength(&w)){return;}
 let i=id.x*2u; w[id.x]=model[(i/64u*64u+natural(i%64u))/2u];
}`;

// Do not let the matrix unit read activations directly from storage: see "What failed" in SPEED.md.
const PARTITION = [
  [8192, 1024],
  [16384, 512],
  [32768, 256],
];
export function shapeOf(p, item) {
  const [rows, K, N, offset, aux, flags, ch, , outCh, , inCh, batches] = p;
  return {
    rows, K, N, offset, aux, ch, outCh, inCh, batches,
    broadcast: !!(flags & 131072),
    silu: !!(flags & 4),
    residual: flags & 2 ? (flags & 262144 ? "e4" : "half") : null,
    output: item.buffers[7] ? "dual" : flags & 32 ? "e4" : "half",
    partition: PARTITION.find(([f, k]) => flags & f && k < K)?.[1] ?? 0,
  };
}
// Tile sizes measured fastest on the RTX 5060 Laptop, per projection shape. See SPEED.md.
export function tiling({ N, residual, partition, rows }) {
  const t = (R, C, r, c) => ({ R, C, r, c });
  if (N === 32) return t(16, 32, 1, 1);
  if (N % 64) return t(32, 32, 2, 1);
  if (N === 64) return residual ? t(32, 64, 2, 1) : t(16, 64, 1, 1);
  if (N % 128) return t(32, 64, 2, 2);
  if (partition && residual) return t(16, 64, 1, 2);
  if (residual) return rows < 200 ? t(16, 64, 1, 1) : t(16, 128, 1, 2);
  if (N >= 768) return t(16, 128, 1, 4);
  return N === 256 || N === 512 ? t(16, 128, 1, 2) : t(32, 128, 2, 2);
}

// The pinned backend waits for the GPU twice in the middle of every frame, for its timings. This submits and goes on.
export function streamFrames(backend) {
  const run = backend.run.bind(backend), net = backend.network;
  let on = false;
  backend.run = async (options = {}) => {
    if (!on || !net.validated || options.until !== undefined) return run(options);
    const encoder = net.device.createCommandEncoder({ label: "nr frame" });
    net.recorder.encode(encoder);
    net.device.queue.submit([encoder.finish()]);
    return { method: "submitted", gpuMilliseconds: null, wallMilliseconds: 0 };
  };
  return (value) => { on = value; };
}

// Let one workgroup share its activation tile across all QKV channels at
// the 32- and 64-channel layers. Use more subgroups on wider output projections.
function tunedTile(o) {
  if (!o.partition && !o.residual) {
    if (o.N === 96 || o.N === 192) return { R: 32, C: o.N, r: 2, c: 3 };
    if (o.N >= 768 && o.N % 128 === 0) return { R: 16, C: 128, r: 1, c: 2 };
  }
  return tiling(o);
}

export const tunedOptions = Object.freeze({
  fuse32: true, padAll: true, padQkv: true, padFusion: true,
  padGemm: true, tile: tunedTile, maxChunk: 64,
});

const caches = new WeakMap();
export async function turboKernels(backend, {
  fuse32 = false, splitOutput = false, padFusion = false,
  padScores = false, padHalf = false, padQuarter = false, padEighth = false,
  padAll = false, padQkv = false,
  padGemm = false, maxChunk, tile = tiling,
  kinds = ["gemm_fp8", "window_attend", "vit_attend", "downsample", "upsample_residual", "post_blend"],
} = {}) {
  const net = backend.network, d = net.device;
  if (!caches.has(d)) caches.set(d, new Map());
  const cache = caches.get(d);
  const once = (key, make) => {
    if (!cache.has(key)) cache.set(key, make());
    return cache.get(key);
  };
  const compile = (code, constants) =>
    once(code + JSON.stringify(constants ?? 0), async () => {
      const module = d.createShaderModule({ code });
      const bad = (await module.getCompilationInfo()).messages.find((m) => m.type === "error");
      if (bad) throw Error(`${bad.message} at ${code.split("\n")[bad.lineNum - 1]}`);
      return d.createComputePipelineAsync({
        layout: "auto",
        compute: { module, entryPoint: "main", constants },
      });
    });
  const group = (pipeline, buffers) =>
    d.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.flatMap((buffer, binding) => (buffer ? [{ binding, resource: { buffer } }] : [])),
    });
  const ids = (net.turboIds ??= new Map()), id = (b) => ids.get(b) ?? (ids.set(b, ids.size), ids.get(b));
  const owned = (net.turboBuffers ??= new Map());
  const derive = async (key, size, code, constants, source, groups) => {
    if (owned.has(key)) return owned.get(key);
    const buffer = d.createBuffer({ label: "turbo", size, usage: GPUBufferUsage.STORAGE });
    owned.set(key, buffer);
    const pipeline = await compile(code, constants);
    const encoder = d.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, group(pipeline, [source, buffer]));
    pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535)); pass.end();
    d.queue.submit([encoder.finish()]);
    return buffer;
  };
  const expanded = new Map();
  const items = (await Promise.all(
    net.recorder.passes.filter((i) => kinds.includes(i.entryPoint)).map(async (item) => {
      let b = item.buffers; const p = net.recorder.params[item.index];
      if (item.entryPoint === "gemm_fp8") {
        const o = shapeOf(p, item);
        Object.assign(o, tile(o));
        if (o.K % 32 || o.N % o.C || (o.residual && o.batches > 1)) throw Error("Unexpected projection shape");
        const auxN = o.residual ? o.N : 0, size = (o.K * o.N * o.batches + auxN) * 2;
        const weights = await derive(`${id(b[1])}/${o.offset}/${o.aux}/${size}`, size, EXPAND,
          { K: o.K, N: o.N, BATCHES: o.batches, OFFSET: o.offset, AUX: o.aux, AUXN: auxN, CH: o.ch }, b[1], Math.ceil(size / 1024));
        const { offset, aux, ch, ...shape } = o;
        if (fuse32) expanded.set(item, weights);
        shape.padGemm = padGemm;
        shape.maxChunk = maxChunk;
        const pipeline = await compile(gemmCode(shape)), tiles = Math.ceil(o.rows / o.R);
        return { item, kind: 1, pipeline, x: (o.N / o.C) * o.batches, y: Math.min(tiles, 65535), z: Math.ceil(tiles / 65535),
          bind: group(pipeline, [b[0], weights, b[2], b[3], b[7], o.silu && !o.math ? b[5] : null]) };
      }
      if (["downsample", "upsample_residual", "post_blend"].includes(item.entryPoint)) {
        const [count, channels, iw, ih, ow, , auxA, auxB] = p, dual = !!b[7], down = item.entryPoint === "downsample";
        const pipeline = await compile(opCode(item.entryPoint, { count, channels, iw, ih, ow, auxA, auxB, dual }));
        const n = Math.ceil(count / 256);
        return { item, kind: 4, pipeline, x: Math.min(n, 65535), y: Math.ceil(n / 65535), z: 1,
          bind: group(pipeline, [item.entryPoint === "post_blend" ? b[3] : b[2], down ? null : b[4], down ? null : b[8], b[6], dual ? b[7] : null]) };
      }
      if (item.entryPoint === "vit_attend") {
        // The quantised copy of QKV is no longer needed: its pass is skipped and this one reads the raw halves.
        const [tokens, heads, channels, padded] = p;
        const before = net.recorder.passes[net.recorder.passes.indexOf(item) - 1];
        if (before.entryPoint !== "vit_normalize" || padded > 128) return null;
        const pipeline = await compile(vitCode({ tokens, padded, channels }));
        return { item, kind: 4, pipeline, x: heads, y: Math.ceil(tokens / 32), z: 1, skip: before,
          bind: group(pipeline, [before.buffers[1], before.buffers[2], b[6]]) };
      }
      const [, heads, width, height, channels, sx, sy] = p;
      const prior = await derive(`prior/${id(b[3])}`, heads * 8192, PRIOR, undefined, b[3], heads * 8);
      const pad = padAll || padWindow(net.geometry, width, height, channels, padScores, padHalf, padQuarter, padEighth);
      const pipeline = await compile(windowCode({ width, height, channels, sx, sy, pad, padQkv }));
      const windows = Math.ceil((width + sx) / 8) * Math.ceil((height + sy) / 8);
      return { item, kind: 2, pipeline, x: heads, y: Math.min(windows, 65535), z: Math.ceil(windows / 65535),
        bind: group(pipeline, [b[1], b[2], prior, b[6]]) };
    }),
  )).filter(Boolean);
  if (fuse32) {
    const rec = net.recorder;
    let pairs = 0;
    for (const x of items) {
      if (x.kind !== 1) continue;
      const b = x.item, a = rec.passes[rec.passes.indexOf(b)-1];
      if (!expanded.has(a) || a.buffers[2] !== b.buffers[0]) continue;
      const u = shapeOf(rec.params[a.index],a), v = shapeOf(rec.params[b.index],b);
      if (u.K !== 32 || u.N !== 128 || v.K !== 128 || v.N !== 32 ||
          u.inCh !== 32 || u.outCh !== 128 || v.inCh !== 128 || v.outCh !== 32 ||
          u.rows !== v.rows || u.rows % 16 || u.rows/16 > 65535 ||
          u.batches !== 1 || v.batches !== 1 || !u.silu || v.silu ||
          u.residual || !v.residual || u.output !== "e4" || v.output !== "dual" ||
          u.partition || v.partition) continue;
      const pipeline = await compile(fused32Code(v.residual, splitOutput, padFusion));
      const bind = group(pipeline, [a.buffers[0], expanded.get(a), expanded.get(b),
        a.buffers[5], b.buffers[3], b.buffers[2], b.buffers[7]]);
      Object.assign(x, { pipeline, bind, skip:a, x:1, y:u.rows/16, z:1 });
      pairs++;
    }
    if (!pairs) throw Error("No eligible FP8 pairs");
    console.log("Fused FP8 pairs", pairs);
  }
  const base = new Map(items.map((x) => [x.item, { pipeline: x.item.pipeline, bindGroup: x.item.bindGroup, x: x.item.x, y: x.item.y, z: x.item.z }]));
  // Our bind groups carry no dynamic offset.
  const recorder = net.recorder;
  if (!recorder.turbo) {
    recorder.turbo = true;
    const encode = recorder.encode.bind(recorder);
    recorder.encode = (encoder) => {
      if (recorder.profiling || recorder.passes.some((p) => p.kind === "copy")) return encode(encoder);
      const pass = encoder.beginComputePass({ label: "nr", timestampWrites: recorder.frameTimestamps });
      let last = null;
      for (const p of recorder.passes) {
        if (p.skip) continue;
        if (p.pipeline !== last) pass.setPipeline((last = p.pipeline));
        if (p.bindGroup.turbo) pass.setBindGroup(0, p.bindGroup);
        else pass.setBindGroup(0, p.bindGroup, [p.index * 256]);
        pass.dispatchWorkgroups(p.x, p.y, p.z);
      }
      pass.end();
    };
  }
  for (const x of items) x.bind.turbo = true;
  return {
    items,
    bytes: [...owned.values()].reduce((a, b) => a + b.size, 0),
    pipelines: new Set(items.map((x) => x.pipeline)).size,
    // Call set(0) before switching to the kernels of hot.js.
    set(mask) {
      for (const x of items) {
        if (x.skip) x.skip.skip = !!(mask & x.kind);
        Object.assign(x.item, mask & x.kind ? { pipeline: x.pipeline, bindGroup: x.bind, x: x.x, y: x.y, z: x.z } : base.get(x.item));
      }
    },
    destroy() { for (const b of owned.values()) b.destroy(); owned.clear(); },
  };
}

// Two subgroups expand 16 rows, round through the same SiLU table, then contract.
function fused32Code(residual, splitOutput, padFusion) {
  const pitch = padFusion ? 136 : 128;
  // Separate output storage avoids waiting for both residual loads before storing.
  const dst = splitOutput ? "outTile" : "a";
  return HEAD + QUANT + UNPACK + `
@group(0) @binding(0) var<storage,read> x:array<u32>;
@group(0) @binding(1) var<storage,read> up:array<f16>;
@group(0) @binding(2) var<storage,read> down:array<f16>;
@group(0) @binding(3) var<storage,read> table:array<u32>;
@group(0) @binding(4) var<storage,read> skip:array<u32>;
@group(0) @binding(5) var<storage,read_write> y:array<u32>;
@group(0) @binding(6) var<storage,read_write> raw:array<u32>;
var<workgroup> a:array<f16,512>;
var<workgroup> t:array<f16,${16 * pitch}>;
${splitOutput ? "var<workgroup> outTile:array<f16,512>;" : ""}
fn look(h:u32)->u32{return (table[h>>2u]>>((h&3u)*8u))&255u;}
@compute @workgroup_size(64) fn main(@builtin(workgroup_id) g:vec3u,
 @builtin(local_invocation_index) lane:u32,@builtin(subgroup_id) warp:u32){
 let start=g.y*128u;
 for(var i=lane;i<128u;i+=64u){
  let v=unpack(x[start+i]); let p=i*4u;
  a[p]=v.x; a[p+1u]=v.y; a[p+2u]=v.z; a[p+3u]=v.w;
 }
 workgroupBarrier();
 ${range(4).map(j=>'var s'+j+'=A();').join('\n')}
 for(var k=0u;k<32u;k+=16u){
  let l=subgroupMatrixLoad<L>(&a,k,false,32u);
  ${range(4).map(j=>`s${j}=subgroupMatrixMultiplyAccumulate(l,subgroupMatrixLoad<R>(&up,warp*2048u+${512*j}u+k*16u,false,16u),s${j});`).join('\n')}
 }
 ${range(4).map(j=>`subgroupMatrixStore(&t,warp*64u+${16*j}u,s${j},false,${pitch}u);`).join('\n')}
 workgroupBarrier();
 for(var j=lane*4u;j<2048u;j+=256u){
  let p=${padFusion ? "j+(j>>7u)*8u" : "j"};
  let u=bitcast<vec2u>(vec4h(t[p],t[p+1u],t[p+2u],t[p+3u]));
  let v=unpack(look(u.x&65535u)|(look(u.x>>16u)<<8u)|(look(u.y&65535u)<<16u)|(look(u.y>>16u)<<24u));
  t[p]=v.x; t[p+1u]=v.y; t[p+2u]=v.z; t[p+3u]=v.w;
 }
 for(var i=lane;i<128u;i+=64u){
  let q=(start+i)*2u; let p=i*4u; let s=4096u+p%32u;
  let h=${residual === "e4" ? "unpack(skip[start+i])*256.0h" : "vec4h(bitcast<vec2h>(skip[q]),bitcast<vec2h>(skip[q+1u]))"};
  let v=vec4h(vec4f(h)*vec4f(vec4h(down[s],down[s+1u],down[s+2u],down[s+3u])));
  a[p]=v.x; a[p+1u]=v.y; a[p+2u]=v.z; a[p+3u]=v.w;
 }
 workgroupBarrier();
 var acc=subgroupMatrixLoad<A>(&a,warp*16u,false,32u);
 for(var k=0u;k<128u;k+=16u){
  let l=subgroupMatrixLoad<L>(&t,k,false,${pitch}u);
  let r=subgroupMatrixLoad<R>(&down,warp*2048u+k*16u,false,16u);
  acc=subgroupMatrixMultiplyAccumulate(l,r,acc);
 }
 ${splitOutput ? "" : "workgroupBarrier();"}
 subgroupMatrixStore(&${dst},warp*16u,acc,false,32u);
 workgroupBarrier();
 for(var i=lane;i<128u;i+=64u){
  let p=i*4u; let q=(start+i)*2u;
  let h=vec4h(${dst}[p],${dst}[p+1u],${dst}[p+2u],${dst}[p+3u]);
  y[start+i]=e4(vec4f(h));
  raw[q]=bitcast<u32>(h.xy); raw[q+1u]=bitcast<u32>(h.zw);
 }
}`;
}
