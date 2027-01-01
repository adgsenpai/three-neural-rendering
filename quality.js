// Guided neural pass: full-resolution output from a small network pass.
//
//   const gbuffer = new GBuffer(renderer, width, height);         // motion, depth, normals, mask from a three.js scene
//   const nq = await NeuralQuality.create({ renderer, width, height, weights });
//   gbuffer.render(scene, camera);
//   const out = await nq.render({ picture, gbuffer });            // GPUTexture, display-ready. Draw the HUD after this.
//
// `picture` is the finished, tone-mapped sRGB frame at output resolution, so the pass sits after any upscaler and
// before the HUD. The network sees a small copy. Only the change it makes is used: split into a fine part
// (structure) and a broad part (tone), upsampled along depth and normal edges, and followed through time.
import * as T from "three/webgpu";
import { mrt, normalWorld, positionWorld, uniform, vec4 } from "three/tsl";
import {
  NRModel,
  DlssNrPass,
  backendBuilder,
} from "./upstream/packages/three-dlss-nr/src/index.ts";
import { referenceWgslBackend } from "./upstream/packages/three-dlss-nr/src/reference-backend/index.ts";
import { hotKernels } from "./hot.js";
import { projections } from "./projections.js";
import { turboKernels } from "./turbo.js";

export const DEFAULTS = {
  structure: 1, // fine detail: contact shadow, relief, small highlights
  tone: 0.4, // broad light and colour; 0 keeps the rendered colours
  keepExposure: 1, // 1 keeps the average brightness of the rendered frame, 0 takes over the network's (much darker)
  colour: 0.25, // share of the network's hue change let through by tone
  stability: 0.95, // longest share of history in the blended change
  toneStability: 0.97, // the same for the broad part, which is smooth and can follow slowly
  reject: true, // drop history where a surface was hidden or changed
  clampHistory: 0, // if above 0, history may leave the local range by this many deviations only; less lag, more flicker
  quiet: 0.035, // fade out fine changes below this size (0..1 code value): these are blotches on flat walls, not detail
  freezeNoise: false, // true gives the network the same noise pattern every frame: less change, but blotches stay
  useMask: true,
  plain: false, // show the network's whole picture instead (for comparison)
};

// ---------------------------------------------------------------------------------------------------------------
// Geometry buffer. Object motion comes from the change of each world matrix, so moving objects work like the camera.
// Per object: `object.userData.neural` in 0..1 sets the mask (default 1). Skinned and morphed meshes are treated as rigid.
export class GBuffer {
  constructor(renderer, width, height) {
    this.renderer = renderer;
    this.target = new T.RenderTarget(width, height, {
      count: 2,
      type: T.HalfFloatType,
      minFilter: T.NearestFilter,
      magFilter: T.NearestFilter,
    });
    this.target.textures[0].name = "output";
    this.target.textures[1].name = "normal";
    this.now = uniform(new T.Matrix4());
    this.before = uniform(new T.Matrix4());
    const identity = new T.Matrix4();
    const move = uniform(new T.Matrix4()).onObjectUpdate(
      ({ object }) => object.userData.nrMove ?? identity,
    );
    const mask = uniform(1).onObjectUpdate(
      ({ object }) => object.userData.neural ?? 1,
    );
    const p = vec4(positionWorld, 1),
      a = this.now.mul(p),
      b = this.before.mul(move.mul(p));
    this.mrt = mrt({
      output: vec4(a.xy.div(a.w).sub(b.xy.div(b.w)), a.w, b.w),
      normal: vec4(normalWorld, mask),
    });
    this.mrt.setClearColor?.("normal", new T.Color(0, 0, 0), 0);
    this.last = null;
    this.inverse = new T.Matrix4();
  }
  // Call on a camera cut or a teleport: the next frame has no motion and no history.
  cut() {
    this.last = null;
  }
  render(scene, camera) {
    const r = this.renderer;
    scene.updateMatrixWorld();
    camera.updateMatrixWorld();
    const vp = new T.Matrix4().multiplyMatrices(
      camera.projectionMatrix,
      camera.matrixWorldInverse,
    );
    const eye = new T.Vector3().setFromMatrixPosition(camera.matrixWorld),
      look = camera.getWorldDirection(new T.Vector3());
    // A turn of more than 20 degrees or a jump of 1.5 units in one frame counts as a cut.
    if (
      this.last &&
      (look.dot(this.last.look) < 0.94 || eye.distanceTo(this.last.eye) > 1.5)
    )
      this.last = null;
    this.wasCut = !this.last;
    this.now.value.copy(vp);
    this.before.value.copy(this.last?.vp ?? vp);
    scene.traverse((o) => {
      if (!o.isMesh) return;
      const d = o.userData;
      d.nrMove ??= new T.Matrix4();
      if (this.last && d.nrWorld)
        d.nrMove.multiplyMatrices(
          d.nrWorld,
          this.inverse.copy(o.matrixWorld).invert(),
        );
      else d.nrMove.identity();
      (d.nrWorld ??= new T.Matrix4()).copy(o.matrixWorld);
    });
    this.last = { vp, eye, look };
    const old = r.getRenderTarget(),
      oldMRT = r.getMRT(),
      background = scene.background;
    const shadows = r.shadowMap.enabled;
    scene.background = null;
    r.setMRT(this.mrt);
    r.setRenderTarget(this.target);
    r.setClearColor(0, 0);
    r.render(scene, camera);
    r.setRenderTarget(old);
    r.setMRT(oldMRT);
    scene.background = background;
    r.shadowMap.enabled = shadows;
  }
}

// ---------------------------------------------------------------------------------------------------------------
const COMMON = /* wgsl */ `
struct Params {
  size: vec2f, net: vec2f, pad: vec2f, reset: f32, stability: f32,
  structure: f32, tone: f32, colour: f32, reject: f32,
  clampHistory: f32, useMask: f32, plain: f32, split: f32,
  quiet: f32, toneStability: f32, keepExposure: f32,
};
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var linearSampler: sampler;
struct V { @builtin(position) at: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return V(vec4f(p.x * 2. - 1., 1. - p.y * 2., 0., 1.), p);
}
const Y = vec3f(.2126, .7152, .0722);
fn dec(c: vec3f) -> vec3f { return select(pow((c + .055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(.04045)); }
fn enc(x: vec3f) -> vec3f { let c = clamp(x, vec3f(0.), vec3f(1.)); return select(1.055 * pow(c, vec3f(1. / 2.4)) - .055, c * 12.92, c <= vec3f(.0031308)); }
fn unpad(uv: vec2f) -> vec2f { return (uv - .5) * P.pad + .5; }
fn repad(uv: vec2f) -> vec2f { return (uv - .5) / P.pad + .5; }
fn mirror(q: vec2f) -> vec2f { return 1. - abs(1. - abs(q)); }
fn texel(uv: vec2f, t: texture_2d<f32>) -> vec2i { let s = vec2f(textureDimensions(t)); return vec2i(clamp(uv * s, vec2f(0.), s - 1.)); }
// Was this surface on screen in the last frame? Compares the depth it should have had with the depth stored there.
fn seen(prev: vec2f, expected: f32, old: texture_2d<f32>) -> f32 {
  if (any(prev <= vec2f(0.)) || any(prev >= vec2f(1.)) || expected <= 0.) { return 0.; }
  let s = vec2f(textureDimensions(old)); let b = vec2i(floor(prev * s - .5)); var best = 1e9;
  for (var i = 0; i < 4; i++) {
    let d = textureLoad(old, clamp(b + vec2i(i & 1, i >> 1u), vec2i(0), vec2i(s) - 1), 0).y;
    best = min(best, abs(d - expected) / expected);
  }
  return 1. - smoothstep(.02, .05, best);
}`;

// Finished picture, depth and normals at network size. The border outside the frame is a mirror image: the network
// draws seams along its own edges, and this moves them out of view.
const GUIDE = /* wgsl */ `
@group(0) @binding(2) var picture: texture_2d<f32>;
@group(0) @binding(3) var geo: texture_2d<f32>;
@group(0) @binding(4) var nrm: texture_2d<f32>;
struct O { @location(0) colour: vec4f, @location(1) surface: vec4f };
@fragment fn fs(v: V) -> O {
  let uv = mirror(unpad(v.uv)); let cell = P.pad / P.net; var s = vec3f(0.);
  for (var y = 0; y < 4; y++) { for (var x = 0; x < 4; x++) {
    s += textureSampleLevel(picture, linearSampler, uv + ((vec2f(f32(x), f32(y)) + .5) / 4. - .5) * cell, 0.).rgb;
  } }
  return O(vec4f(s / 16., 1.), vec4f(textureLoad(nrm, texel(uv, nrm), 0).xyz, textureLoad(geo, texel(uv, geo), 0).z));
}`;

// Undo the network's own display curve, so that it sees the picture on screen. Motion of hidden or new surfaces points
// off screen, which makes the network drop its history for that pixel.
const INPUT = /* wgsl */ `
@group(0) @binding(2) var guide: texture_2d<f32>;
@group(0) @binding(3) var geo: texture_2d<f32>;
@group(0) @binding(4) var old: texture_2d<f32>;
struct O { @location(0) colour: vec4f, @location(1) motion: vec4f };
@fragment fn fs(v: V) -> O {
  let c = min(dec(textureLoad(guide, vec2i(v.at.xy), 0).rgb), vec3f(.998));
  let hdr = select(c, .75 - log(max(1. - (c - .75) / .25, vec3f(1e-4))) / 5.77078, c > vec3f(.75));
  let q = unpad(v.uv); let uv = mirror(q); let g = textureLoad(geo, texel(uv, geo), 0);
  var m = g.xy * sign(q) * sign(1. - q) / P.pad;
  if (P.reject > 0. && P.reset < .5 && seen(uv - g.xy * vec2f(.5, -.5), g.w, old) < .5) { m = vec2f(9.); }
  return O(vec4f(hdr, 1.), vec4f(m, 0., 1.));
}`;

// What the network changed, in display code values.
const DELTA = /* wgsl */ `
@group(0) @binding(2) var guide: texture_2d<f32>;
@group(0) @binding(3) var<storage, read> result: array<vec2u>;
@fragment fn fs(v: V) -> @location(0) vec4f {
  let p = vec2i(v.at.xy); let w = result[u32(p.y) * u32(P.net.x) + u32(p.x)];
  let c = vec3f(unpack2x16float(w.x), unpack2x16float(w.y).x);
  return vec4f(c - textureLoad(guide, p, 0).rgb * (1. - P.plain), 1.);
}`;

// Split the change. Around each point, fit change = a * colour + b per channel over a wide window on one side of depth
// edges. That fit is the broad part: exposure, contrast, colour cast. What it cannot explain is the fine part. A plain
// blur does not work here: the network darkens bright and dark materials differently, and a blur leaves that as halos.
const QUARTER = /* wgsl */ `
@group(0) @binding(2) var delta: texture_2d<f32>;
@group(0) @binding(3) var guide: texture_2d<f32>;
@group(0) @binding(4) var surface: texture_2d<f32>;
struct O { @location(0) g: vec4f, @location(1) d: vec4f, @location(2) gd: vec4f, @location(3) gg: vec4f };
@fragment fn fs(v: V) -> O {
  let b = vec2i(v.at.xy) * 4; var sg = vec3f(0.); var sd = sg; var sgd = sg; var sgg = sg; var z = 0.;
  for (var i = 0; i < 16; i++) {
    let p = b + vec2i(i & 3, i >> 2u); let g = textureLoad(guide, p, 0).rgb; let d = textureLoad(delta, p, 0).rgb;
    sg += g; sd += d; sgd += g * d; sgg += g * g; z += log(max(textureLoad(surface, p, 0).w, .01));
  }
  return O(vec4f(sg, z) / 16., vec4f(sd, 0.) / 16., vec4f(sgd, 0.) / 16., vec4f(sgg, 0.) / 16.);
}`;
const FIT = /* wgsl */ `
@group(0) @binding(2) var tg: texture_2d<f32>;
@group(0) @binding(3) var td: texture_2d<f32>;
@group(0) @binding(4) var tgd: texture_2d<f32>;
@group(0) @binding(5) var tgg: texture_2d<f32>;
@group(0) @binding(6) var geo: texture_2d<f32>;
@group(0) @binding(7) var old: texture_2d<f32>;
@group(0) @binding(8) var oldA: texture_2d<f32>;
@group(0) @binding(9) var oldB: texture_2d<f32>;
struct O { @location(0) a: vec4f, @location(1) b: vec4f };
@fragment fn fs(v: V) -> O {
  let p = vec2i(v.at.xy); let n = vec2i(textureDimensions(tg)) - 1; let z = textureLoad(tg, p, 0).w;
  var g = vec3f(0.); var d = g; var gd = g; var gg = g; var w = 0.;
  for (var y = -9; y <= 9; y++) { for (var x = -9; x <= 9; x++) {
    let q = clamp(p + vec2i(x, y), vec2i(0), n); let t = textureLoad(tg, q, 0); let e = t.w - z;
    let k = exp(-f32(x * x + y * y) / 40. - 6. * e * e); w += k;
    g += t.rgb * k; d += textureLoad(td, q, 0).rgb * k; gd += textureLoad(tgd, q, 0).rgb * k; gg += textureLoad(tgg, q, 0).rgb * k;
  } }
  g /= w; d /= w; var a = clamp((gd / w - g * d) / (max(gg / w - g * g, vec3f(0.)) + .002), vec3f(-1.), vec3f(1.)); var b = d - a * g;
  // These fields are smooth, so their history can be long.
  if (P.reset < .5) {
    let uv = mirror(unpad(v.uv)); let m = textureLoad(geo, texel(uv, geo), 0); let was = uv - m.xy * vec2f(.5, -.5);
    if (P.toneStability > 0. && (P.reject < .5 || seen(was, m.w, old) > .5) && all(was > vec2f(0.)) && all(was < vec2f(1.))) {
      a = mix(a, textureSampleLevel(oldA, linearSampler, repad(was), 0.).rgb, P.toneStability);
      b = mix(b, textureSampleLevel(oldB, linearSampler, repad(was), 0.).rgb, P.toneStability);
    }
  }
  return O(vec4f(a, 1.), vec4f(b, 1.));
}`;

// Bring the fine part to full size. Each output pixel takes it from the small pixels that lie on the same surface
// (depth, normal, colour), then blends it with what the same surface point had before.
const RESOLVE = /* wgsl */ `
@group(0) @binding(2) var picture: texture_2d<f32>;
@group(0) @binding(3) var geo: texture_2d<f32>;
@group(0) @binding(4) var nrm: texture_2d<f32>;
@group(0) @binding(5) var guide: texture_2d<f32>;
@group(0) @binding(6) var surface: texture_2d<f32>;
@group(0) @binding(7) var delta: texture_2d<f32>;
@group(0) @binding(8) var fitA: texture_2d<f32>;
@group(0) @binding(9) var fitB: texture_2d<f32>;
@group(0) @binding(10) var old: texture_2d<f32>;
@fragment fn fs(v: V) -> @location(0) vec4f {
  let c = textureLoad(picture, vec2i(v.at.xy), 0).rgb; let g = textureLoad(geo, texel(v.uv, geo), 0); let n = textureLoad(nrm, texel(v.uv, nrm), 0).xyz;
  let luma = dot(c, Y); let at = repad(v.uv) * P.net - .5; let b = floor(at); let f = at - b;
  let limit = vec2i(P.net) - 1; var s = 0.; var s2 = 0.; var w = 1e-5; var loose = 0.; var lw = 0.;
  for (var y = -1; y <= 2; y++) { for (var x = -1; x <= 2; x++) {
    let o = vec2f(f32(x), f32(y)); let p = clamp(vec2i(b + o), vec2i(0), limit); let d = o - f;
    let a = textureLoad(surface, p, 0); let small = textureLoad(guide, p, 0).rgb; let k = small - c; let uv = (vec2f(p) + .5) / P.net;
    let wide = textureSampleLevel(fitA, linearSampler, uv, 0.).rgb * small + textureSampleLevel(fitB, linearSampler, uv, 0.).rgb;
    let t = dot(textureLoad(delta, p, 0).rgb - wide, Y);
    let near = exp(-.9 * dot(d, d)); let z = (a.w - g.z) / max(g.z, .01);
    let e = near * exp(-900. * z * z - 8. * dot(k, k)) * pow(max(dot(a.xyz, n), .02), 8.);
    s += t * e; s2 += t * t * e; w += e; loose += t * near; lw += near;
  } }
  // Nothing on the same surface nearby (thin leaves, wires): fall back to a plain blend at half strength.
  let mean = mix(.5 * loose / lw, s / w, smoothstep(0., .06, w)); let dev = sqrt(max(s2 / w - (s / w) * (s / w), 0.)) + .004;
  let prev = v.uv - g.xy * vec2f(.5, -.5); var count = 0.; var change = mean;
  if (P.reset < .5 && P.stability > 0. && all(prev > vec2f(0.)) && all(prev < vec2f(1.))) {
    let i = textureSampleLevel(old, linearSampler, prev, 0.); var ok = 1.;
    if (P.reject > 0.) { ok = seen(prev, g.w, old) * (1. - smoothstep(.08, .25, abs(i.x - luma))); }
    count = min(i.z * ok, 30.); var h = i.w;
    if (P.clampHistory > 0.) { h = clamp(h, mean - dev * P.clampHistory, mean + dev * P.clampHistory); }
    change = mix(mean, h, min(count / (count + 1.), P.stability) * ok);
  }
  return vec4f(luma, g.z, count + 1., change); // brightness and depth are next frame's rejection test
}`;

// Exposure: the gain that gives the frame its average brightness back after the broad part. One pixel, smoothed in time.
const METER = /* wgsl */ `
@group(0) @binding(2) var picture: texture_2d<f32>;
@group(0) @binding(3) var nrm: texture_2d<f32>;
@group(0) @binding(4) var fitA: texture_2d<f32>;
@group(0) @binding(5) var fitB: texture_2d<f32>;
@group(0) @binding(6) var old: texture_2d<f32>;
fn odds(x: f32) -> f32 { let c = clamp(x, .01, .99); return c / (1. - c); }
@fragment fn fs(v: V) -> @location(0) vec4f {
  var gain = 1.;
  for (var i = 0; i < 4; i++) {
    var s = vec3f(0.);
    for (var y = 0; y < 27; y++) { for (var x = 0; x < 48; x++) {
      let uv = (vec2f(f32(x), f32(y)) + .5) / vec2f(48., 27.); let c = textureSampleLevel(picture, linearSampler, uv, 0.).rgb;
      let d = textureSampleLevel(fitA, linearSampler, repad(uv), 0.).rgb * c + textureSampleLevel(fitB, linearSampler, repad(uv), 0.).rgb;
      let l = dot(c, Y); let t = clamp(l + P.tone * dot(d, Y) * smoothstep(0., .12, l), 0., 1.);
      s += vec3f(l, t * gain / (1. + t * (gain - 1.)), 1.) * textureLoad(nrm, texel(uv, nrm), 0).w;
    } }
    gain = clamp(gain * odds(s.x / max(s.z, 1e-4)) / odds(s.y / max(s.z, 1e-4)), .25, 6.);
  }
  if (P.reset < .5) { gain = mix(gain, textureLoad(old, vec2i(0), 0).x, .8); }
  return vec4f(gain, 0., 0., 1.);
}`;

// Structure scales the brightness of a pixel and leaves its hue alone, so black stays black. Tone adds the broad change.
const COMPOSE = /* wgsl */ `
@group(0) @binding(2) var picture: texture_2d<f32>;
@group(0) @binding(3) var nrm: texture_2d<f32>;
@group(0) @binding(4) var change: texture_2d<f32>;
@group(0) @binding(5) var delta: texture_2d<f32>;
@group(0) @binding(6) var fitA: texture_2d<f32>;
@group(0) @binding(7) var fitB: texture_2d<f32>;
@group(0) @binding(8) var meter: texture_2d<f32>;
@fragment fn fs(v: V) -> @location(0) vec4f {
  let p = vec2i(v.at.xy); let src = textureLoad(picture, p, 0).rgb; if (v.uv.x < P.split) { return vec4f(src, 1.); }
  if (P.plain > 0.) { return vec4f(textureSampleLevel(delta, linearSampler, repad(v.uv), 0.).rgb, 1.); }
  var k = 1.; if (P.useMask > 0.) { k = textureLoad(nrm, texel(v.uv, nrm), 0).w; }
  var c = src; let t = P.tone * k;
  if (t > 0.) {
    let d = textureSampleLevel(fitA, linearSampler, repad(v.uv), 0.).rgb * src + textureSampleLevel(fitB, linearSampler, repad(v.uv), 0.).rgb;
    let y = dot(d, Y); let l = dot(c, Y); let fade = t * smoothstep(0., .12, l);
    // New brightness first, then a curve that gives back the average brightness and keeps black and white in place.
    let lit = clamp(l + y * fade, 0., 1.); let gain = mix(1., textureLoad(meter, vec2i(0), 0).x, P.keepExposure * k);
    let goal = lit * gain / (1. + lit * (gain - 1.));
    // All channels scale alike, which keeps the hue. The network's own hue change comes on top, held back by P.colour.
    c *= min(goal / max(l, 1e-4), 1. / max(max(c.r, max(c.g, c.b)), 1e-3)); c = clamp(c + (d - y) * P.colour * fade, vec3f(0.), vec3f(1.));
  }
  let y = dot(c, Y); let fine = textureLoad(change, p, 0).w;
  let step = clamp(fine * fine * fine / (fine * fine + P.quiet * P.quiet + 1e-9) * P.structure * k, -.5 * y, .6 * y);
  if (step != 0.) {
    let lin = dec(c); let top = max(lin.r, max(lin.g, lin.b));
    let gain = min(dec(vec3f(y + step)).x / max(dec(vec3f(y)).x, 1e-5), max(1., 1. / max(top, 1e-4))); c = enc(lin * gain);
  }
  return vec4f(c, 1.);
}`;

export class NeuralQuality {
  /** net: pixels the network processes, border included. border: mirrored pixels on each side (x; y follows the aspect). */
  static async create({
    renderer,
    width,
    height,
    weights,
    net = [768, 512],
    border = 128,
    settings = {},
    kernels = "turbo", // or "hot" or "reference": much slower, slightly fewer blotches
    say = () => {},
  }) {
    const inner = [net[0] - 2 * border, 0];
    inner[1] = (inner[0] * height) / width;
    if (inner[1] > net[1]) throw Error("The border leaves no room for the picture");
    const pass = new DlssNrPass({
      renderer,
      scene: null,
      camera: null,
      width: net[0],
      height: net[1],
      view: "on",
      rejectOffscreenHistory: true,
    });
    pass.onStatus = (_, m) => say(m);
    pass.setSettings({ intensity: 1 });
    await pass.setNetwork(
      backendBuilder(referenceWgslBackend, await NRModel.load(weights)),
    );
    if (pass.state !== "ready") throw Error(pass.message);
    if (kernels !== "reference")
      try {
        say("Compiling fast kernels");
        if (kernels === "turbo") (await turboKernels(pass.backend)).set(7);
        else (await hotKernels(pass.backend)).set(3);
        (await projections(pass.backend)).set(3);
      } catch (e) {
        console.warn("Reference kernels only:", e.message);
      }
    return new NeuralQuality(renderer, width, height, net, inner, pass, settings);
  }
  constructor(renderer, width, height, net, inner, pass, settings) {
    Object.assign(this, { renderer, width, height, net, inner, pass });
    this.settings = { ...DEFAULTS, ...settings };
    this.split = 0;
    const d = (this.device = renderer.backend.device),
      F = "rgba16float";
    const tex = (w, h, format = F) =>
      d.createTexture({
        size: [w, h],
        format,
        usage:
          GPUTextureUsage.RENDER_ATTACHMENT |
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_SRC,
      });
    const [w, h] = net;
    this.t = {
      guide: tex(w, h),
      surface: tex(w, h),
      delta: tex(w, h),
      moments: [0, 1, 2, 3].map(() => tex(w / 4, h / 4)),
      meter: [tex(1, 1), tex(1, 1)],
      fit: [0, 1].map(() => [tex(w / 4, h / 4), tex(w / 4, h / 4)]),
      info: [tex(width, height), tex(width, height)],
      out: tex(width, height, "rgba8unorm"),
    };
    // DlssNrPass reads its own target textures; give them GPU storage now, then write straight into them.
    renderer.initRenderTarget(pass.renderTarget);
    this.uniform = d.createBuffer({
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.sampler = d.createSampler({ minFilter: "linear", magFilter: "linear" });
    this.pipes = {};
    for (const [name, code, formats] of [
      ["guide", GUIDE, [F, F]],
      ["input", INPUT, [F, F]],
      ["delta", DELTA, [F]],
      ["quarter", QUARTER, [F, F, F, F]],
      ["fit", FIT, [F, F]],
      ["resolve", RESOLVE, [F]],
      ["meter", METER, [F]],
      ["compose", COMPOSE, ["rgba8unorm"]],
    ]) {
      const entries = [
        { binding: 0, visibility: 2, buffer: {} },
        { binding: 1, visibility: 2, sampler: {} },
      ];
      for (const m of code.matchAll(/@binding\((\d+)\) var(<storage, read>)?/g))
        entries.push({
          binding: +m[1],
          visibility: 2,
          ...(m[2] ? { buffer: { type: "read-only-storage" } } : { texture: {} }),
        });
      const layout = d.createBindGroupLayout({ entries }),
        module = d.createShaderModule({ code: COMMON + code });
      this.pipes[name] = {
        layout,
        pipe: d.createRenderPipeline({
          layout: d.createPipelineLayout({ bindGroupLayouts: [layout] }),
          vertex: { module, entryPoint: "vs" },
          fragment: {
            module,
            entryPoint: "fs",
            targets: formats.map((format) => ({ format })),
          },
        }),
      };
    }
    this.flip = 0;
    this.valid = false;
    this.picture = null;
  }
  reset() {
    this.valid = false;
  }
  gpu(texture) {
    return texture.isTexture ? this.renderer.backend.get(texture).texture : texture;
  }
  draw(encoder, name, targets, sources) {
    const { pipe, layout } = this.pipes[name];
    const entries = [
      { binding: 0, resource: { buffer: this.uniform } },
      { binding: 1, resource: this.sampler },
      ...sources.map((s, i) => ({
        binding: i + 2,
        resource: s instanceof GPUBuffer ? { buffer: s } : this.gpu(s).createView(),
      })),
    ];
    const p = encoder.beginRenderPass({
      colorAttachments: targets.map((t) => ({
        view: this.gpu(t).createView(),
        loadOp: "clear",
        storeOp: "store",
      })),
    });
    p.setPipeline(pipe);
    p.setBindGroup(0, this.device.createBindGroup({ layout, entries }));
    p.draw(3);
    p.end();
  }
  params() {
    const s = this.settings,
      [w, h] = this.net;
    this.device.queue.writeBuffer(
      this.uniform,
      0,
      new Float32Array([
        this.width, this.height, w, h,
        w / this.inner[0], h / this.inner[1], this.valid ? 0 : 1, s.stability,
        s.structure, s.tone, s.colour, +s.reject,
        s.clampHistory, +s.useMask, +s.plain, this.split,
        s.quiet, s.toneStability, s.keepExposure, 0,
      ]),
    );
  }
  /** One frame. Waits for the network's GPU work. */
  async render({ picture, gbuffer, cut = false }) {
    if (cut || gbuffer.wasCut) this.valid = false;
    const { t, pass, device } = this,
      [geo, nrm] = gbuffer.target.textures,
      a = this.flip,
      b = a ^ 1;
    this.params();
    let e = device.createCommandEncoder();
    this.draw(e, "guide", [t.guide, t.surface], [picture, geo, nrm]);
    this.draw(e, "input", pass.renderTarget.textures, [t.guide, geo, t.info[a]]);
    device.queue.submit([e.finish()]);
    if (!this.valid) {
      pass.resetHistory();
      pass.frameIndex = 0; // the noise starts over too, so the same frames give the same result
    }
    const parity = pass.frameIndex & 1,
      params = pass.frame.params;
    if (this.settings.freezeNoise && !params.fixed) {
      const set = params.set.bind(params);
      params.fixed = true;
      params.set = (v) =>
        set(this.settings.freezeNoise ? { ...v, seed: 0 } : v);
    }
    const timing = await pass.runNetwork();
    const result = this.renderer.backend.get(
      pass.frame.history.write(parity).attribute,
    ).buffer;
    e = device.createCommandEncoder();
    this.draw(e, "delta", [t.delta], [t.guide, result]);
    this.draw(e, "quarter", t.moments, [t.delta, t.guide, t.surface]);
    this.draw(e, "fit", t.fit[b], [...t.moments, geo, t.info[a], ...t.fit[a]]);
    this.draw(e, "meter", [t.meter[b]], [picture, nrm, ...t.fit[b], t.meter[a]]);
    this.draw(e, "resolve", [t.info[b]], [picture, geo, nrm, t.guide, t.surface, t.delta, ...t.fit[b], t.info[a]]);
    device.queue.submit([e.finish()]);
    this.flip = b;
    this.valid = true;
    this.picture = picture;
    this.nrm = nrm;
    this.networkMs = timing.gpuMilliseconds;
    return this.compose();
  }
  /** Apply the last change again, for instance after moving a slider. */
  compose() {
    this.params();
    const e = this.device.createCommandEncoder();
    this.draw(e, "compose", [this.t.out], [this.picture, this.nrm, this.t.info[this.flip], this.t.delta, ...this.t.fit[this.flip], this.t.meter[this.flip]]);
    this.device.queue.submit([e.finish()]);
    return this.t.out;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Stand-in for the rest of an engine: scene -> 4x MSAA -> plain linear upscale if scale < 1 -> ACES -> sRGB picture.
export class Picture {
  constructor(renderer, width, height, scale = 1) {
    this.renderer = renderer;
    this.hdr = new T.RenderTarget(Math.round(width * scale), Math.round(height * scale), { type: T.HalfFloatType, samples: 4 });
    const d = renderer.backend.device,
      module = d.createShaderModule({
        code: /* wgsl */ `
@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var smooth_: sampler;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32((i << 1u) & 2u) * 2. - 1., 1. - f32(i & 2u) * 2., 0., 1.); }
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let x = mat3x3f(.59719,.076,.0284,.35458,.90834,.13383,.04823,.01566,.83777) * (max(textureSampleLevel(hdr, smooth_, p.xy / vec2f(${width}, ${height}), 0.).rgb, vec3f(0.)) / .6);
  let y = (x * (x + .0245786) - .000090537) / (x * (.983729 * x + .432951) + .238081);
  let c = clamp(mat3x3f(1.60475,-.10208,-.00327,-.53108,1.10813,-.07276,-.07367,-.00605,1.07602) * y, vec3f(0.), vec3f(1.));
  return vec4f(select(1.055 * pow(c, vec3f(1. / 2.4)) - .055, c * 12.92, c <= vec3f(.0031308)), 1.);
}`,
      });
    this.sampler = d.createSampler({ minFilter: "linear", magFilter: "linear" });
    this.pipe = d.createRenderPipeline({
      layout: "auto",
      vertex: { module },
      fragment: { module, targets: [{ format: "rgba8unorm" }] },
    });
    this.texture = d.createTexture({
      size: [width, height],
      format: "rgba8unorm",
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });
  }
  render(scene, camera) {
    const r = this.renderer,
      d = r.backend.device,
      old = r.getRenderTarget();
    r.setRenderTarget(this.hdr);
    r.render(scene, camera);
    r.setRenderTarget(old);
    const e = d.createCommandEncoder(),
      p = e.beginRenderPass({
        colorAttachments: [
          { view: this.texture.createView(), loadOp: "clear", storeOp: "store" },
        ],
      });
    p.setPipeline(this.pipe);
    p.setBindGroup(
      0,
      d.createBindGroup({
        layout: this.pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: r.backend.get(this.hdr.texture).texture.createView() },
          { binding: 1, resource: this.sampler },
        ],
      }),
    );
    p.draw(3);
    p.end();
    d.queue.submit([e.finish()]);
    return this.texture;
  }
}
