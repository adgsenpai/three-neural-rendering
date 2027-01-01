// Feeds one finished picture to the network and returns the change it makes. Cut down from the live pass used in our
// Tazz film (neural.js there): same display curves, same mirrored margin, same removal of the broad exposure shift.
// Here the camera stands still, so motion is zero and the network may look at the same frame several times.
import * as T from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
const V = (value = null) => ({ value }), quad = new FullScreenQuad();
export const mat = (uniforms, fragmentShader) => new T.ShaderMaterial({ uniforms, vertexShader: 'varying vec2 vUv; void main(){ vUv=uv; gl_Position=vec4(position.xy,0.,1.); }', fragmentShader: 'varying vec2 vUv;\n' + fragmentShader, depthTest: false, depthWrite: false, toneMapped: false });
export const draw = (renderer, m, t) => { renderer.setRenderTarget(t); quad.material = m; quad.render(renderer); };
export const target = (w, h, type = T.HalfFloatType, o = {}) => new T.WebGLRenderTarget(w, h, { type, depthBuffer: false, colorSpace: T.NoColorSpace, minFilter: T.NearestFilter, magFilter: T.NearestFilter, ...o });
export const srgb = `vec3 dec(vec3 c){ return mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(.04045,c)); } vec3 enc(vec3 c){ c=clamp(c,0.,1.); return mix(c*12.92,1.055*pow(c,vec3(1./2.4))-.055,step(.0031308,c)); }`;
export class Neural {
  static async create(renderer, size, margin, intensity = .6) { const { create } = await import(/* @vite-ignore */ location.origin + '/neural/bridge.js'), n = size + 2 * margin; return new Neural(renderer, size, n, await create({ width: n, height: n, weights: location.origin + '/neural/weights', settings: { intensity } })); }
  constructor(renderer, s, n, net) {
    Object.assign(this, { renderer, s, n, net }); const pad = V(n / s);
    this.colorT = target(n, n); this.zero = new Uint16Array(n * n * 4); for (let i = 3; i < this.zero.length; i += 4) this.zero[i] = 0x3c00;
    this.bytes = new T.DataTexture(new Uint8Array(n * n * 4), n, n, T.RGBAFormat, T.UnsignedByteType);
    this.raw = target(s, s, T.HalfFloatType, { minFilter: T.LinearMipmapLinearFilter, magFilter: T.LinearFilter, generateMipmaps: true }); this.localT = target(s, s);
    this.color = mat({ map: V(), pad }, srgb + `uniform sampler2D map; uniform float pad; void main(){ vec2 m=(vec2(vUv.x,1.-vUv.y)-.5)*pad+.5; m=1.-abs(1.-abs(m)); vec3 c=min(dec(texture2D(map,m).rgb),vec3(.998)); gl_FragColor=vec4(mix(c,.75-log(max(1.-(c-.75)/.25,vec3(1e-4)))/5.77078,step(.75,c)),1.); }`);
    this.diff = mat({ map: V(this.bytes), guide: V(), pad }, srgb + `uniform float pad; uniform sampler2D map, guide;
      vec3 un(vec3 y){ vec3 a=1.-.983729*y, b=.0245786-.432951*y, c=-.000090537-.238081*y; return max((-b+sqrt(max(b*b-4.*a*c,vec3(0.))))/(2.*a),vec3(0.)); }
      const mat3 A=mat3(.59719,.076,.0284,.35458,.90834,.13383,.04823,.01566,.83777), B=mat3(1.60475,-.10208,-.00327,-.53108,1.10813,-.07276,-.07367,-.00605,1.07602);
      void main(){ vec3 c=dec(texture2D(map,(vec2(vUv.x,1.-vUv.y)-.5)/pad+.5).bgr); c=max(inverse(A)*un(clamp(inverse(B)*c,0.,.999))*.6,vec3(0.)); c=mix(c,.75+.25*(1.-exp(-5.77078*(c-.75))),step(.75,c)); gl_FragColor=vec4(enc(c)-texture2D(guide,vUv).rgb,1.); }`);
    this.local = mat({ map: V(this.raw.texture), guide: V() }, `uniform sampler2D map, guide; const vec3 Y=vec3(.3,.6,.1); void main(){ vec3 s=vec3(0.); float w=0., l=0.; for(int y=-4;y<=4;y++) for(int x=-4;x<=4;x++){ vec2 p=vUv+vec2(x,y)*.04; p=1.-abs(1.-abs(p)); float g=exp(-.14*float(x*x+y*y)); s+=textureLod(map,p,3.).rgb*g; l+=dot(texture2D(guide,p).rgb,Y)*g; w+=g; } s*=clamp(dot(texture2D(guide,vUv).rgb,Y)/max(l/w,.02),0.,1.4);
      vec3 d=texture2D(map,vUv,-8.).rgb-.8*s/w; float y=dot(d,Y); gl_FragColor=vec4(vec3(y)+(d-y)*.35,1.); }`);
  }
  // picture: 8-bit display texture, s by s. Leaves the full change in `raw` and the film's local change in `localT`.
  async run(picture, looks) {
    const { renderer: r, n } = this; this.color.uniforms.map.value = picture; draw(r, this.color, this.colorT); const c = new Uint16Array(n * n * 4); await r.readRenderTargetPixelsAsync(this.colorT, 0, 0, n, n, c);
    let res; for (let i = 0; i < looks; i++) res = await this.net.run(c, this.zero, i === 0);
    this.bytes.image.data.set(res.out); this.bytes.needsUpdate = true; this.diff.uniforms.guide.value = this.local.uniforms.guide.value = picture; draw(r, this.diff, this.raw); draw(r, this.local, this.localT); return res.gpu;
  }
}
