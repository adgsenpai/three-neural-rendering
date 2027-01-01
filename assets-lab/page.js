// The stage: one object on sand, known cameras, known lights. Everything is returned as raw buffers for bake.py.
import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { Neural, mat, draw, target, srgb } from './neural.js';
const S = 512, FOV = 30, rad = Math.PI / 180;
// azimuth, elevation (degrees), strength, colour. Lights 0-2 are used for baking, light 3 is only ever used for testing.
const LIGHTS = [[40, 48, 2.3, 0xfff1dd, .55], [165, 32, 2.3, 0xffe2bd, .5], [285, 58, 2.1, 0xffffff, .6], [225, 22, 2.4, 0xffd3a0, .45]];
const renderer = new T.WebGLRenderer({ antialias: false }); renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFShadowMap; renderer.toneMapping = T.NoToneMapping;
const scene = new T.Scene(), camera = new T.PerspectiveCamera(FOV, 1, .1, 60), sun = new T.DirectionalLight(); scene.add(sun, sun.target); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.normalBias = .012; sun.shadow.bias = -.0004; sun.shadow.radius = 2;
Object.assign(sun.shadow.camera, { left: -1.6, right: 1.6, top: 1.6, bottom: -1.6, near: .5, far: 12 });
const hdr = target(2 * S, 2 * S, T.HalfFloatType, { depthBuffer: true, samples: 4, minFilter: T.LinearFilter, magFilter: T.LinearFilter }), lin = target(S, S), aov = target(S, S, T.FloatType, { depthBuffer: true }), pic = target(S, S, T.UnsignedByteType), V = (value) => ({ value });
const down = mat({ map: V(hdr.texture) }, 'uniform sampler2D map; void main(){ gl_FragColor=vec4(texture2D(map,vUv).rgb,1.); }'), show = mat({ map: V(lin.texture) }, srgb + 'uniform sampler2D map; void main(){ gl_FragColor=vec4(enc(texture2D(map,vUv).rgb),1.); }');
const geo = new T.ShaderMaterial({ side: T.DoubleSide, uniforms: { id: V(1) }, vertexShader: 'varying vec3 vP,vN; void main(){ vec4 p=modelViewMatrix*vec4(position,1.); vP=p.xyz; vN=normalMatrix*normal; gl_Position=projectionMatrix*p; }', fragmentShader: 'uniform float id; varying vec3 vP,vN; void main(){ vec3 n=normalize(vN); gl_FragColor=vec4(id,-vP.z,abs(dot(n,normalize(vP))),1.); }' });
const geoGround = geo.clone(); geoGround.uniforms.id.value = 0;
let mesh, ground, M, net, sets = {};
const load = async (url, color) => { const t = await new T.TextureLoader().loadAsync(url); t.flipY = false; t.wrapS = t.wrapT = T.RepeatWrapping; t.anisotropy = 16; t.colorSpace = color ? T.SRGBColorSpace : T.NoColorSpace; return t; };
const size = (t) => [t.image.width, t.image.height];
window.start = async (object, network, baked = []) => {
  const g = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(`/models/${object}.glb`); g.scene.updateMatrixWorld(true); let found; g.scene.traverse(m => { if (m.isMesh && !found) found = m; });
  const q = new T.BufferGeometry(), float = (a, n) => { const o = new Float32Array(a.count * n); for (let i = 0; i < a.count; i++) for (let k = 0; k < n; k++) o[i * n + k] = a.getComponent(i, k); return new T.BufferAttribute(o, n); };
  q.setAttribute('position', float(found.geometry.attributes.position, 3)); q.setAttribute('normal', float(found.geometry.attributes.normal, 3)); q.setAttribute('uv', float(found.geometry.attributes.uv, 2)); q.setIndex(found.geometry.index); q.applyMatrix4(found.matrixWorld); q.computeBoundingSphere(); q.computeBoundingBox();
  const b = q.boundingBox, k = 1 / q.boundingSphere.radius; q.translate(-(b.min.x + b.max.x) / 2, -b.min.y, -(b.min.z + b.max.z) / 2); q.scale(k, k, k); q.computeBoundingBox(); window.mid = q.boundingBox.max.y / 2;
  const src = found.material; if (src.map) { M = new T.MeshStandardMaterial({ map: src.map, normalMap: src.normalMap, roughnessMap: src.roughnessMap, metalness: 0, roughness: src.roughness, normalScale: src.normalScale.clone() }); M.map.anisotropy = 16; }
  else { const [d, n, a] = await Promise.all(['diff', 'nor', 'arm'].map((x, i) => load(`/models/${object}_${x}.webp`, !i))); M = new T.MeshStandardMaterial({ map: d, normalMap: n, roughnessMap: a, metalness: 0, roughness: 1, normalScale: new T.Vector2(1, 1) }); M.normalScale.y = -1; }
  mesh = new T.Mesh(q, M); mesh.castShadow = mesh.receiveShadow = true; scene.add(mesh); sets.original = { map: M.map, normalMap: M.normalMap };
  ground = new T.Mesh(new T.CircleGeometry(30, 64).rotateX(-Math.PI / 2), new T.MeshStandardMaterial({ map: await load('/models/gravelly_sand_diffh.webp', true), roughness: 1 })); ground.material.map.repeat.set(24, 24); ground.receiveShadow = true; scene.add(ground);
  const env = await new HDRLoader().loadAsync('/models/goegap.hdr'); env.mapping = T.EquirectangularReflectionMapping; scene.environment = scene.background = new T.PMREMGenerator(renderer).fromEquirectangular(env).texture; scene.backgroundBlurriness = .25;
  for (const s of baked) { sets[s] = { map: await load(`/work/${object}/${s}_map.png`, true), normalMap: M.normalMap }; if (s === 'relit') sets[s].normalMap = await load(`/work/${object}/${s}_normal.png`, false); }
  if (network) net = await Neural.create(renderer, S, 64); return { fast: net?.net.fast, tris: q.index.count / 3, map: size(M.map), normal: M.normalScale.toArray(), flat: M.map.channel };
};
const place = ([az, el, dist]) => { camera.position.set(Math.cos(el * rad) * Math.sin(az * rad), Math.sin(el * rad), Math.cos(el * rad) * Math.cos(az * rad)).multiplyScalar(dist); camera.position.y += mid; camera.lookAt(0, mid, 0); camera.updateMatrixWorld(); };
const sunDir = (i) => { const [az, el] = LIGHTS[i]; return new T.Vector3(Math.cos(el * rad) * Math.sin(az * rad), Math.sin(el * rad), Math.cos(el * rad) * Math.cos(az * rad)); };
const light = (i) => { const l = LIGHTS[i]; sun.position.copy(sunDir(i)).multiplyScalar(6); sun.color.set(l[3]); sun.intensity = l[2] * 1.35; scene.environmentIntensity = scene.backgroundIntensity = l[4] * 1.35; };
const use = (name) => { Object.assign(M, sets[name]); M.needsUpdate = true; };
const shade = () => { renderer.setRenderTarget(hdr); renderer.render(scene, camera); draw(renderer, down, lin); };
const read = async (t, A) => { const b = new A(t.width * t.height * 4); await renderer.readRenderTargetPixelsAsync(t, 0, 0, t.width, t.height, b); return b; };
const send = (name, b) => fetch('/save?' + name, { method: 'POST', body: b });
const geometry = async (name) => { const bg = scene.background; scene.background = null; mesh.material = geo; ground.material = geoGround; renderer.setClearColor(0, 0); renderer.setRenderTarget(aov); renderer.clear(); renderer.render(scene, camera); mesh.material = M; ground.material = groundM; scene.background = bg; await send(name, await read(aov, Float32Array)); };
let groundM;
// One picture: display image, non-diffuse light (black albedo), geometry, and the network's change.
window.shoot = async (name, view, l, { set = 'original', network = false, full = false, looks = 1 } = {}) => {
  groundM ||= ground.material; place(view); light(l); use(set); let gpu = 0;
  if (full) { const map = M.map; M.map = null; M.color.set(0); M.needsUpdate = true; shade(); await send(name + '.spec', await read(lin, Uint16Array)); M.map = map; M.color.set(0xffffff); M.needsUpdate = true; }
  shade(); draw(renderer, show, pic); await send(name + '.pic', await read(pic, Uint8Array));
  if (network) { gpu = await net.run(pic.texture, looks); await send(name + '.raw', await read(net.raw, Uint16Array)); await send(name + '.local', await read(net.localT, Uint16Array)); }
  if (full) await geometry(name + '.geo'); return { gpu, vp: new T.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).toArray(), eye: camera.position.toArray() };
};
// Texture space: position, normal, tangents, and how often a texel is used.
window.unwrap = async (name, N) => {
  groundM ||= ground.material; const out = [], uvm = (body, o = {}) => new T.ShaderMaterial({ side: T.DoubleSide, vertexShader: 'varying vec3 vP,vN; void main(){ vP=position; vN=normal; gl_Position=vec4(uv*2.-1.,0.,1.); }', fragmentShader: `varying vec3 vP,vN; void main(){ ${body} }`, depthTest: false, depthWrite: false, ...o });
  const t = target(N, N, T.FloatType), bg = scene.background; scene.background = null; ground.visible = false; mesh.frustumCulled = false; renderer.setClearColor(0, 0);
  for (const [k, m] of Object.entries({ pos: uvm('gl_FragColor=vec4(vP,1.);'), nor: uvm('gl_FragColor=vec4(normalize(vN),1.);'), tan: uvm('gl_FragColor=vec4(normalize(dFdx(vP)),1.);'), bit: uvm('gl_FragColor=vec4(normalize(dFdy(vP)),1.);'), use: uvm('gl_FragColor=vec4(1.);', { blending: T.CustomBlending, blendSrc: T.OneFactor, blendDst: T.OneFactor, transparent: true }) })) { mesh.material = m; renderer.setRenderTarget(t); renderer.clear(); renderer.render(scene, camera); await send(`${name}.${k}`, await read(t, Float32Array)); }
  mesh.material = M; scene.background = bg; ground.visible = true; mesh.frustumCulled = true;
  // The lights as cameras, for shadows.
  const suns = []; for (let i = 0; i < LIGHTS.length; i++) { const c = new T.OrthographicCamera(-1.3, 1.3, 1.3, -1.3, .5, 12); c.position.copy(sunDir(i)).multiplyScalar(6); c.lookAt(0, 0, 0); c.updateMatrixWorld(); const bg2 = scene.background; scene.background = null; mesh.material = geo; ground.visible = false; renderer.setRenderTarget(aov); renderer.clear(); renderer.render(scene, c); await send(`${name}.sun${i}`, await read(aov, Float32Array)); mesh.material = M; ground.visible = true; scene.background = bg2; suns.push({ dir: sunDir(i).toArray(), vp: new T.Matrix4().multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse).toArray(), eye: c.position.toArray() }); }
  // The source colour and normal maps at bake size, and the colour map at twice that, which is its own size.
  const copies = { albedo: target(N, N, T.UnsignedByteType), normal: target(N, N, T.UnsignedByteType), albedo2: target(2 * N, 2 * N, T.UnsignedByteType) }, cm = mat({ map: V(null) }, srgb + 'uniform sampler2D map; void main(){ gl_FragColor=texture2D(map,vUv); }');
  for (const [k, m] of [['albedo', sets.original.map], ['normal', sets.original.normalMap], ['albedo2', sets.original.map]]) { const copy = copies[k]; cm.uniforms.map.value = m; cm.fragmentShader = cm.fragmentShader.replace(/gl_FragColor=[^;]*;/, k !== 'normal' ? 'gl_FragColor=vec4(enc(texture2D(map,vUv).rgb),1.);' : 'gl_FragColor=texture2D(map,vUv);'); cm.needsUpdate = true; draw(renderer, cm, copy); await send(`${name}.${k}`, await read(copy, Uint8Array)); }
  return { suns, scale: M.normalScale.toArray() };
};
window.state = () => { const g = renderer.getContext(); return [g.isContextLost(), g.getError()]; };
window.ready = true;
