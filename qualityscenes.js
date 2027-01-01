// Two game-like scenes made only from code: a street with a car, trees and signs, and a living room.
import * as T from "three/webgpu";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function canvas(w, h, draw, { srgb = true, repeat } = {}) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  draw(c.getContext("2d"), w, h);
  const t = new T.CanvasTexture(c);
  if (srgb) t.colorSpace = T.SRGBColorSpace;
  t.anisotropy = 8;
  if (repeat) {
    t.wrapS = t.wrapT = T.RepeatWrapping;
    t.repeat.set(...repeat);
  }
  return t;
}
const grey = (v) => `rgb(${v | 0},${v | 0},${v | 0})`;
// Speckle in several sizes, drawn wrapped so the texture tiles.
function speckle(g, w, h, r, n, size, alpha, colours) {
  for (let i = 0; i < n; i++) {
    const s = size * (0.4 + r()),
      x = r() * w,
      y = r() * h;
    g.globalAlpha = alpha * r();
    g.fillStyle = colours[(r() * colours.length) | 0];
    for (const dx of [0, -w]) for (const dy of [0, -h]) {
      g.beginPath();
      g.arc(x + dx, y + dy, s, 0, 7);
      g.fill();
    }
  }
  g.globalAlpha = 1;
}
const bricks = (height) => (g, w, h) => {
  const r = random(7);
  g.fillStyle = height ? "#333" : "#a59c90";
  g.fillRect(0, 0, w, h);
  const rows = 16, cols = 8, bw = w / cols, bh = h / rows;
  for (let y = 0; y < rows; y++)
    for (let x = 0; x < cols; x++) {
      const k = r(), px = ((x + (y & 1) / 2) * bw) % w;
      g.fillStyle = height ? grey(170 + 60 * k) : `hsl(${10 + 9 * k},${34 + 16 * r()}%,${30 + 16 * r()}%)`;
      for (const dx of [0, -w]) g.fillRect(px + dx + 3, y * bh + 3, bw - 6, bh - 6);
    }
  speckle(g, w, h, r, 9000, 2, 0.25, height ? ["#000", "#fff"] : ["#2a1712", "#d0a894"]);
};
const wood = (planks) => (g, w, h) => {
  const r = random(11);
  for (let i = 0; i < planks; i++) {
    const y = (i * h) / planks, ph = h / planks, l = 30 + 14 * r();
    g.fillStyle = `hsl(${26 + 6 * r()},45%,${l}%)`;
    g.fillRect(0, y, w, ph);
    for (let k = 0; k < 46; k++) {
      g.strokeStyle = `hsla(22,50%,${l - 16 + 20 * r()}%,.28)`;
      g.lineWidth = 0.6 + 1.6 * r();
      g.beginPath();
      const y0 = y + r() * ph, a = 2 + 5 * r();
      for (let x = 0; x <= w; x += 32) g.lineTo(x, Math.min(y + ph - 1, Math.max(y + 1, y0 + Math.sin(x / 90 + k) * a)));
      g.stroke();
    }
    g.fillStyle = "#1d120a";
    g.fillRect(0, y, w, 2);
    g.fillRect(r() * w, y, 2, ph);
  }
};
const text = (lines, { w = 1024, h = 256, back, ink, font = "bold 150px sans-serif", edge = ink }) =>
  canvas(w, h, (g) => {
    g.fillStyle = back;
    g.fillRect(0, 0, w, h);
    g.strokeStyle = edge;
    g.lineWidth = 10;
    g.strokeRect(12, 12, w - 24, h - 24);
    g.fillStyle = ink;
    g.textAlign = "center";
    g.textBaseline = "middle";
    lines.forEach(([s, f, y]) => {
      g.font = f ?? font;
      g.fillText(s, w / 2, y ?? h / 2);
    });
  });
const std = (o) => new T.MeshStandardMaterial(o);

export function build(renderer) {
  const env = new T.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.03).texture;
  return [street(env), room(env)];
}
function base(env, strength) {
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(48, 16 / 9, 0.1, 400);
  scene.environment = env;
  scene.environmentIntensity = strength;
  const add = (g, m, x = 0, y = 0, z = 0, parent = scene) => {
    const o = new T.Mesh(g, m);
    o.position.set(x, y, z);
    o.castShadow = o.receiveShadow = true;
    parent.add(o);
    return o;
  };
  return { scene, camera, add };
}
function sky(scene, top, bottom) {
  const t = canvas(16, 512, (g, w, h) => {
    const s = g.createLinearGradient(0, 0, 0, h);
    s.addColorStop(0, top);
    s.addColorStop(0.5, bottom);
    s.addColorStop(1, bottom);
    g.fillStyle = s;
    g.fillRect(0, 0, w, h);
  });
  const o = new T.Mesh(new T.SphereGeometry(300, 32, 24), new T.MeshBasicMaterial({ map: t, side: T.BackSide }));
  o.userData.neural = 0; // the sky stays as rendered
  scene.add(o);
}
function sun(scene, x, y, z, size, power, colour = 0xffe2bd) {
  const l = new T.DirectionalLight(colour, power);
  l.position.set(x, y, z);
  l.castShadow = true;
  l.shadow.mapSize.set(2048, 2048);
  Object.assign(l.shadow.camera, { left: -size, right: size, top: size, bottom: -size, near: 0.5, far: 60 });
  l.shadow.normalBias = 0.03;
  l.shadow.bias = -0.0004;
  scene.add(l);
}
const leafMap = () =>
  canvas(256, 256, (g, w, h) => {
    const r = random(3);
    for (let i = 0; i < 15; i++) {
      g.save();
      g.translate(w / 2 + (r() - 0.5) * 150, h / 2 + (r() - 0.5) * 150);
      g.rotate(r() * 7);
      g.fillStyle = `hsl(${82 + 32 * r()},${42 + 20 * r()}%,${22 + 18 * r()}%)`;
      g.beginPath();
      g.ellipse(0, 0, 36, 15, 0, 0, 7);
      g.fill();
      g.strokeStyle = "rgba(210,230,150,.5)";
      g.lineWidth = 2;
      g.beginPath();
      g.moveTo(-34, 0);
      g.lineTo(34, 0);
      g.stroke();
      g.restore();
    }
  });
function foliage(scene, material, points, size, seed) {
  const r = random(seed), m = new T.InstancedMesh(new T.PlaneGeometry(1, 1), material, points.length), o = new T.Object3D();
  points.forEach((p, i) => {
    o.position.copy(p);
    o.rotation.set(r() * 7, r() * 7, r() * 7);
    o.scale.setScalar(size * (0.7 + 0.6 * r()));
    o.updateMatrix();
    m.setMatrixAt(i, o.matrix);
  });
  m.castShadow = m.receiveShadow = true;
  m.frustumCulled = false;
  scene.add(m);
}
const ball = (r, n, c, s, out = []) => {
  for (let i = 0; i < n; i++) {
    const a = r() * 6.283, z = r() * 2 - 1, q = Math.sqrt(1 - z * z), d = 0.55 + 0.45 * Math.sqrt(r());
    out.push(new T.Vector3(c.x + Math.cos(a) * q * s.x * d, c.y + z * s.y * d, c.z + Math.sin(a) * q * s.z * d));
  }
  return out;
};

function street(env) {
  const { scene, camera, add } = base(env, 0.55), r = random(21);
  sky(scene, "#3f74b5", "#cfdde6");
  sun(scene, 9, 13, 8, 15, 4.2);
  const box = (x, y, z) => new T.BoxGeometry(x, y, z);
  const asphalt = (height) => (g, w, h) => {
    const q = random(5);
    g.fillStyle = height ? "#777" : "#55565a";
    g.fillRect(0, 0, w, h);
    speckle(g, w, h, q, 26000, 1.7, 0.6, height ? ["#000", "#fff"] : ["#2e2f33", "#8b8a88", "#6d6a66"]);
  };
  const road = add(new T.PlaneGeometry(60, 9), std({ map: canvas(1024, 1024, asphalt(0), { repeat: [15, 2.25] }), bumpMap: canvas(1024, 1024, asphalt(1), { srgb: false, repeat: [15, 2.25] }), bumpScale: 1.2, roughness: 0.86 }));
  road.rotation.x = -Math.PI / 2;
  const paint = std({ color: 0xd9d6cb, roughness: 0.7 });
  for (let i = -7; i < 8; i++) add(box(1.7, 0.012, 0.13), paint, i * 3.4, 0.005, 1.5);
  const word = add(new T.PlaneGeometry(3.6, 1.3), std({ transparent: false, alphaTest: 0.5, roughness: 0.7, map: canvas(1024, 384, (g, w, h) => { g.fillStyle = "#e2dfd4"; g.font = "bold 330px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText("SLOW", w / 2, h / 2); }) }), 2.3, 0.012, 2.75);
  word.rotation.x = -Math.PI / 2;
  const slab = (height) => (g, w, h) => { const q = random(9); g.fillStyle = height ? "#aaa" : "#a7a39a"; g.fillRect(0, 0, w, h); speckle(g, w, h, q, 9000, 2, 0.3, height ? ["#000", "#fff"] : ["#6f6b63", "#cfcabd"]); g.strokeStyle = height ? "#000" : "#5d5850"; g.lineWidth = 7; g.strokeRect(0, 0, w, h); };
  add(box(60, 0.16, 3), std({ map: canvas(512, 512, slab(0), { repeat: [40, 2] }), bumpMap: canvas(512, 512, slab(1), { srgb: false, repeat: [40, 2] }), bumpScale: 2, roughness: 0.9 }), 0, 0.08, -4.6);
  // Shop front
  const wall = (x, y, z, rep, px, py, pz) => add(box(x, y, z), std({ map: canvas(1024, 1024, bricks(0), { repeat: rep }), bumpMap: canvas(1024, 1024, bricks(1), { srgb: false, repeat: rep }), bumpScale: 3, roughness: 0.92 }), px, py, pz);
  wall(22, 7, 0.5, [11, 3.5], 0, 3.5, -6.4);
  const frame = std({ color: 0x1f3b38, roughness: 0.45 }), glass = std({ color: 0x10181c, roughness: 0.06, metalness: 0.4, envMapIntensity: 1.7 });
  for (const x of [-7.2, -3, 1.2, 5.4]) {
    add(new RoundedBoxGeometry(3, 2.3, 0.3, 3, 0.04), frame, x, 1.75, -6.15);
    for (const s of [-0.72, 0.72]) add(box(1.3, 2, 0.05), glass, x + s, 1.75, -5.99);
    add(box(3.2, 0.14, 0.5), std({ color: 0xb9b2a2, roughness: 0.8 }), x, 0.56, -6.02);
    add(box(1.5, 1.5, 0.12), frame, x, 5.3, -6.14);
    add(box(1.3, 1.3, 0.05), glass, x, 5.3, -6.07);
  }
  const sign = (lines, o, w, h, x, y, z) => add(box(w, h, 0.1), [0, 0, 0, 0, 1, 0].map((k) => (k ? std({ map: text(lines, o), roughness: 0.5 }) : frame)), x, y, z);
  sign([["KAROO COFFEE"]], { back: "#16302d", ink: "#efd9a4", font: "bold 118px serif" }, 4.4, 0.9, -3, 3.45, -6.02);
  sign([["BOOKS & RECORDS"]], { back: "#7d2a22", ink: "#f4e9d4", font: "bold 104px sans-serif" }, 4.4, 0.9, 3.3, 3.45, -6.02);
  const post = add(new T.CylinderGeometry(0.045, 0.045, 2.9, 16), std({ color: 0x8a8d90, metalness: 0.8, roughness: 0.4 }), 4.9, 1.5, -3.5);
  sign([["NO PARKING", "bold 88px sans-serif", 90], ["Mon to Fri 07:00 - 18:00", "46px sans-serif", 190]], { w: 640, h: 260, back: "#f0eee6", ink: "#a3201c" }, 1.15, 0.47, 4.9, 2.6, -3.44);
  // Trees, hedge, grass
  const bark = std({ map: canvas(256, 512, (g, w, h) => { const q = random(2); g.fillStyle = "#4b3a2b"; g.fillRect(0, 0, w, h); for (let i = 0; i < 260; i++) { g.fillStyle = `hsla(26,26%,${10 + 32 * q()}%,.6)`; g.fillRect(q() * w, q() * h, 2 + 7 * q(), 30 + 90 * q()); } }, { repeat: [2, 2] }), roughness: 0.95 });
  const leaf = std({ map: leafMap(), alphaTest: 0.45, side: T.DoubleSide, roughness: 0.62 });
  const points = [];
  for (const [x, z] of [[-5.3, -3.9], [7.6, -3.9]]) {
    add(new T.CylinderGeometry(0.1, 0.19, 3, 14), bark, x, 1.5, z);
    for (let i = 0; i < 5; i++) { const b = add(new T.CylinderGeometry(0.03, 0.07, 1.4, 8), bark, x + Math.cos(i * 1.3) * 0.4, 3.1, z + Math.sin(i * 1.3) * 0.4); b.rotation.set(Math.sin(i * 1.3) * 0.7, 0, -Math.cos(i * 1.3) * 0.7); }
    for (let i = 0; i < 7; i++) ball(r, 190, new T.Vector3(x + (r() - 0.5) * 1.7, 3.5 + r() * 1.3, z + (r() - 0.5) * 1.6), new T.Vector3(0.85, 0.65, 0.85), points);
  }
  for (let i = 0; i < 9; i++) ball(r, 130, new T.Vector3(-1.7 + i * 0.42, 0.62, -3.75), new T.Vector3(0.36, 0.34, 0.3), points);
  foliage(scene, leaf, points, 0.36, 4);
  add(new RoundedBoxGeometry(4.1, 0.42, 0.75, 3, 0.05), std({ color: 0x9a6b4e, roughness: 0.85 }), -0.02, 0.33, -3.75);
  // Car
  const car = new T.Group();
  scene.add(car);
  const body = new T.MeshPhysicalMaterial({ color: 0xa31713, metalness: 0.35, roughness: 0.32, clearcoat: 1, clearcoatRoughness: 0.06 });
  const side = (pts, w, m, bevel) => {
    const s = new T.Shape();
    s.moveTo(...pts[0]);
    s.splineThru(pts.slice(1).map((p) => new T.Vector2(...p)));
    s.closePath();
    const g = new T.ExtrudeGeometry(s, { depth: w, bevelEnabled: true, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 5, curveSegments: 40 });
    g.translate(0, 0, -w / 2);
    return add(g, m, 0, 0, 0, car);
  };
  side([[-2.1, 0.34], [-2.16, 0.62], [-2.02, 0.88], [-1.2, 0.96], [0, 0.97], [1.1, 0.92], [1.95, 0.76], [2.14, 0.55], [2.08, 0.33], [1, 0.28], [-1, 0.28]], 1.5, body, 0.1);
  side([[-1.55, 0.95], [-1.15, 1.3], [-0.6, 1.42], [0.05, 1.42], [0.5, 1.28], [0.98, 0.95]], 1.18, glass, 0.07);
  side([[-1.0, 1.4], [-0.6, 1.47], [0.05, 1.47], [0.32, 1.4], [-0.3, 1.38]], 1.16, body, 0.06);
  const dark = std({ color: 0x0c0d0f, roughness: 0.75 }), chrome = std({ color: 0xdadde0, metalness: 1, roughness: 0.16 });
  const wheels = [];
  for (const x of [-1.33, 1.34]) for (const z of [-0.8, 0.8]) {
    const w = new T.Group();
    w.position.set(x, 0.34, z);
    car.add(w);
    const arch = add(new T.CylinderGeometry(0.41, 0.41, 0.1, 40), dark, x, 0.38, z * 1.035, car);
    arch.rotation.x = Math.PI / 2;
    const tyre = add(new T.TorusGeometry(0.255, 0.085, 20, 48), dark, 0, 0, z * 0.1, w);
    tyre.scale.z = 1.35;
    const hub = add(new T.CylinderGeometry(0.07, 0.07, 0.14, 20), chrome, 0, 0, z * 0.13, w);
    hub.rotation.x = Math.PI / 2;
    for (let i = 0; i < 10; i++) { const a = (i * Math.PI) / 5, b = add(box(0.2, 0.032, 0.05), chrome, Math.cos(a) * 0.13, Math.sin(a) * 0.13, z * 0.16, w); b.rotation.z = a; }
    wheels.push(w);
  }
  for (const z of [-0.58, 0.58]) {
    const l = add(new T.SphereGeometry(0.13, 24, 16), std({ color: 0xffffff, emissive: 0xfff1d0, emissiveIntensity: 0.5, roughness: 0.1 }), 2.17, 0.62, z, car);
    l.scale.set(0.62, 0.62, 1.25);
    add(box(0.05, 0.12, 0.34), std({ color: 0x990a08, emissive: 0x700000, roughness: 0.2 }), -2.22, 0.72, z, car);
  }
  add(box(0.04, 0.14, 1), dark, 2.245, 0.42, 0, car);
  for (const s of [-1, 1]) { add(box(0.9, 0.012, 0.012), dark, -0.25, 0.9, s * 0.857, car); add(box(0.17, 0.03, 0.03), chrome, -0.45, 0.8, s * 0.868, car); add(new T.SphereGeometry(0.1, 20, 14), body, 0.62, 1.02, s * 0.9, car).scale.set(0.7, 0.7, 1); }
  const plate = add(new T.PlaneGeometry(0.6, 0.15), std({ map: text([["NR 128 KP"]], { w: 512, h: 128, back: "#f2f2ee", ink: "#15315e", font: "bold 88px sans-serif" }), roughness: 0.4 }), 2.27, 0.42, 0, car);
  plate.rotation.y = Math.PI / 2;
  const eye = new T.Vector3(), at = new T.Vector3();
  // view 0: moving camera and car; view 1: still close-up used for pictures.
  function pose(t, view = 0) {
    car.position.set(-0.9 + t * 1.1, 0, 0.1);
    wheels.forEach((w) => (w.rotation.z = (-t * 1.1) / 0.34));
    if (view === 1) { eye.set(4.3 + t * 0.35, 1.15, 3.6); at.set(0.4, 0.75, -1); }
    else { eye.set(2.3 - t * 0.9, 1.5 + 0.12 * Math.sin(t * 2), 6.1 - t * 0.5); at.set(0.3 + t * 0.35, 1.45, -2.2); }
    camera.position.copy(eye);
    camera.lookAt(at);
  }
  return { name: "street", scene, camera, pose };
}

function room(env) {
  const { scene, camera, add } = base(env, 0.32), r = random(31), box = (x, y, z) => new T.BoxGeometry(x, y, z);
  const R = (x, y, z, k = 0.05) => new RoundedBoxGeometry(x, y, z, 4, k);
  scene.background = new T.Color(0x0b0c0e);
  sun(scene, 6, 5.2, 4.5, 6, 3.6, 0xffdcae);
  const floor = add(new T.PlaneGeometry(8, 8), std({ map: canvas(1024, 1024, wood(8), { repeat: [3, 3] }), roughness: 0.38 }));
  floor.rotation.x = -Math.PI / 2;
  const plaster = (h) => (g, w, y) => { const q = random(4); g.fillStyle = h ? "#888" : "#c3b9a6"; g.fillRect(0, 0, w, y); speckle(g, w, y, q, 5000, 4, 0.05, ["#000", "#fff"]); };
  const wall = std({ map: canvas(512, 512, plaster(0), { repeat: [4, 2] }), bumpMap: canvas(512, 512, plaster(1), { srgb: false, repeat: [4, 2] }), bumpScale: 2, roughness: 0.95 });
  add(box(8, 4.2, 0.1), wall, 0, 2.1, -3);
  add(box(0.1, 4.2, 8), wall, -3.6, 2.1, 0);
  add(box(8, 0.14, 0.05), std({ color: 0xe9e4d8, roughness: 0.5 }), 0, 0.07, -2.93);
  // Rug with a woven pattern
  const rug = (h) => (g, w, y) => {
    const C = ["#7c2f2b", "#d8c39a", "#26404f", "#a9713a"];
    for (let i = 0; i < 32; i++) for (let k = 0; k < 32; k++) { g.fillStyle = h ? grey(110 + 120 * ((i + k) & 1)) : C[(Math.abs(i - 16) + Math.abs(k - 16)) % 7 % 4]; g.fillRect((i * w) / 32, (k * y) / 32, w / 32, y / 32); }
    const q = random(8); for (let i = 0; i < 60000; i++) { g.fillStyle = q() > 0.5 ? "rgba(0,0,0,.16)" : "rgba(255,255,255,.1)"; g.fillRect(q() * w, q() * y, 3, 1); }
  };
  add(box(3.3, 0.025, 2.1), std({ map: canvas(1024, 1024, rug(0)), bumpMap: canvas(1024, 1024, rug(1), { srgb: false }), bumpScale: 1, roughness: 1 }), 0.1, 0.015, -0.4);
  // Sofa
  const weave = (h) => (g, w, y) => { g.fillStyle = h ? "#888" : "#47636a"; g.fillRect(0, 0, w, y); for (let i = 0; i < 64; i++) for (let k = 0; k < 64; k++) { const o = (i + k) & 1; g.fillStyle = h ? (o ? "#ccc" : "#444") : o ? "rgba(255,255,255,.09)" : "rgba(0,0,0,.12)"; g.fillRect(i * 4, k * 4, 4, 4); } };
  const cloth = std({ map: canvas(256, 256, weave(0), { repeat: [5, 5] }), bumpMap: canvas(256, 256, weave(1), { srgb: false, repeat: [5, 5] }), bumpScale: 1, roughness: 0.96 });
  add(R(2.5, 0.3, 0.95, 0.08), cloth, 0, 0.3, -2.1);
  for (const x of [-0.58, 0.58]) { add(R(1.13, 0.2, 0.85, 0.08), cloth, x, 0.52, -2.02); add(R(1.13, 0.56, 0.24, 0.1), cloth, x, 0.85, -2.45).rotation.x = -0.16; }
  for (const x of [-1.3, 1.3]) add(R(0.24, 0.62, 1, 0.09), cloth, x, 0.42, -2.1);
  const pillow = (c, x, a) => { const p = add(new T.SphereGeometry(0.27, 32, 24), std({ color: c, roughness: 0.95, bumpMap: cloth.bumpMap }), x, 0.84, -2.2); p.scale.set(1, 0.9, 0.42); p.rotation.set(-0.25, a, 0); };
  pillow(0xc98a2c, -0.85, 0.3);
  pillow(0x8d2f27, 0.86, -0.3);
  // Low table with cups and a book
  const oak = std({ map: canvas(512, 512, wood(3)), roughness: 0.42 });
  add(R(1.2, 0.06, 0.62, 0.025), oak, 0.1, 0.42, -0.55);
  for (const x of [-0.45, 0.65]) for (const z of [-0.78, -0.32]) add(new T.CylinderGeometry(0.022, 0.016, 0.4, 14), oak, x, 0.2, z);
  const glaze = (c) => new T.MeshPhysicalMaterial({ color: c, roughness: 0.28, clearcoat: 0.8, clearcoatRoughness: 0.1, side: T.DoubleSide });
  const cup = (c, x, z) => { add(new T.LatheGeometry([[0, 0], [0.045, 0], [0.055, 0.02], [0.062, 0.1], [0.057, 0.1], [0.05, 0.025], [0, 0.02]].map((p) => new T.Vector2(...p)), 40), glaze(c), x, 0.452, z); add(new T.TorusGeometry(0.03, 0.008, 10, 24), glaze(c), x + 0.075, 0.505, z); };
  cup(0xe9e2d2, 0.42, -0.5);
  cup(0x2f6a78, 0.22, -0.7);
  const book = (title, c, x, y, z, a) => { const t = text([[title, "bold 64px serif", 120], ["A field guide", "34px serif", 200]], { w: 512, h: 384, back: c, ink: "#f3ead6" }); const p = std({ color: 0xe8e0cc, roughness: 0.9 }); add(box(0.34, 0.035, 0.25), [p, p, std({ map: t, roughness: 0.55 }), p, p, p], x, y, z).rotation.y = a; };
  book("FYNBOS", "#2c4a35", -0.2, 0.468, -0.52, 0.25);
  // Shelf with lettered spines
  add(box(1.5, 0.05, 0.3), oak, -2.35, 1.35, -2.78);
  add(box(1.5, 0.05, 0.3), oak, -2.35, 1.95, -2.78);
  const names = ["ATLAS", "BIRDS", "MAPS", "STARS", "TREES", "RIVERS", "STONE", "TIDES", "WIND", "SALT", "IRON", "MOSS"];
  for (const y of [1.375, 1.975]) { let x = -3.03; for (let i = 0; i < 12 && x < -1.7; i++) { const w = 0.07 + 0.05 * r(), h = 0.3 + 0.12 * r(), c = `hsl(${r() * 360},${25 + 30 * r()}%,${20 + 24 * r()}%)`; const t = canvas(128, 512, (g) => { g.fillStyle = c; g.fillRect(0, 0, 128, 512); g.fillStyle = "#ead9a8"; g.fillRect(0, 40, 128, 8); g.fillRect(0, 464, 128, 8); g.translate(64, 256); g.rotate(Math.PI / 2); g.font = "bold 82px sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(names[(i + (y > 1.5 ? 5 : 0)) % 12], 0, 4); }); const p = std({ color: c, roughness: 0.7 }); add(box(w, h, 0.2), [p, p, p, p, std({ map: t, roughness: 0.6 }), p], x + w / 2, y + h / 2, -2.76); x += w + 0.006; } }
  // Picture, lamp, plant
  add(box(1.5, 0.86, 0.05), std({ color: 0x1a1512, roughness: 0.4 }), 0.1, 1.95, -2.93);
  add(new T.PlaneGeometry(1.38, 0.74), std({ roughness: 0.6, map: canvas(1104, 592, (g, w, h) => { const q = random(6), s = g.createLinearGradient(0, 0, 0, h); s.addColorStop(0, "#e9b872"); s.addColorStop(0.6, "#d9774b"); g.fillStyle = s; g.fillRect(0, 0, w, h); g.fillStyle = "#fbe6b8"; g.beginPath(); g.arc(760, 190, 70, 0, 7); g.fill(); for (let k = 0; k < 4; k++) { g.fillStyle = ["#9a4b3f", "#70394a", "#472b45", "#241d33"][k]; g.beginPath(); g.moveTo(0, h); for (let x = 0; x <= w; x += 24) g.lineTo(x, 300 + k * 60 + Math.sin(x / (130 - k * 20) + k) * 36 + q() * 12); g.lineTo(w, h); g.fill(); } g.fillStyle = "#f7e9cf"; g.font = "bold 58px serif"; g.fillText("NAMAQUALAND 1978", 48, 556); }) }), 0.1, 1.95, -2.9);
  add(new T.CylinderGeometry(0.16, 0.17, 0.03, 32), std({ color: 0x3a3028, metalness: 0.7, roughness: 0.35 }), 1.85, 0.02, -2.35);
  add(new T.CylinderGeometry(0.014, 0.014, 1.5, 12), std({ color: 0xb58d4a, metalness: 1, roughness: 0.28 }), 1.85, 0.77, -2.35);
  add(new T.CylinderGeometry(0.16, 0.25, 0.3, 40, 1, true), std({ color: 0xf0ddb8, emissive: 0xffbb66, emissiveIntensity: 0.55, side: T.DoubleSide, roughness: 1 }), 1.85, 1.6, -2.35).castShadow = false;
  const bulb = new T.PointLight(0xffb36a, 2.2, 5);
  bulb.position.set(1.85, 1.55, -2.35);
  scene.add(bulb);
  add(new T.CylinderGeometry(0.2, 0.15, 0.34, 40), glaze(0xb9603f), -2.1, 0.17, -1.55);
  const leaves = [];
  for (let i = 0; i < 5; i++) ball(r, 75, new T.Vector3(-2.1 + (r() - 0.5) * 0.3, 0.62 + 0.11 * i, -1.55 + (r() - 0.5) * 0.3), new T.Vector3(0.3, 0.2, 0.3), leaves);
  foliage(scene, std({ map: leafMap(), alphaTest: 0.45, side: T.DoubleSide, roughness: 0.5 }), leaves, 0.2, 9);
  // A ball that rolls over the rug
  const toy = add(new T.SphereGeometry(0.13, 40, 28), std({ roughness: 0.35, map: canvas(512, 256, (g) => { for (let i = 0; i < 8; i++) { g.fillStyle = ["#d23b2e", "#f1ead8", "#2d62a3", "#f0b93a"][i % 4]; g.fillRect(i * 64, 0, 64, 256); } }) }), 0, 0.158, 0.25);
  function pose(t, view = 0) {
    toy.position.x = -0.9 + t * 0.8;
    toy.rotation.z = (-t * 0.8) / 0.13;
    if (view === 1) { camera.position.set(0.95 + t * 0.2, 1, 0.9); camera.lookAt(-0.25, 0.68, -1.7); }
    else { camera.position.set(1.5 - t * 0.55, 1.35 + 0.06 * Math.sin(t * 2), 1.9 - t * 0.25); camera.lookAt(-0.35 + t * 0.2, 0.95, -2); }
  }
  return { name: "room", scene, camera, pose };
}
