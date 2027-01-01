import * as T from "three/webgpu";
export function setup() {
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(45, 1.6, 0.1, 100);
  camera.position.z = 4;
  const key = new T.DirectionalLight(0xffeedd, 3);
  key.position.set(2, 4, 3);
  scene.add(key, new T.HemisphereLight(0xddeeff, 0x665544, 1));
  const groups = Array.from({ length: 4 }, () => new T.Group());
  const put = (i, g, color, x = 0, y = 0, z = 0, roughness = 0.35) => {
    const m = new T.Mesh(g, new T.MeshStandardMaterial({ color, roughness }));
    m.position.set(x, y, z);
    groups[i].add(m);
    return m;
  };
  put(0, new T.TorusKnotGeometry(0.8, 0.25, 128, 24), 0xc89753);
  for (let i = 0; i < 15; i++)
    put(
      1,
      new T.SphereGeometry(0.34, 40, 24),
      [0x148f98, 0xeff6fa, 0xcc3140][i % 3],
      ((i % 5) - 2) * 0.76,
      (Math.floor(i / 5) - 1) * 0.79,
      0,
      0.1 + 0.18 * (i % 5),
    );
  for (let i = 0; i < 64; i++)
    put(
      2,
      new T.BoxGeometry(0.27, 0.27, 0.45),
      (i + Math.floor(i / 8)) % 2 ? 0xffecdb : 0x191620,
      ((i % 8) - 3.5) * 0.31,
      (Math.floor(i / 8) - 3.5) * 0.31,
      0.25 * Math.sin(i),
    );
  for (let i = 0; i < 21; i++) {
    const t = i * 0.2992;
    const m = put(
      3,
      new T.ConeGeometry(0.22, 1.3, 6),
      [0x86ba47, 0x195b60, 0xff7437][i % 3],
      Math.cos(t) * 0.82,
      Math.sin(t) * 0.82,
      0.3 * Math.sin(5 * t),
    );
    m.rotation.z = t - Math.PI / 2;
  }
  scene.add(...groups);
  function pose(id, t) {
    groups.forEach((g, i) => (g.visible = i === id));
    groups[id].rotation.y = t;
    scene.background = new T.Color(
      [0x182739, 0x543b52, 0xa7cadd, 0x20271d][id],
    );
  }
  // The boxes differ only in translation and one of two materials.
  // Build the comparison meshes lazily so normal viewers keep their original scene.
  function boxInstancing() {
    const boxes = groups[2].children.slice();
    const colors = new Map();
    for (const mesh of boxes) {
      const key = mesh.material.color.getHex();
      if (!colors.has(key)) colors.set(key, []);
      colors.get(key).push(mesh);
    }
    const batches = [];
    for (const meshes of colors.values()) {
      const batch = new T.InstancedMesh(meshes[0].geometry, meshes[0].material, meshes.length);
      meshes.forEach((mesh, i) => {
        mesh.updateMatrix();
        batch.setMatrixAt(i, mesh.matrix);
      });
      batch.instanceMatrix.needsUpdate = true;
      batch.visible = false;
      groups[2].add(batch);
      batches.push(batch);
    }
    return enabled => {
      for (const mesh of boxes) mesh.visible = !enabled;
      for (const batch of batches) batch.visible = enabled;
    };
  }
  // Reuse WebGPU draw commands while retaining per-object world matrices.
  function boxBundle() {
    const group = groups[2], boxes = group.children.slice();
    const bundle = new T.BundleGroup();
    bundle.static = false;
    for (const mesh of boxes) {
      const copy = mesh.clone();
      copy.frustumCulled = false;
      bundle.add(copy);
    }
    bundle.visible = false;
    group.add(bundle);
    return enabled => {
      for (const mesh of boxes) mesh.visible = !enabled;
      bundle.visible = enabled;
    };
  }
  return { scene, camera, pose, boxInstancing, boxBundle };
}
