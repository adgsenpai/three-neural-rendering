import * as T from "three/webgpu";
import { texture, screenUV, vec2, vec3, vec4, float, dot } from "three/tsl";
import { nrDisplayTransform } from "./upstream/packages/three-dlss-nr/src/frame/compose.ts";

// Fixed, student, 6 inputs -> 64 ReLU units -> RGB residual.
export function createStudent(renderer, scene, camera, width, height, params) {
  const rt = new T.RenderTarget(width, height, { type: T.HalfFloatType });
  const mat = new T.NodeMaterial();
  const sample = (dx, dy) =>
    nrDisplayTransform(
      texture(rt.texture, screenUV.add(vec2(dx / width, dy / height))).xyz.max(
        float(0),
      ),
    );
  const x = sample(0, 0).toVar();
  const avg = sample(1, 0)
    .add(sample(-1, 0))
    .add(sample(0, 1))
    .add(sample(0, -1))
    .mul(0.25);
  const edge = x.sub(avg).mul(3).toVar();
  let out = x;
  for (const [i, w] of params.w.entries()) {
    const h = dot(x, vec3(...w.slice(0, 3)))
      .add(dot(edge, vec3(...w.slice(3))))
      .add(params.b[i])
      .max(0);
    out = out.add(h.mul(vec3(...params.o[i])));
  }
  mat.fragmentNode = vec4(out.clamp(0, 1), 1);
  mat.toneMapped = mat.depthTest = mat.depthWrite = false;
  const quad = new T.QuadMesh(mat);
  return {
    render(target = null) {
      const saved = renderer.getRenderTarget(),
        cs = renderer.outputColorSpace;
      try {
        renderer.setRenderTarget(rt);
        renderer.render(scene, camera);
        renderer.setRenderTarget(target);
        renderer.outputColorSpace = T.LinearSRGBColorSpace;
        quad.render(renderer);
      } finally {
        renderer.setRenderTarget(saved);
        renderer.outputColorSpace = cs;
      }
    },
    dispose() {
      rt.dispose();
      mat.dispose();
    },
  };
}
