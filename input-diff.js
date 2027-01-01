// Compare linear HDR RGB or velocity XY in tightly packed RGBA16F targets.
import { DataUtils } from "three/webgpu";
export function inputDiff(a, b, channels) {
  if (!(a instanceof Uint16Array && b instanceof Uint16Array) ||
      !a.length || a.length !== b.length || a.length % 4 || ![2,3].includes(channels))
    throw Error("Expected matching half-float targets");
  let changed = 0, sum = 0, max = 0, pixels = 0;
  for (let i = 0; i < a.length; i += 4) {
    let any = false;
    for (let j = i; j < i + channels; j++) {
      const delta = Math.abs(DataUtils.fromHalfFloat(a[j]) - DataUtils.fromHalfFloat(b[j]));
      if (!Number.isFinite(delta)) throw Error("Nonfinite scene input");
      if (delta) { changed++; any = true; }
      sum += delta;
      max = Math.max(max, delta);
    }
    if (any) pixels++;
  }
  return { changed, pixels, max, mae: sum / (a.length / 4 * channels) };
}
