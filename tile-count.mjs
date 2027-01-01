// Replay upstream scheduling without allocating activations, weights or a GPU device.
import { Graph } from "./upstream/packages/three-dlss-nr/vendor/opendlss-nr/src/graph.js";
import { Recorder } from "./upstream/packages/three-dlss-nr/vendor/opendlss-nr/src/passes.js";
import {
  geometryFromValid,
  preFusedLayout,
  postFusedLayout,
  upsampleFusedLayout,
} from "./upstream/packages/three-dlss-nr/vendor/opendlss-nr/src/geometry.js";
import assert from "node:assert/strict";

function trace(width, height) {
  const geometry = geometryFromValid(width, height);
  const empty = () => ({});
  const model = {
    blockCount: 71,
    tensor(block) {
      const c = { 48: 256, 56: 128, 62: 64, 66: 32 }[block];
      const byteLength =
        block === 0
          ? preFusedLayout().endWithoutPadding + 16
          : block === 70
            ? postFusedLayout().endWithoutPadding
            : c
              ? upsampleFusedLayout(c * 2, c).endWithoutPadding + 16
              : 0;
      return { byteLength };
    },
    f16Matrix: (_t, _offset, _k, n) => ({
      paddedN: Math.ceil(n / 16) * 16,
      buffer: {},
    }),
    fp8Matrix: (_t, offset, k, n, opts = {}) => ({
      k,
      batchK: opts.batchK ?? k,
      matrixChannels: n,
      byteOffset: offset,
      buffer: {},
    }),
    headScales: empty,
    relativeBias: empty,
    auxOffset: () => 0,
    auxPair: empty,
    auxVector: empty,
  };
  const tensors = {
    allocate: (label, rows, channels, format) => ({
      label,
      rows,
      channels,
      format,
      buffer: {},
    }),
  };
  const rec = new Recorder(null, {}, tensors);
  const graph = new Graph({
    geometry,
    model,
    tensors,
    kernels: {},
    matmul: { pipeline: empty, siluTableFor: empty },
    window: { pipeline: empty },
  });
  graph.record(rec, tensors.allocate("features", geometry.fullRows, 16, "f32"));
  assert.equal(rec.dispatchCount, 451);
  return rec.passes
    .filter((p) => p.entryPoint === "gemm_fp8")
    .map((p) => {
      const [, k, , , , flags] = rec.params[p.index];
      return { groups: p.x * p.y * p.z, k, flags };
    });
}

import { eligible } from "./retain.js";
export function estimate(width, height) {
  const rows = trace(width, height);
  assert.equal(rows.length, 358);
  let before = 0,
    after = 0,
    selected = 0,
    removedBarriers = 0;
  for (const { groups, k, flags } of rows) {
    assert.equal(k % 32, 0);
    const tiles = k / 32,
      active = eligible(k, flags);
    selected += Number(active);
    // prior store/load and result store/load, 1024 halves each
    before += groups * tiles * 8192;
    after += groups * (active ? 1 : tiles) * 8192;
    // Three barriers per tile vs two per tile plus two outside.
    if (active) removedBarriers += groups * (tiles - 2);
  }
  return { width, height, selected, before, after, removedBarriers };
}
