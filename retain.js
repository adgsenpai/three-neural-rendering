// Experiment only. Preserve the existing grouped rounding and skip all partitioned reductions.
export function eligible(k, flags) {
  return k > 32 && k % 32 === 0 && !(flags & 57344);
}
export function retainAccumulator(code) {
  const marker = (needle, from = 0) => {
    const pos = code.indexOf(needle, from);
    if (pos < 0) throw Error("Unexpected generated WGSL near " + needle);
    return pos;
  };
  const loop = marker("for (var k_base = 0u;");
  const prior = marker("for(var i=0u;i<8u;i++){priorTile[", loop);
  const mma = marker("for(var i=0u;i<32u;i+=16u)", prior);
  const store = marker("subgroupMatrixStore(&resultTile", mma);
  const partition = marker("let partition_width = select(", store);
  const publish = marker("for (var local_row = 0u;", partition);
  // The initial store and final gather use the same lane permutation as hot.js.
  // The K loop still synchronizes both input tiles before and after each use.
  return (
    code.slice(0, loop) +
    "{\n" +
    code.slice(prior, mma) +
    code.slice(loop, prior) +
    "workgroupBarrier();\n" +
    code.slice(mma, store) +
    "workgroupBarrier();\n}\n" +
    code.slice(store, partition) +
    "}\n" +
    code.slice(publish)
  );
}
