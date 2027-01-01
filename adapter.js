// A new headless Chrome can answer the first request with null while its GPU process restarts.
export async function gpuAdapter(tries = 8) {
  for (let i = 0; i < tries; i++) {
    const a = await navigator.gpu.requestAdapter({
      powerPreference: "high-performance",
    });
    if (a) return a;
    await new Promise((r) => setTimeout(r, 500));
  }
  throw Error("No WebGPU adapter");
}
