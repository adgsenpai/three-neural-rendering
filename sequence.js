// Compare signed RGB residuals at fixed screen coordinates. Never export pixels.
export function sequenceMeter(width, height) {
  const n = width * height * 4;
  const previous = new Int16Array(n);
  let i = 0;
  return (reference, candidate) => {
    for (const p of [reference, candidate])
      if (!(p instanceof Uint8Array) || p.length !== n)
        throw Error("Expected tightly packed RGBA8");
    let sum = 0, max = 0, changed = 0;
    let delta = 0, peak = 0, varying = 0;
    for (let j = 0; j < n; j++) {
      if (j % 4 === 3) continue;
      const error = candidate[j] - reference[j];
      const magnitude = Math.abs(error);
      sum += magnitude;
      max = Math.max(max, magnitude);
      changed += Number(error !== 0);
      if (i) {
        const step = Math.abs(error - previous[j]);
        delta += step;
        peak = Math.max(peak, step);
        varying += Number(step !== 0);
      }
      previous[j] = error;
    }
    const count = width * height * 3;
    const temporal = i ? { mae: delta / count, max: peak, changed: varying } : null;
    return { i: i++, mae: sum / count, max, changed, temporal };
  };
}
