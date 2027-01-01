// Recompute the SPEED.md tables from the raw samples.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const quantile = (a, p) => { a = [...a].sort((x, y) => x - y); const i = (a.length - 1) * p, f = Math.floor(i); return a[f] + ((a[f + 1] ?? a[f]) - a[f]) * (i - f); };
for (const size of [320, 512]) {
  const d = JSON.parse(readFileSync(`results/speed-${size}.json`)), r = JSON.parse(readFileSync(`results/speed-repeat-${size}.json`));
  assert.equal(r.repeats.odd.length, 0);
  for (const mode of d.modes) {
    const s = d.results.filter((x) => x.mode === mode), c = d.checks.filter((x) => x.mode === mode && x.ref === "0"), f = (x) => x.toFixed(2);
    assert.equal(s.length, 120);
    const wall = s.map((x) => x.wall), gpu = s.map((x) => x.gpu);
    console.log(size, mode.padEnd(13), "network", gpu[0] ? f(quantile(gpu, 0.5)) : "-", "frame", f(quantile(wall, 0.5)), "p95", f(quantile(wall, 0.95)), "under 20 ms", wall.filter((x) => x < 20).length,
      c.length ? `RGB error mean ${f(c.reduce((a, x) => a + x.mae, 0) / c.length)} peak ${Math.max(...c.map((x) => x.max))}` : "");
  }
}
