import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const med = (xs) => {
  assert.ok(xs.length > 0 && xs.every((v) => Number.isFinite(v) && v > 0));
  const a = [...xs].sort((x, y) => x - y);
  return (a[Math.floor((a.length - 1) / 2)] + a[Math.floor(a.length / 2)]) / 2;
};
for (const file of ["projections", "temporal"]) {
  const r = JSON.parse(readFileSync("results/" + file + ".json"));
  assert.equal(r.results.length, 4);
  for (const row of r.results) {
    assert.equal(row.checks.length, 4);
    assert.equal(row.checks.find((x) => x.mask === 0).diff.image.different, 0);
    assert.equal(
      row.checks.find((x) => x.mask === 3).diff.image.count,
      512 * 320 * 4,
    );
    assert.equal(row.frames.length, file === "projections" ? 8 : 12);
  }
  const ms = [0, 3].map((mask) =>
    med(
      r.results.flatMap((x) =>
        x.frames.filter((y) => y.mask === mask).map((y) => y.wall),
      ),
    ),
  );
  console.log(file, ms);
  for (const k of r.kernels) {
    assert.equal(k.samples.length, 12);
    const speed =
      med(k.samples.map((v) => v.base)) / med(k.samples.map((v) => v.fast));
    console.log(k.name, speed);
    assert.ok(speed > 8);
  }
  if (file === "projections") {
    assert.equal(
      r.results.reduce((n, s) => n + s.frozen[0].e4.different, 0),
      21,
    );
    assert.equal(r.profiles.length, 3);
    for (const profile of r.profiles) {
      const ratio =
        profile
          .filter((p) => ["gemm_fp8", "window_attend"].includes(p.name))
          .reduce((n, p) => n + p.milliseconds, 0) /
        profile.reduce((n, p) => n + p.milliseconds, 0);
      assert.ok(ratio > 0.94 && ratio < 0.96);
    }
  }
}
