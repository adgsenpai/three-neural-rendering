import { launch } from "./probe.mjs";
import { build } from "esbuild";
import { writeFileSync } from "node:fs";
const {
  outputFiles: [js],
} = await build({
  entryPoints: ["motion.js"],
  bundle: true,
  write: false,
  format: "esm",
});
const trial = process.argv.includes("--retain");
const sequence = process.argv.includes("--sequence");
const page = new URL("http://127.0.0.1/");
if (trial) page.searchParams.set("retain", "1");
if (sequence) page.searchParams.set("sequence", "1");
const url = page.href;
const b = await launch();
try {
  const p = await b.newPage();
  await p.route("**/*", (r) =>
    r.request().url() === url
      ? r.fulfill({
          contentType: "text/html",
          body: '<!doctype html><body><script type=module src="/app.js"></script>',
        })
      : r.request().url() === "http://127.0.0.1/app.js"
        ? r.fulfill({ contentType: "application/javascript", body: js.text })
        : /^http:\/\/127\.0\.0\.1\/weights\/(manifest\.json|model\/stages\/s\d\d\.bin)$/.test(
              r.request().url(),
            )
          ? r.fulfill({ path: new URL(r.request().url()).pathname.slice(1) })
          : r.abort(),
  );
  p.on("console", (m) => console.log(m.text().slice(0, 550)));
  p.on("pageerror", (e) => console.error(e.stack));

  await p.goto(url);
  const out = await p.evaluate(() => window.bench);
  if (!out) throw Error("did not load");

  assertMode(out);
  writeFileSync(
    (trial ? "retain-" : "") + (sequence ? "sequence.json" : "motion.json"),
    JSON.stringify(out, null, 2),
  );
} finally {
  await b.close();
}

function assertMode(out) {
  if (out.trial !== trial) throw Error("Unexpected benchmark mode");
  if (out.sequence !== sequence || out.results.length !== 4)
    throw Error("Incomplete scene set");
  if (sequence) {
    for (const [id, scene] of out.results.entries()) {
      const expected = trial ? (id % 2 ? [15, 7] : [7, 15]) : [0, 7];
      if (scene.id !== id || String(scene.order) !== String(expected) ||
          scene.frames.length || scene.checks.length !== 30)
        throw Error("Invalid sequence");
      for (const [i, c] of scene.checks.entries()) {
        if (c.i !== i || !Number.isFinite(c.mae) ||
            (i === 0 ? c.temporal !== null : !Number.isFinite(c.temporal?.mae)))
          throw Error("Invalid residual sample");
      }
      const steps = scene.checks.slice(1).map(c => c.temporal.mae);
      console.log("scene", id, "mean temporal MAE",
        steps.reduce((a, b) => a + b, 0) / steps.length,
        "peak RGB error", Math.max(...scene.checks.map(c => c.max)));
    }
    return;
  }
  if (!trial) return;
  for (const s of out.results) {
    for (const mask of [7, 15]) {
      const frames = s.frames.filter((f) => f.mask === mask);
      if (
        frames.length !== 30 ||
        frames.some((f) => !(f.wall > 0 && f.gpu > 0))
      )
        throw Error("Incomplete timing data");
    }
    if (s.checks.length !== 3) throw Error("Incomplete image checks");
  }
}
