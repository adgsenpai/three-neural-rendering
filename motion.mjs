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
const url = trial ? "http://127.0.0.1/?retain" : "http://127.0.0.1/";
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
    trial ? "retain-motion.json" : "motion.json",
    JSON.stringify(out, null, 2),
  );
} finally {
  await b.close();
}

function assertMode(out) {
  if (out.trial !== trial) throw Error("Unexpected benchmark mode");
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
