import { launch } from "./probe.mjs";
import { build } from "esbuild";
import { writeFileSync } from "node:fs";
const {
  outputFiles: [js],
} = await build({
  entryPoints: ["compactbench.js"],
  bundle: true,
  write: false,
  format: "esm",
});
const b = await launch();
try {
  const p = await b.newPage();
  await p.route("**/*", (r) =>
    r.request().url() === "http://127.0.0.1/"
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
  await p.exposeFunction("saveImage", (name, data) => {
    if (/^(student)[0-9]+$/.test(name))
      writeFileSync(
        "pairs/" + name + ".png",
        Buffer.from(data.split(",")[1], "base64"),
      );
  });
  await p.goto("http://127.0.0.1/");
  const out = await p.evaluate(() => window.bench);
  if (!out) throw Error("did not load");

  writeFileSync("compact.json", JSON.stringify(out, null, 2));
} finally {
  await b.close();
}
