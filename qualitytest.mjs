// node qualitytest.mjs stills|flicker|cut [name=value ...]   Needs local weights. Writes to quality-out/ (ignored).
// scale=0.5 renders at half size and upscales before the pass (stills only).
import { launch } from "./probe.mjs";
import { build } from "esbuild";
import { mkdirSync, writeFileSync } from "node:fs";
const [job = "stills", ...rest] = process.argv.slice(2);
const arg = Object.fromEntries(rest.map((a) => a.split("=")));
const out = arg.out ?? "quality-out";
mkdirSync(out, { recursive: true });
const { outputFiles: [js] } = await build({ entryPoints: ["qualitytest.js"], bundle: true, write: false, format: "esm" });
const net = (arg.net ?? "768x512").split("x").map(Number), border = Number(arg.border ?? 128);
const LOOKS = {
  off: { off: true },
  plain: { plain: true, reject: false, freezeNoise: false, useMask: false },
  ours: {},
};
const looks = arg.looks ? JSON.parse(arg.looks) : LOOKS;
const scenes = (arg.scenes ?? "0,1").split(",").map(Number);
const b = await launch();
try {
  const p = await b.newPage();
  await p.route("**/*", (r) => {
    const u = r.request().url();
    if (u === "http://127.0.0.1/") return r.fulfill({ contentType: "text/html", body: '<!doctype html><script type=module src="/app.js"></script>' });
    if (u === "http://127.0.0.1/app.js") return r.fulfill({ contentType: "application/javascript", body: js.text });
    if (/^http:\/\/127\.0\.0\.1\/weights\/(manifest\.json|model\/stages\/s\d\d\.bin)$/.test(u)) return r.fulfill({ path: new URL(u).pathname.slice(1) });
    return r.abort();
  });
  p.on("console", (m) => { if (!/preparing |deprecated|favicon|ERR_FAILED|Compilation log|external Instance/.test(m.text())) console.log("  ", m.text().slice(0, 600)); });
  p.on("pageerror", (e) => console.error(e.stack));
  await p.goto("http://127.0.0.1/");
  await p.waitForFunction(() => window.ready);
  const t0 = Date.now();
  await p.evaluate((o) => window.start(o), { net, border, network: !arg.nonet, scale: Number(arg.scale ?? 1), kernels: arg.kernels, width: Number(arg.width ?? 1920), height: Number(arg.height ?? 1080) });
  console.log("ready", ((Date.now() - t0) / 1000).toFixed(1), "s");
  if (job === "stills")
    for (const scene of scenes) for (const view of (arg.views ?? "0,1").split(",").map(Number)) {
      const r = await p.evaluate((o) => window.stills(o), { scene, view, looks: arg.nonet ? { off: { off: true } } : looks, lead: Number(arg.lead ?? 8) });
      for (const [k, v] of Object.entries(r)) writeFileSync(`${out}/${["street", "room"][scene]}${view}-${k}.png`, Buffer.from(v, "base64"));
      console.log("stills", scene, view, ((Date.now() - t0) / 1000).toFixed(1), "s");
    }
  else if (job === "cut") {
    const r = {};
    for (const scene of scenes) r[["street", "room"][scene]] = await p.evaluate((o) => window.cut(o), { scene });
    console.log(JSON.stringify(r));
    writeFileSync(`${out}/cut.json`, JSON.stringify(r, null, 1));
  } else {
    const table = {};
    for (const scene of scenes) for (const [k, look] of Object.entries(looks)) {
      const r = await p.evaluate((o) => window.flicker(o), { scene, look, frames: Number(arg.frames ?? 16), still: !!arg.still });
      table[`${["street", "room"][scene]}/${k}`] = r;
      const f = (x) => x.toFixed(3).padStart(8);
      console.log(`${scene} ${k}`.padEnd(18), "out", f(r.output), "added", f(r.added), "p99", f(r.addedP99), "change", f(r.change), "ratio", f(r.added / (r.change || 1)), "detail", f(r.detail), "bright", f(r.brightness), "light", f(r.blockLight), "hue", f(r.blockHue), "mottle", f(r.mottle), "net ms", f(r.networkMs), "pass ms", f(r.passMs), "unmoved", f(r.pictureWithoutMotion));
    }
    writeFileSync(`${out}/${arg.name ?? "flicker"}.json`, JSON.stringify({ net, border, still: !!arg.still, looks, table }, null, 1));
  }
} finally {
  await b.close();
}
