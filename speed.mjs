// node speed.mjs --width 512 --height 320 --modes 0,7,15,turbo --blocks 2 --frames 15 --replays 20 --profile 1 --out name
import { execFileSync } from "node:child_process";
import { launch } from "./probe.mjs";
import { build } from "esbuild";
import { writeFileSync } from "node:fs";
const args = Object.fromEntries(process.argv.slice(2).join(" ").split("--").filter(Boolean).map((s) => s.trim().split(" ")));
const { out: name = "local-speed", ...rest } = args;
const { outputFiles: [js] } = await build({ entryPoints: ["speed.js"], bundle: true, write: false, format: "esm" });
const url = "http://127.0.0.1/?" + new URLSearchParams(rest), b = await launch();
const quantile = (a, p) => { a = [...a].sort((x, y) => x - y); const i = (a.length - 1) * p, f = Math.floor(i); return a[f] + ((a[f + 1] ?? a[f]) - a[f]) * (i - f); };
try {
  const p = await b.newPage();
  await p.route("**/*", (r) => {
    const u = r.request().url();
    if (u === url) return r.fulfill({ contentType: "text/html", body: '<!doctype html><body><script type=module src="/app.js"></script>' });
    if (u === "http://127.0.0.1/app.js") return r.fulfill({ contentType: "application/javascript", body: js.text });
    if (/^http:\/\/127\.0\.0\.1\/weights\/(manifest\.json|model\/stages\/s\d\d\.bin)$/.test(u)) return r.fulfill({ path: new URL(u).pathname.slice(1) });
    return r.abort();
  });
  p.on("console", (m) => { if (!/deprecated/.test(m.text())) console.log(m.text().slice(0, 1500)); });
  p.on("pageerror", (e) => console.error(e.stack));
  if (rest.telemetry === "1") {
    await p.exposeFunction("sampleGPU", () => {
      const fields = ["temperature.gpu", "clocks.gr", "clocks.mem", "power.draw",
        "clocks_event_reasons.sw_thermal_slowdown", "clocks_event_reasons.hw_thermal_slowdown",
        "clocks_event_reasons.sw_power_cap"];
      const csv = execFileSync("nvidia-smi", ["--query-gpu=" + fields.join(","),
        "--format=csv,noheader,nounits"], { encoding: "utf8", timeout: 3000 });
      const values = csv.trim().split(",").map(v => v.trim());
      const [celsius, graphicsMHz, memoryMHz, watts] = values.slice(0,4).map(Number);
      if (values.length !== fields.length || values.slice(0,4).some(v => !v || !Number.isFinite(Number(v))) ||
          values.slice(4).some(v => !["Active", "Not Active"].includes(v)))
        throw Error("Telemetry requires one NVIDIA GPU with supported clock event fields");
      const [swThermal, hwThermal, powerCap] = values.slice(4).map(v => v === "Active");
      return { celsius, graphicsMHz, memoryMHz, watts, swThermal, hwThermal, powerCap };
    });
  }
  await p.goto(url);
  const o = await p.evaluate(() => window.bench);
  writeFileSync(name + ".json", JSON.stringify(o));
  if (rest.swap !== undefined) console.log("Completed", o.runs.length, "input sequences");
  else {
  const f = (x) => x.toFixed(2);
  for (const mode of o.modes) {
    const r = o.results.filter((x) => x.mode === mode), g = o.replay.filter((x) => x.mode === mode).map((x) => x.gpu), c = o.checks.filter((x) => x.mode === mode);
    console.log(mode.padEnd(16), r.length ? `frame ${f(quantile(r.map((x) => x.wall), 0.5))} p95 ${f(quantile(r.map((x) => x.wall), 0.95))} ${r[0].gpu ? `network ${f(quantile(r.map((x) => x.gpu), 0.5))} p95 ${f(quantile(r.map((x) => x.gpu), 0.95))}` : ""}` : "",
      g[0] ? `replay ${f(quantile(g, 0.5))} p95 ${f(quantile(g, 0.95))}` : "",
      [...new Set(c.map((x) => x.ref))].map((ref) => { const d = c.filter((x) => x.ref === ref); return `| vs ${ref}: mae ${d.map((x) => f(x.mae)).join("/")} max ${Math.max(...d.map((x) => x.max))}`; }).join(" "));
  }
  if (o.repeats.frames) console.log(`repeated ${o.repeats.frames} frames, different ${o.repeats.odd.length}`, JSON.stringify(o.repeats.odd.slice(0, 12)));
  for (const k of o.kernels) console.log(k.label.padEnd(28), ...["turbo", "7"].filter((m) => k[m]).map((m) => `${m}: rms ${(k[m].rel * 100).toFixed(3)} % changed ${(k[m].changed * 100).toFixed(2)} %  `));
  for (const t of o.profiles.slice(-o.modes.length)) console.log(t.mode, Object.entries(t.sum).sort((a, b) => b[1][0] - a[1][0]).map(([k, [ms, n]]) => `${k}: ${f(ms)} (${n})`).join("\n  "));
  }
} finally { await b.close(); }
