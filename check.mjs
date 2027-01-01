import { launch } from "./probe.mjs";
const browser = await launch();
try {
  const p = await browser.newPage();
  const errors = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("console", (m) => {
    if (m.type() === "error" && !m.text().includes("404"))
      errors.push(m.text().slice(0, 300));
  });
  await p.goto("http://127.0.0.1:8056/");
  console.log(await p.evaluate(() => window.bench));
  const mode = p.locator("select").first();
  console.log(await mode.locator("option").first().textContent());
  const paths = {
    "--tuned": ["off", "tuned", "on", "hot", "tuned", "matrix", "tuned", "hot", "split", "tuned", "fast"],
    "--hot": ["off", "on", "hot", "on", "fast"],
    "--matrix": ["off", "split", "on", "matrix", "on", "fast"],
    "--full": ["off", "split", "on", "fast"],
  };
  const flag = Object.keys(paths).find((name) => process.argv.includes(name));
  // The first network frame validates the graph. Require a second frame to
  // exercise streamed submission even when Tuned is the first full mode.
  await p.evaluate(() => {
    const output = document.querySelector("output");
    window.viewerFrames = {};
    new MutationObserver(() => {
      const name = output.textContent.split("/ ").at(-1);
      window.viewerFrames[name] = (window.viewerFrames[name] ?? 0) + 1;
    }).observe(output, { childList: true });
  });
  for (const m of paths[flag] ?? ["off", "fast"]) {
    if (await mode.locator(`[value=${m}]`).isDisabled())
      throw Error(`Viewer mode ${m} unavailable`);
    const before = await p.evaluate((name) => window.viewerFrames[name] ?? 0, m);
    await mode.selectOption(m);
    await p.waitForFunction(
      ({ name, before }) => document.querySelector("select").value !== name ||
        window.viewerFrames[name] >= before + 2,
      { name: m, before },
      { timeout: 300000 },
    );
    if ((await mode.inputValue()) !== m)
      throw Error(`${m} failed: ${await p.locator("#notice").textContent()}`);
    const status = await p.locator("output").textContent();
    if (m === "tuned" && !status.startsWith("512 × 320"))
      throw Error(`Unexpected Tuned size: ${status}`);
    console.log(status);
  }
  for (const i of ["1", "2", "3", "0"]) {
    await p.selectOption("#scene", i);
    await p.waitForTimeout(150);
  }
  if (errors.length) throw Error(errors.join(" "));
  console.log("Viewer OK");
} finally {
  await browser.close();
}
