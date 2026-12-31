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
  for (const m of process.argv.includes("--hot")
    ? ["off", "on", "hot", "on", "fast"]
    : process.argv.includes("--matrix")
      ? ["off", "split", "on", "matrix", "on", "fast"]
      : process.argv.includes("--full")
        ? ["off", "split", "on", "fast"]
        : ["off", "fast"]) {
    if (m === "matrix" && (await mode.locator("[value=matrix]").isDisabled()))
      throw Error("Matrix feature unavailable");
    await mode.selectOption(m);
    await p.waitForFunction(
      (v) => document.querySelector("output").textContent.endsWith("/ " + v),
      m,
      { timeout: 165000 },
    );
    console.log(await p.locator("output").textContent());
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
