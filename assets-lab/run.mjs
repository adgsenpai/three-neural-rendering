// node run.mjs OBJECT unwrap | train FROM TO | test | render SETS | looks      Raw buffers go to work/OBJECT (never committed).
// Network weights, the pinned upstream code and node_modules are read from NR_LAB and served on loopback only.
import { createServer } from 'node:http'; import { createRequire } from 'node:module'; import { homedir } from 'node:os'; import { join } from 'node:path'; import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
const here = new URL('.', import.meta.url).pathname, LAB = process.env.NR_LAB || join(homedir(), 'code/three-nr-5060'), [object, job, ...rest] = process.argv.slice(2), work = join(here, 'work', object); mkdirSync(work, { recursive: true });
const need = createRequire(join(LAB, 'package.json')), { build } = need('esbuild'), { chromium } = createRequire(process.env.PLAYWRIGHT || join(LAB, 'package.json'))('playwright-core');
const bundle = async (f) => (await build({ stdin: { contents: readFileSync(join(here, f), 'utf8').replace("'./neural.js'", JSON.stringify(join(here, 'neural.js'))), resolveDir: LAB, sourcefile: f }, nodePaths: [join(LAB, 'node_modules')], bundle: true, write: false, format: 'esm', target: 'esnext' })).outputFiles[0].text;
const network = ['train', 'test', 'looks'].includes(job), page = await bundle('page.js'), bridge = network && await bundle('bridge.js');
const server = createServer(async (q, r) => {
  const [p, name] = q.url.split('?'), file = (f) => { if (!existsSync(f)) { r.statusCode = 404; return r.end(); } r.end(readFileSync(f)); };
  if (p === '/save' && /^[\w.-]+$/.test(name)) { const parts = []; for await (const c of q) parts.push(c); writeFileSync(join(work, name), Buffer.concat(parts)); return r.end(); }
  if (p === '/') { r.setHeader('Content-Type', 'text/html'); return r.end('<!doctype html><script type="module" src="/page.js"></script>'); }
  if (p.endsWith('.js')) { r.setHeader('Content-Type', 'text/javascript'); return r.end(p === '/page.js' ? page : bridge); }
  if (/^\/neural\/weights\/(manifest\.json|model\/stages\/s\d\d\.bin)$/.test(p)) return file(join(LAB, p.slice(8)));
  if (/^\/(models|work)\/[\w/]+\.\w+$/.test(p)) return file(join(here, p)); r.statusCode = 404; r.end();
}); await new Promise(f => server.listen(0, '127.0.0.1', f));
const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', headless: true, env: { ...process.env, VK_DRIVER_FILES: '/usr/share/vulkan/icd.d/nvidia_icd.json' }, args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--ignore-gpu-blocklist', '--use-angle=vulkan', '--disable-vulkan-surface', '--disable-gpu-watchdog'] });
const tab = await browser.newPage(); tab.on('console', m => { if (m.type() !== 'log' && !/favicon|404|Compilation log|Multiple instances|loseContext/.test(m.text())) console.log(m.text().slice(0, 700)); }); tab.on('pageerror', e => console.log('PAGE', e.message));
const stop = async (c) => { await browser.close(); server.close(); process.exit(c); }, t0 = Date.now(), meta = join(work, job + '.json'), old = job === 'train' && existsSync(meta) ? JSON.parse(readFileSync(meta)) : {};
// 64 baking views on a spiral; 12 test views between them, nearer and farther, at angles the bake never saw.
const TRAIN = Array.from({ length: 64 }, (_, i) => [i * 137.508 % 360, 3 + 62 * (i + .5) / 64, 4.1]), TEST = Array.from({ length: 12 }, (_, i) => [(17 + i * 30 + (i % 3) * 7) % 360, [8, 22, 38, 52][i % 4], [3.6, 4.1, 4.9][i % 3]]);
try {
  // Chrome sometimes drops the very first WebGL context with these flags: load again until it holds.
  for (let k = 0; k < 5; k++) { await tab.goto(`http://127.0.0.1:${server.address().port}/`); await tab.waitForFunction(() => window.ready, null, { timeout: 30000 }); await tab.waitForTimeout(600); if (!await tab.evaluate(() => state()[0])) break; console.log('context lost, loading again'); }
  console.log(JSON.stringify(await tab.evaluate(a => start(...a), [object, network, job === 'render' ? rest : []])), 'start', Date.now() - t0, 'ms');
  const shoot = (...a) => tab.evaluate(a => shoot(...a), a);
  if (job === 'unwrap') writeFileSync(meta, JSON.stringify(await tab.evaluate(() => unwrap('uv', 1024))));
  if (job === 'looks') for (const k of [1, 2, 3, 4, 6, 8]) console.log(k, (await shoot('look' + k, TEST[1], 0, { network: true, looks: k })).gpu);
  if (job === 'train') for (let i = +rest[0]; i < +rest[1]; i++) for (let l = 0; l < 3; l++) old[`v${i}l${l}`] = { view: i, light: l, ...await shoot(`v${i}l${l}`, TRAIN[i], l, { network: true, full: true, looks: 3 }) };
  if (job === 'test') for (let i = 0; i < TEST.length; i++) for (let l = 0; l < 4; l++) old[`t${i}l${l}`] = { view: i, light: l, ...await shoot(`t${i}l${l}`, TEST[i], l, { network: true, full: true, looks: 3 }) };
  if (job === 'render') for (const set of rest) for (let i = 0; i < TEST.length; i++) for (let l = 0; l < 4; l++) await shoot(`t${i}l${l}-${set}`, TEST[i], l, { set });
  if (network && job !== 'looks') writeFileSync(meta, JSON.stringify(old)); console.log('done', Date.now() - t0, 'ms');
} catch (e) { console.log('FAILED', String(e.stack).slice(0, 800), await tab.evaluate(() => state()).catch(() => 'gone')); await stop(1); } await stop(0);
