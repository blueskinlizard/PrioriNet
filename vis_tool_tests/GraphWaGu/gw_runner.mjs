/* Drives GraphWaGu from the command line via the __gwBench hook added to
 * Page.tsx, bypassing the file-picker + button GUI flow. */
import puppeteer from '../../frontend/node_modules/puppeteer/lib/puppeteer/puppeteer.js';

const ITERS = Number(process.argv[2] || 1000);
const WAIT  = Number(process.argv[3] || 600000);
const THETA = process.argv[4] ? Number(process.argv[4]) : undefined;

const browser = await puppeteer.launch({
  headless: false,                       // headless has no GPU on this machine
  args: process.env.IGPU === '1'
    ? ['--no-sandbox','--disable-dev-shm-usage','--enable-gpu',
       '--enable-unsafe-webgpu','--enable-webgpu-developer-features',
       '--max-old-space-size=8192']
    : process.env.SOFTWARE === '1'
    ? ['--no-sandbox','--disable-dev-shm-usage','--enable-unsafe-webgpu',
       '--enable-webgpu-developer-features','--use-angle=swiftshader',
       '--enable-unsafe-swiftshader','--max-old-space-size=8192']
    : ['--no-sandbox', '--disable-dev-shm-usage',
       '--enable-gpu', '--ignore-gpu-blocklist',
       '--enable-unsafe-webgpu', '--enable-webgpu-developer-features',
       '--enable-features=Vulkan,VulkanFromANGLE', '--use-angle=vulkan',
       '--max-old-space-size=8192'],
});
const page = await browser.newPage();
await page.setViewport({ width: 1600, height: 1000 });

const lines = [];
page.on('console', m => { const t = m.text(); lines.push(t);
  if (/GraphWaGu|ms|Iteration|Completed/i.test(t)) console.log('  ' + t); });
page.on('dialog', async d => { console.log('  DIALOG: ' + d.message().slice(0,120)); await d.dismiss(); });
page.on('pageerror', e => console.log('  PAGE ERROR: ' + e.message.slice(0,160)));

await page.goto('http://localhost:3000/GraphWaGu/', { waitUntil: 'networkidle2', timeout: 60000 });

const gpu = await page.evaluate(async () => {
  if (!navigator.gpu) return 'no navigator.gpu';
  const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!a) return 'no adapter';
  const i = await a.requestAdapterInfo?.();
  return `${i?.vendor||'?'} / ${i?.architecture||'?'} / ${i?.description||'?'}`;
});
console.log('  WebGPU: ' + gpu);

await page.waitForFunction('typeof window.__gwBench === "function"', { timeout: 30000 })
  .catch(() => console.log('  __gwBench never installed (WebGPU init failed?)'));

const t0 = Date.now();
await page.evaluate((it, th) => window.__gwBench('/GraphWaGu/dataset_2/graph.json', it, th), ITERS, THETA);

const deadline = Date.now() + WAIT;
let result = null;
let iterProbe = -1;
while (Date.now() < deadline) {
  result = await page.evaluate(() => window.__gw_result || null);
  if (result) break;
  // The DOM label carries live progress; read it so a stall is distinguishable
  // from slow-but-advancing.
  const label = await page.evaluate(() => document.querySelector('.out')?.innerText || '');
  const m = label.match(/Iteration (\d+)/);
  if (m) {
    const n = Number(m[1]);
    if (n !== iterProbe) { iterProbe = n; process.stdout.write(`\r  at iteration ${n}   `); }
  }
  await new Promise(r => setTimeout(r, 2000));
}
if (!result) {
  const diag = await page.evaluate(() => ({
    hookPresent: typeof window.__gwBench === 'function',
    label: document.querySelector('.out')?.innerText || '(none)',
    alertShown: !!document.querySelector('h1.header'),
  }));
  console.log(`\n  stalled at iteration ${iterProbe} | hook=${diag.hookPresent} ` +
              `label="${diag.label}" webgpuAlert=${diag.alertShown}`);
}
console.log(result
  ? `  RESULT: layout ${result.totalMs.toFixed(0)}ms over ${result.iterations} iterations` +
    ` (drain +${(result.drainMs||0).toFixed(0)}ms, coolingFactor ${result.coolingFactor})`
  : `  no result within ${WAIT}ms`);
console.log(`  harness wall clock: ${Date.now() - t0}ms`);
await browser.close();
