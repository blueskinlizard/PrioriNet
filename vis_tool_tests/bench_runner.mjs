/* Headless runner for the visualization-tool benchmarks.
 *
 * Each tool prints its stage timings to the browser console; this drives the
 * app with ?tool=&edges=, captures those lines, and writes one JSON per run.
 * Reagraph has no explicit iteration loop (it runs its own FA2 internally), so
 * its layout time is whatever its onLayoutChange callback reports.
 */
import puppeteer from '../frontend/node_modules/puppeteer/lib/puppeteer/puppeteer.js';
import { writeFileSync } from 'fs';

const PORT = process.env.PORT || 5273;
const TOOL = process.argv[2];
const EDGES = process.argv[3] || '49760';
const WAIT = Number(process.argv[4] || 420000);   // ms budget per run
const EXTRA = process.argv[5] || '';

// Headed on the live X display: headless Chrome has no GPU here and falls back
// to SwiftShader, under which Cosmos GL managed 528 of 1,000 iterations in 900s.
// ANGLE-over-Vulkan puts WebGL on the discrete RTX 4050 rather than the iGPU.
const HEADED = process.env.HEADED !== '0';
const browser = await puppeteer.launch({
  headless: HEADED ? false : 'new',
  args: ['--no-sandbox', '--disable-dev-shm-usage',
         '--enable-gpu', '--ignore-gpu-blocklist',
         '--enable-unsafe-webgpu', '--enable-webgpu-developer-features',
         '--enable-features=Vulkan,VulkanFromANGLE', '--use-angle=vulkan',
         '--max-old-space-size=8192'],
});
const page = await browser.newPage();
await page.setViewport({ width: 1600, height: 1000 });

const lines = [];
page.on('console', m => {
  const t = m.text();
  lines.push(t);
  if (/ms|Total|Parsing|Layout|Simulation|Transform|Prep/i.test(t)) {
    console.log(`  [${TOOL}] ${t}`);
  }
});
page.on('pageerror', e => console.log(`  [${TOOL}] PAGE ERROR: ${e.message}`));

const url = `http://localhost:${PORT}/?tool=${TOOL}&edges=${EDGES}` + (EXTRA ? `&${EXTRA}` : '');
console.log(`\n=== ${TOOL} @ ${EDGES} edges ===`);
const t0 = Date.now();
await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });

// Wait for a "total" line, or until the budget runs out.
const deadline = Date.now() + WAIT;
while (Date.now() < deadline) {
  const done = TOOL === 'cosmosgl'
    ? lines.some(l => /simulation 1k iterations/i.test(l))
    : TOOL === 'reagraph'
    ? lines.some(l => /render complete/i.test(l))
    : lines.some(l => /total time/i.test(l));
  if (done) break;
  await new Promise(r => setTimeout(r, 1000));
}
// The completion line is logged just before the extent check; without a grace
// period the runner exits before that second message arrives.
await new Promise(r => setTimeout(r, 1500));
const wall = Date.now() - t0;
console.log(`  [${TOOL}] harness wall clock: ${wall}ms`);

writeFileSync(`results/results_${TOOL}_${EDGES}.json`,
  JSON.stringify({ tool: TOOL, edges: Number(EDGES), wall_ms: wall, lines }, null, 1));
await browser.close();
