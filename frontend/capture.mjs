// Captures one PNG per phase + one final screenshot of the PrioriNet graph renderer.
// Usage: node capture.mjs <output_dir> <total_phases>
// Called by capture_layout.py — do not run directly.

import puppeteer from 'puppeteer';
import fs from 'fs';
import path from 'path';

const [outputDir, totalPhasesStr] = process.argv.slice(2);
const totalPhases = parseInt(totalPhasesStr, 10);
const label = process.argv[4] || 'final';
const vitePort = parseInt(process.argv[5] || '5173', 10);
// 6th arg (or PRIORINET_PER_PHASE=1) enables one PNG per phase plus the
// cumulative series, on top of the combined shot.
const perPhase = process.argv[6] === '1' || process.argv[6] === 'true'
              || process.env.PRIORINET_PER_PHASE === '1';
const wsPort = vitePort === 5173 ? 8765 : 8766;

if (!outputDir || isNaN(totalPhases)) {
  console.error('Usage: node capture.mjs <output_dir> <total_phases> [label] [vite_port] [per_phase]');
  process.exit(1);
}

fs.mkdirSync(outputDir, { recursive: true });

const browser = await puppeteer.launch({
  headless: true,
  args: [
    '--no-sandbox',
    '--disable-setuid-sandbox',
    '--enable-unsafe-swiftshader',
  ],
});

const page = await browser.newPage();
await page.setViewport({ width: 1920, height: 1080 });

// Poll until window.__priorinetPhaseReady >= phaseNum
async function waitForPhase(phaseNum, timeoutMs = 120_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const ready = await page.evaluate(() => window.__priorinetPhaseReady || 0);
    if (ready >= phaseNum) return;
    await new Promise(r => setTimeout(r, 200));
  }
  throw new Error(`Timeout waiting for phase ${phaseNum}`);
}

// Extra settle time for WebGL to finish painting
async function settle(ms = 300) {
  await new Promise(r => setTimeout(r, ms));
}

console.log(`Navigating to renderer (screenshot mode, ${totalPhases} phases, port ${vitePort})...`);
await page.goto(`http://localhost:${vitePort}?screenshot=1`, { waitUntil: 'networkidle0', timeout: 30_000 });

console.log(`Waiting for all ${totalPhases} phases...`);
try {
  await waitForPhase(totalPhases);
} catch (e) {
  console.error(e.message);
  await browser.close();
  process.exit(1);
}
await settle(1500);
const finalPath = path.join(outputDir, `${label}.png`);
await page.screenshot({ path: finalPath, fullPage: false });
console.log(`Captured: ${finalPath}`);

// Per-phase captures.
//
// Done AFTER every phase has streamed, not as each arrives, for two reasons:
// the layout has settled so a phase is shown in its final position rather than
// mid-refinement, and the camera is fitted once to the full graph and then held
// fixed, so every image shares one frame of reference and the PNGs can be
// compared or stacked directly. Capturing incrementally would refit the camera
// per phase and rescale each shot differently.
if (perPhase && totalPhases > 1) {
  const hasControls = await page.evaluate(
    () => typeof window.__priorinetShowOnlyPhase === 'function');
  if (!hasControls) {
    console.warn('Per-phase capture requested but the renderer exposes no ' +
                 'phase controls; skipping (is the frontend up to date?)');
  } else {
    // Freeze the camera on the full graph so phases share a frame of reference.
    await page.evaluate(() => window.__priorinetFitBounds());
    await settle(400);

    for (let p = 1; p <= totalPhases; p++) {
      await page.evaluate((ph) => window.__priorinetShowOnlyPhase(ph), p);
      await settle(500);
      const out = path.join(outputDir, `${label}_phase${p}.png`);
      await page.screenshot({ path: out, fullPage: false });
      console.log(`Captured: ${out}`);
    }

    // Cumulative view: phases 1..p together, which is what the pipeline
    // actually looks like as it streams.
    for (let p = 1; p < totalPhases; p++) {
      await page.evaluate((ph) => {
        const hide = [];
        for (let i = ph + 1; i <= (window.__priorinetTotalPhases || 0); i++) hide.push(i);
        window.__priorinetSetHiddenPhases(hide);
      }, p);
      await settle(500);
      const out = path.join(outputDir, `${label}_cumulative${p}.png`);
      await page.screenshot({ path: out, fullPage: false });
      console.log(`Captured: ${out}`);
    }

    await page.evaluate(() => window.__priorinetShowAllPhases());
  }
}

await browser.close();

// Signal backend to shut down immediately
await fetch(`http://localhost:${wsPort}/done`, { method: 'POST' }).catch(() => {});

console.log('Done.');
