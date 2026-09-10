# vis_tool_tests

Benchmarks of existing web graph-visualization tools on a common dataset, used
as the comparison baseline for PrioriNet. Each tool loads `dataset_2` and logs
its stage timings (parse, transform, layout, render) to the browser console; a
puppeteer runner drives it headlessly and writes one JSON per run.

Migrated from the standalone `Visualization_Tool_Tests` repo, which is kept
as-is as a backup.

## Tools

| tool | `?tool=` | where |
|---|---|---|
| Reagraph | `reagraph` | `src/tools/ReagraphScript.jsx` |
| deck.gl | `deckgl` | `src/tools/DeckGLScript.jsx` |
| Cosmos GL | `cosmosgl` | `src/tools/CosmosGLScript.jsx` |
| Stardust | `stardust` | `src/tools/stardust/` (plain JS in an iframe) |
| PyGraphistry | — | `src/tools/pygraphistry/` (Python, hosted service) |
| GraphWaGu | — | `GraphWaGu/` (vendored fork, own Vite app) |

The first four share one React app: pick a tool from the dropdown, or drive it
by URL with `?tool=<name>&edges=<n>`.

## Run

```bash
npm install
npm run dev          # http://localhost:5173/?tool=reagraph&edges=49760
```

Benchmarks, one JSON per run into `results/`:

```bash
PORT=5273 npm run dev -- --port 5273 &
node bench_runner.mjs reagraph 49760
```

The runner imports puppeteer from PrioriNet's `frontend/node_modules`, so
install that first. It runs headed by default (`HEADED=0` to disable) — headless
Chrome has no GPU on this machine and falls back to SwiftShader.

GraphWaGu is a separate app with its own deps, driven through the `__gwBench`
hook added to `Page.tsx`:

```bash
cd GraphWaGu && npm install && npm run dev
node gw_runner.mjs 1000      # iterations
```

PyGraphistry uploads to the hosted service, so it needs credentials in a `.env`
(`GRAPHISTRY_USER`, `GRAPHISTRY_PASS`) — not committed:

```bash
pip install -r requirements.txt
python src/tools/pygraphistry/pygraphistry_script.py
```

## Dataset

`dataset_2/` is the single copy — ~50k edges, ~100k nodes, with
`dataset_schema.json` describing the node/edge attributes that drive size,
color and width in each tool. `public/dataset_2` and
`GraphWaGu/public/dataset_2` are symlinks to it so each Vite app can serve it
without a third copy on disk.

## Layout

```
src/App.jsx              tool switcher, reads ?tool= and ?edges=
src/tools/               one module per browser tool
bench_runner.mjs         puppeteer driver for the React app
GraphWaGu/               vendored harp-lab/GraphWaGu + gw_runner.mjs
dataset_2/               the shared benchmark graph
results/                 raw JSON from every run
Dockerfile               builds the frontend and serves dist/ on :4173
```
