# PrioriNet

GPU graph layout that renders high-priority nodes first, so something appears
before the full layout finishes!

Nodes are scored by a priority metric, split into `k` phases, and laid out with
cuGraph's ForceAtlas2 one phase at a time. Each phase streams to the frontend as
soon as it's ready. On a 2.5M-node graph the first fifth appears in 10.7s, where
plain FA2 takes 49.9s to show anything.

<img width="1920" height="1080" alt="dataset8_pca_sequential_graph-only_2-phase_fix=both" src="https://github.com/user-attachments/assets/1d594247-c262-40bb-a899-51561656f625" />


## Requirements

- NVIDIA GPU + RAPIDS (`cudf`, `cugraph`, `nx-cugraph`), CUDA 12
- Python 3.11+, `pandas`, `scikit-learn`, `scipy`, `aiohttp`, `pyarrow`
- Node 18+ for the frontend
- `nvcc` for the metric kernels — run `metrics/metric_kernels/build.sh` once

## Run

```bash
cd priorinet
python init_layout.py \
  --node_path=../data/activsg70k_nodes.csv \
  --edge_path=../data/activsg70k_edges.csv \
  --phase_count=3 --phase_mode=sequential --priority_mode=pca \
  --pca_metrics pagerank degree_centrality \
  --enable_batching --max_iter=500
```

Starts Vite, opens a browser, streams each phase as it lands.

| flag | effect |
|---|---|
| `--headless` | no browser; still runs the server and captures a screenshot |
| `--layout_only` | no Vite, WebSocket, Arrow or frontend. Use this for timing |
| `--run_metrics` | compute the six aesthetic metrics per phase |
| `--iter_allocation=divided` | give each phase `max_iter/k` instead of the full count |
| `--max_edges=N` | cap the edge list; needed for large graphs on small cards |

## Structure

```
priorinet/
  graph.py           phase splitting, PCA/domain priority, FA2 calls,
                     the six aesthetic metrics, parallel worker pool
  init_layout.py     CLI, Arrow/WebSocket streaming, timing instrumentation
  spec.py            LayoutSpec — every tunable in one dataclass
  fa2_baseline.py    single-pass FA2 for comparison, same harness and timers

benchmarks/
  benchmark.sh       four block sweep

metrics/metric_kernels/
  metrics.cu         CUDA implementations of all six metrics
  metrics_api.py     ctypes binding + the CPU reference oracle
  validate.py        CPU-vs-GPU harness, incl. adversarial layouts
  build.sh           nvcc -> libmetrics.so (arch detected from the GPU)

greedy/              metric optimiser for the metric-validity section
frontend/            deck.gl renderer, Vite, with capture.mjs for automated screenshots
vis_tool_tests/      benchmarks of existing web graph-vis tools (Reagraph, deck.gl,
                     Cosmos GL, Stardust, PyGraphistry, GraphWaGu) for comparison
```

## Priority metrics

`--priority_mode` takes any NetworkX node centrality, plus `pca` and `random`.
PCA mode rank-normalises several graph metrics and takes PC1:

```bash
--priority_mode=pca --pca_metrics pagerank degree_centrality eigenvector_centrality
```

Domain attributes blend in by weighted sum, weights summing to < 1:

```bash
--domain_cols base_kv bus_type --domain_weights 0.3 0.3
```

## Notes
**Parallel mode** lays out every phase independently. Faster overall, slower to
first render, and it drops every edge crossing a phase boundary. At 5 phases
only ~27% of edges survive and the last phase is usually empty. Fine for
throughput; not usable for measuring layout quality.

**Anchoring.** Default `anchor_mode=free` seeds earlier phases' positions but
lets them move. `pinned` freezes them via `vertex_mobility=0`.
