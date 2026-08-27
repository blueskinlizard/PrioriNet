import argparse
import asyncio
import fcntl
import io
import json
import platform
import subprocess
import time
import webbrowser
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import warnings

import cudf
import pandas as pd
import pyarrow as pa
from aiohttp import web

# We write benchmark timings into the aiohttp Application after startup. That is
# deprecated in aiohttp but safe here (single writer, no request contention).
warnings.filterwarnings(
    "ignore",
    message="Changing state of started or joined application is deprecated",
    category=DeprecationWarning,
)
import graph as _graph_mod
from graph import Graph, init_worker_pool, shutdown_worker_pool
from spec import LayoutSpec

_cuda_executor = ThreadPoolExecutor(max_workers=1)

# Three distinct time origins. Benchmarks must not conflate them:
#   _PROC_START     process entry, includes pkill + vite boot (harness cost)
#   _DATA_START     CSV read begins (shared with any baseline)
#   _PIPELINE_START data is on GPU; PrioriNet's own work begins here
# Reported metrics are anchored to _PIPELINE_START unless named otherwise.
_PROC_START: float | None = None
_DATA_START: float | None = None
_PIPELINE_START: float | None = None


def ts() -> str:
    """Elapsed since the pipeline start (excludes vite boot + data load)."""
    anchor = _PIPELINE_START if _PIPELINE_START is not None else _PROC_START
    if anchor is None:
        return ""
    return f"  [T+{time.time() - anchor:.1f}s]"


async def websocket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    sec("Frontend")
    print("  Connected")

    phase_count = request.app["phase_count"]

    for phase_num in range(1, phase_count + 1):
        while phase_num not in request.app["phases"]:
            await asyncio.sleep(0.1)

        phase_data = request.app["phases"][phase_num]
        try:
            await ws.send_json(
                {
                    "type": "metadata",
                    "phase": phase_num,
                    "phase_count": phase_count,
                    "is_delta": True,
                    "backend_layout_time": phase_data["layout_time"],
                    "node_count": phase_data["node_count"],
                    "edge_count": phase_data["edge_count"],
                    "edge_opacity": request.app["edge_opacity"],
                }
            )
            await ws.send_bytes(phase_data["layout_bytes"])
            await ws.send_bytes(phase_data["edges_bytes"])
        except Exception:
            return ws
        node_mb = len(phase_data['layout_bytes']) / 1e6
        edge_mb = len(phase_data['edges_bytes']) / 1e6
        print(f"  Phase {phase_num}    | streamed {node_mb:.2f}MB nodes + {edge_mb:.2f}MB edges{ts()}")

        got_ack = False
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                data = json.loads(msg.data)
                if (
                    data.get("type") == "frontend_timings"
                    and data.get("phase") == phase_num
                ):
                    wall_ms = (time.time() - request.app['wall_start']) * 1000
                    fe_total = round(float(data['total_time']))
                    print(
                        f"  Phase {phase_num}    | parse {data['arrow_parsing']}ms  "
                        f"convert {data['data_conversion']}ms  "
                        f"edges {data['edge_preparation']}ms  "
                        f"total {fe_total}ms{ts()}"
                    )
                    request.app["timing"][phase_num] = {
                        "wall_ms": round(wall_ms),
                        "fe_parse_ms": data['arrow_parsing'],
                        "fe_convert_ms": data['data_conversion'],
                        "fe_edges_ms": data['edge_preparation'],
                        "fe_total_ms": fe_total,
                    }
                    got_ack = True
                    if phase_num in request.app.get("phase_acks", {}):
                        request.app["phase_acks"][phase_num].set()
                    break
            elif msg.type == web.WSMsgType.ERROR:
                print(f"WebSocket error: {ws.exception()}")
                await ws.close()
                return ws

        if not got_ack:
            await ws.close()
            return ws

    request.app["frontend_complete"][0] = True
    await ws.close()
    return ws


async def done_handler(request):
    request.app["capture_done"].set()
    return web.Response(text="ok")


async def start_websocket_server(app, port=8765):
    app.router.add_get("/ws", websocket_handler)
    app.router.add_post("/done", done_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "localhost", port, reuse_address=True)
    await site.start()
    print(f"  WebSocket     | ws://localhost:{port}/ws{ts()}")
    return runner


def sec(title):
    print(f"\n─── {title} {'─' * max(0, 47 - len(title))}")


def _port_is_listening(port: int, host: str = "localhost") -> bool:
    """True if anything accepts connections on `port`.

    Checks every address family `host` resolves to: vite binds IPv6 ::1 by
    default, so an IPv4-only probe reports 'not listening' forever.
    """
    import socket
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return False
    for family, socktype, proto, _canon, sockaddr in infos:
        with socket.socket(family, socktype, proto) as s:
            s.settimeout(0.25)
            if s.connect_ex(sockaddr) == 0:
                return True
    return False


def _wait_port_listening(port: int, timeout: float, host: str = "localhost") -> bool:
    """Poll until something accepts connections on `port`. False on timeout."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _port_is_listening(port, host):
            return True
        time.sleep(0.05)
    return False


def _wait_port_free(port: int, timeout: float, host: str = "localhost") -> bool:
    """Poll until nothing is listening on `port` (after killing a prior server).

    Requires two consecutive negative probes: a single refused connect can mean
    the listener's accept backlog is momentarily full rather than that it is gone.
    """
    deadline = time.time() + timeout
    misses = 0
    while time.time() < deadline:
        if _port_is_listening(port, host):
            misses = 0
        else:
            misses += 1
            if misses >= 2:
                return True
        time.sleep(0.05)
    return not _port_is_listening(port, host)


def cleanup_processes():
    try:
        subprocess.run(["pkill", "-f", "vite"], check=False, capture_output=True)
        subprocess.run(["pkill", "-f", "npm run dev"], check=False, capture_output=True)
    except Exception:
        pass


def prepare_arrow_data(layout_cudf, edges_df):
    layout_data = layout_cudf.to_arrow()
    edges_arrow = edges_df.to_arrow()
    layout_sink = io.BytesIO()
    with pa.ipc.new_stream(layout_sink, layout_data.schema) as writer:
        writer.write_table(layout_data)
    layout_bytes = layout_sink.getvalue()
    edges_sink = io.BytesIO()
    with pa.ipc.new_stream(edges_sink, edges_arrow.schema) as writer:
        writer.write_table(edges_arrow)
    edges_bytes = edges_sink.getvalue()
    return layout_bytes, edges_bytes


def _hardware_info() -> dict:
    info = {"cpu": platform.processor() or platform.machine()}
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0:
            info["gpu"] = r.stdout.strip()
    except Exception:
        pass
    return info


def _degree_distribution(edges_cudf, n_nodes: int) -> dict:
    edges_pd = edges_cudf[["source_id", "target_id"]].to_pandas()
    degrees = (
        pd.concat([edges_pd["source_id"], edges_pd["target_id"]])
        .value_counts()
        .reindex(range(n_nodes), fill_value=0)
    )
    return {
        "min": int(degrees.min()),
        "max": int(degrees.max()),
        "mean": round(float(degrees.mean()), 4),
        "median": round(float(degrees.median()), 4),
        "std": round(float(degrees.std()), 4),
    }


def _patch_run_timing(timing: dict, total_s: float, title: str, output_path: str,
                      first_render_ms: int | None = None, layout_done_ms: int | None = None,
                      write_if_missing: bool = False, excluded: dict | None = None,
                      first_render_source: str = "frontend_ack",
                      all_phases_ready_ms: int | None = None,
                      first_render_coverage: dict | None = None,
                      first_phase_ready_ms: int | None = None,
                      headless: bool = False,
                      screenshot: str | None = None):
    """Record run timings.

    All *_ms values are measured from PIPELINE_START (data resident on GPU),
    NOT from process start. Harness costs (vite boot, CSV read, CPU->GPU) are
    reported separately under `excluded_ms` so runs stay comparable across
    machines and so a slow dev-server boot cannot masquerade as layout cost.

      first_render_ms  frontend finished rendering phase 1 (round-trip included)
      layout_done_ms   all backend FA2 calls complete
      total_ms         end of run

    first_render_ms is NOT comparable across phase_modes on its own. Sequential
    paints 1/N of the graph early; parallel paints everything at once and so is
    necessarily later. `first_render_coverage` records how much of the graph that
    first paint actually contained, so the two can be compared honestly.
    """
    if headless:
        # No browser, nothing rendered. Reporting a number here would either be
        # a backend duration wearing a render label, or -- with --headless and a
        # screenshot -- the Puppeteer launch, which happens after every phase is
        # done and so can exceed layout_done_ms. Report phase1_ready instead.
        first_render_ms = None
        first_render_source = "headless — no browser"
    elif first_render_ms is None:
        first_phase = min(timing.keys())
        if "wall_ms" in timing[first_phase]:
            first_render_ms = timing[first_phase]["wall_ms"]
        else:
            first_render_ms = None
            first_render_source = "no_frontend_ack"
    total_ms = round(total_s * 1000)
    phases = {str(k): v for k, v in timing.items()}

    record = {
        "total_time_ms": total_ms,
        "first_render_ms": first_render_ms,
        "first_render_source": first_render_source,
        "timing_anchor": "pipeline_start (data on GPU)",
        "phases": phases,
    }
    if layout_done_ms is not None:
        record["layout_done_ms"] = layout_done_ms
    if all_phases_ready_ms is not None:
        record["all_phases_ready_ms"] = all_phases_ready_ms
    if first_phase_ready_ms is not None:
        # Backend-only: phase 1 renderable. Independent of browser startup, so
        # this is the comparable number when the frontend connects late or a
        # headless screenshot runs after all phases finish.
        record["first_phase_ready_ms"] = first_phase_ready_ms
    if screenshot:
        # Carried here so the filename survives even when no metrics entry
        # existed for the capture step to patch (i.e. --no-metrics runs).
        record["screenshot"] = screenshot
    if first_render_coverage:
        record["first_render_coverage"] = first_render_coverage
    if excluded:
        record["excluded_ms"] = excluded

    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            content = f.read()
            existing = json.loads(content) if content.strip() else []
            patched = 0
            for entry in existing:
                if entry.get("title") == title and "total_time_ms" not in entry:
                    entry.update(record)
                    patched += 1
            if patched == 0 and write_if_missing:
                existing.append({"title": title, **record})
                patched = 1
            f.seek(0)
            f.truncate()
            json.dump(existing, f, indent=2)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)

    exc = excluded or {}
    print()
    print(f"  ── Timing (anchored at pipeline start; harness excluded) ──")
    cov = first_render_coverage or {}
    cov_str = ""
    if cov.get("nodes_total"):
        cov_str = (f"  [{cov['nodes_rendered']:,}/{cov['nodes_total']:,} nodes"
                   f" = {100*cov['nodes_rendered']/cov['nodes_total']:.0f}% of graph]")
    if first_render_ms is None:
        print(f"  first_render  | n/a          ({first_render_source})")
    else:
        print(f"  first_render  | {first_render_ms}ms   ({first_render_source}){cov_str}")
    if first_phase_ready_ms is not None:
        print(f"  phase1_ready  | {first_phase_ready_ms}ms   (backend only"
              f"{cov_str if first_render_ms is None else ''})")
        if (first_render_ms is not None
                and first_render_source == "frontend_ack"
                and layout_done_ms is not None
                and first_render_ms > layout_done_ms):
            print(f"  NOTE          | first_render > layout_done: the frontend "
                  f"connected after layout finished, so it reflects browser")
            print(f"                | startup, not time-to-first-paint. Use "
                  f"phase1_ready ({first_phase_ready_ms}ms) to compare backends.")
    print(f"  layout_done   | {layout_done_ms}ms")
    print(f"  total         | {total_ms}ms")
    if exc:
        print(f"  excluded      | vite {exc.get('vite_boot_ms','?')}ms  "
              f"csv {exc.get('csv_read_ms','?')}ms  "
              f"cpu_to_gpu {exc.get('cpu_to_gpu_ms','?')}ms")
        print(f"  wall_clock    | {exc.get('process_total_ms','?')}ms (incl. excluded)")
    print(f"  ({patched} entr{'y' if patched == 1 else 'ies'} written to {output_path})")


def run_phase_metrics(graph, layout_pd, edges_pd, label, output_path, spec, title=""):
    import cudf
    layout_cudf = cudf.from_pandas(layout_pd)
    edges_cudf = cudf.from_pandas(edges_pd)

    sec_title = f"Metrics: {label}"
    print(f"\n─── {sec_title} {'─' * max(0, 47 - len(sec_title))}")

    E = len(edges_cudf)
    N = len(layout_cudf)

    total_pairs = E * (E - 1) // 2
    crossing_sample_size = min(total_pairs, spec.metric_crossing_samples)
    exhaustive = crossing_sample_size == total_pairs
    stress_sample_nodes = min(N, spec.metric_stress_samples)
    stress_max_hops = spec.metric_stress_max_hops
    np_sample_nodes = min(N, spec.metric_np_samples)

    result = {
        "title": title,
        "label": label,
        "timestamp": datetime.now().isoformat(),
        "graph": {"nodes": N, "edges": E},
        "degree_distribution": _degree_distribution(edges_cudf, N),
        "hardware": _hardware_info(),
    }

    print(f"  Graph         | {N:,} nodes  {E:,} edges")
    dd = result["degree_distribution"]
    print(f"  Degree dist   | min={dd['min']}  max={dd['max']}  mean={dd['mean']:.2f}  median={dd['median']:.0f}  std={dd['std']:.2f}")
    print(f"  Hardware      | {result['hardware'].get('gpu', 'no GPU')}  |  {result['hardware']['cpu']}")
    print()

    def _std_str(r):
        return f" ±{r['score_std']:.4f}" if r.get("iterations", 1) > 1 else ""

    def _iters_str(r):
        n = r.get("iterations", 1)
        return f"  x{n} iters" if n > 1 else ""

    def _report(label, res, detail_fn):
        """Print one metric line, or why it has no value on this input.

        A metric with score=None is undefined here (typically a parallel-mode
        phase with no intra-phase edges), not zero and not perfect.
        """
        if res.get("score") is None:
            print(f"  {label:<19} | n/a     ({res.get('undefined_reason', 'undefined')})")
            return
        print(f"  {label:<19} | {res['score']:.4f}{detail_fn(res)}")

    print(f"  Edge crossings ({'' if exhaustive else 'sampled '}{crossing_sample_size:,} pairs)...")
    eca = graph.metric_edge_crossing_angle(
        layout_cudf, edges_cudf, sample_size=crossing_sample_size,
        iterations=spec.metric_iterations,
    )
    result["edge_crossing_angle"] = eca
    _report("Crossing angle", eca, lambda r: (
        f"{_std_str(r)}  "
        f"({r['crossings_found']:,} crossings / {r['edges_checked']:,} pairs"
        f"{_iters_str(r)}"
        f"  {r['compute_time_ms']:.0f}ms)"))

    print(f"  Angular resolution...")
    ar = graph.metric_angular_resolution(layout_cudf, edges_cudf)
    result["angular_resolution"] = ar
    _report("Angular resolution", ar, lambda r: (
        f"  ({r['nodes_evaluated']:,} nodes  {r['compute_time_ms']:.0f}ms)"))

    print(f"  Edge length uniformity...")
    elu = graph.metric_edge_length_uniformity(layout_cudf, edges_cudf)
    result["edge_length_uniformity"] = elu
    _report("Edge length unif.", elu, lambda r: (
        f"  (CV={r['coefficient_of_variation']:.4f}  "
        f"mean={r['mean_edge_length']:.1f}  {r['compute_time_ms']:.0f}ms)"))

    print(f"  Stress ({stress_sample_nodes:,}/{N:,} nodes)...")
    st = graph.metric_stress(layout_cudf, edges_cudf, sample_nodes=stress_sample_nodes, max_hops=stress_max_hops)
    result["stress"] = st
    _report("Stress", st, lambda r: (
        f"  (normalised={r['normalised_stress']:.4f}  "
        f"{r['pairs_evaluated']:,} pairs  {r['compute_time_ms']:.0f}ms)"))

    print(f"  Neighborhood preservation (k=10, {np_sample_nodes:,}/{N:,} nodes)...")
    np_result = graph.metric_neighborhood_preservation(
        layout_cudf, edges_cudf, k=10, sample_nodes=np_sample_nodes
    )
    result["neighborhood_preservation"] = np_result
    _report("Neighborhood pres.", np_result, lambda r: (
        f"  ({r['nodes_evaluated']:,} nodes  {r['compute_time_ms']:.0f}ms)"))

    no_sample = min(N, 2000)
    print(f"  Node occlusion ({no_sample:,}/{N:,} nodes)...")
    no = graph.metric_node_occlusion(layout_cudf, sample_nodes=no_sample,
                                     iterations=spec.metric_iterations)
    result["node_occlusion"] = no
    _report("Node occlusion", no, lambda r: (
        f"{_std_str(r)}  "
        f"({r['occluded_nodes']:,} / {r['total_nodes']:,} occluded"
        f"{'  x' + str(r['iterations']) + ' iters' if r.get('iterations',1) > 1 else ''}"
        f"  {r['compute_time_ms']:.0f}ms)"))

    graph.save_metrics(result, output_path)
    print(f"\n  Saved → {output_path}")
    return result


def main():
    global _PROC_START, _DATA_START, _PIPELINE_START
    PROC_START = time.time()
    _PROC_START = PROC_START

    parser = argparse.ArgumentParser(
        description="Create visual force-based layout on vite w/ cugraph",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--node_path", metavar="FILE", help="Path of network nodes")
    parser.add_argument("--edge_path", metavar="FILE", help="Path of network edges")
    parser.add_argument("--node_id_col", default="node_id", metavar="COL",
                        help="Column in node CSV to use as node_id")
    parser.add_argument("--source_col", default="source_id", metavar="COL",
                        help="Column in edge CSV to use as source_id")
    parser.add_argument("--target_col", default="target_id", metavar="COL",
                        help="Column in edge CSV to use as target_id")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening browser (for benchmarking)",
    )
    parser.add_argument(
        "--layout_only",
        action="store_true",
        help="Measure layout only: no Vite, no WebSocket, no Arrow serialisation, "
             "no frontend, no screenshot. `total` in the normal path includes all "
             "of that -- on a 3-phase activsg70k run it was 11,960ms against a "
             "layout_done of 4,382ms -- so this exists to time the algorithm "
             "rather than the harness. Also the only way to run graphs whose "
             "serialised phases would not fit in VRAM alongside the layout. "
             "Implies --headless and --no_screenshot.",
    )
    parser.add_argument("--vite_port", type=int, default=5173)
    parser.add_argument(
        "--browser_delay",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Delay before opening the browser. Runs off the critical path, so "
             "this does not gate the layout pipeline.",
    )
    parser.add_argument("--ws_port", type=int, default=8765)
    parser.add_argument(
        "--capture_delay",
        type=float,
        default=0,
        metavar="SECONDS",
        help="Extra seconds to keep server alive after all phases stream (for screenshot capture)",
    )
    parser.add_argument(
        "--metrics_output",
        metavar="FILE",
        default="readability_metrics.json",
        help="Path for readability metrics JSON output",
    )
    parser.add_argument(
        "--metrics_title",
        metavar="STR",
        default="",
        help="Title/label for this benchmark run, stored in metrics JSON",
    )

    # LayoutSpec args
    parser.add_argument("--max_edges", type=int, default=None)
    parser.add_argument("--phase_count", type=int, default=2)
    parser.add_argument("--max_iter", type=int, default=500)
    parser.add_argument("--scaling_ratio", type=float, default=2.0)
    parser.add_argument("--gravity", type=float, default=1.0)
    parser.add_argument("--fragment_gravity_boost", type=float, default=1.0,
                        help="Multiply gravity by this for phases where more than "
                             "--fragment_threshold of vertices have degree<=1. "
                             "Centrality splits shatter sparse graphs, and the "
                             "resulting fragments make FA2's layout expand without "
                             "bound, which costs time because Barnes-Hut scales "
                             "with spatial extent. 50 measured 1.4-1.75x faster on "
                             "the power-grid datasets. 1.0 (default) disables it; "
                             "it changes layouts, so set it for a whole sweep.")
    parser.add_argument("--fragment_threshold", type=float, default=0.35,
                        help="Low-degree fraction above which a phase counts as "
                             "fragmented. See --fragment_gravity_boost.")
    parser.add_argument("--iter_allocation", choices=("full", "divided", "proportional"),
                        default="full",
                        help="How --max_iter is spread across phases. 'full' (default) "
                             "gives every phase the full count, so k phases do k times "
                             "the FA2 iterations of one full-graph run. 'divided' gives "
                             "each phase max_iter/phase_count. 'proportional' scales by "
                             "each phase's share of the nodes.")
    parser.add_argument("--min_phase_iters", type=int, default=50,
                        help="Floor on per-phase iterations under the scaled "
                             "--iter_allocation modes.")
    parser.add_argument("--enable_batching", action="store_true", default=False)
    parser.add_argument("--batching_mode", type=str, default="hierarchical")
    parser.add_argument("--phase_mode", type=str, default="independent")
    parser.add_argument("--priority_mode", type=str, default="random")
    parser.add_argument("--no_stitch_phase", action="store_false", dest="stitch_phase")
    parser.add_argument("--phase_cap", type=float, default=None)
    parser.add_argument("--edge_opacity", type=float, default=0.15)
    parser.add_argument("--prevent_overlapping", action="store_true", default=False)
    parser.add_argument("--node_radius", type=float, default=10.0)
    parser.add_argument("--max_interphase_edges", type=int, default=None)
    parser.add_argument("--mass_min", type=float, default=1.0)
    parser.add_argument("--mass_max", type=float, default=5.0)
    parser.add_argument("--mass_score_source", type=str, default="pc1")
    parser.add_argument("--refinement_mode", type=str, default="none",
                        choices=["none", "promote", "bidirectional"])
    parser.add_argument("--overlap_prelim_split", action="store_true", default=False,
                        help="Sequential only: start phase 1 on a fast degree-rank "
                             "split while PCA computes in the background. Faster "
                             "first paint, but phase 1 is then NOT PCA-ordered — "
                             "do not use when benchmarking the PCA method.")
    parser.add_argument("--anchor_mode", type=str, default="free",
                        choices=["free", "pinned", "boundary"],
                        help="How previous phases' nodes participate in later "
                             "sequential phases. free: simulated then discarded "
                             "(default). pinned: held via vertex_mobility=0. "
                             "boundary: only anchors adjacent to this phase are "
                             "included at all.")
    parser.add_argument("--run_metrics", action="store_true", default=False)
    parser.add_argument("--metric_stress_samples", type=int, default=1000)
    parser.add_argument("--metric_stress_max_hops", type=int, default=5)
    parser.add_argument("--metric_np_samples", type=int, default=5000)
    parser.add_argument("--metric_crossing_samples", type=int, default=2_000_000)
    parser.add_argument("--metric_iterations", type=int, default=1,
                        help="Independent sample draws per sampled metric. Scores "
                             "are averaged and a std reported, so sampling error "
                             "is visible instead of hidden by a single seed.")
    parser.add_argument("--domain_cols", nargs="+", default=None, metavar="COL",
                        help="Node CSV columns to use as domain features in PCA split")
    parser.add_argument("--domain_weights", nargs="+", type=float, default=None, metavar="W",
                        help="Weights for each domain column (must sum to < 1.0)")
    parser.add_argument("--pca_metrics", nargs="+", default=None, metavar="METRIC",
                        help="nx.* function names to use as graph metrics in PCA split (e.g. pagerank degree_centrality betweenness_centrality)")
    parser.add_argument("--verbose", action="store_true", default=False,
                        help="Print detailed per-step progress (timings, ranges, iteration counts)")
    parser.add_argument("--screenshot_dir", metavar="DIR", default=None,
                        help="Directory to save layout screenshot and metadata JSON. "
                             "Defaults to ./screenshots when --headless is set.")
    parser.add_argument("--no_screenshot", action="store_true", default=False,
                        help="Disable automatic screenshot capture even in headless mode.")
    parser.add_argument("--screenshot_phases", action="store_true", default=False,
                        help="Also capture one PNG per phase in isolation, plus a "
                             "cumulative series (phases 1..p). Taken after all "
                             "phases have streamed, with the camera fitted once to "
                             "the full graph and held fixed, so every image shares "
                             "the same frame of reference.")

    args = parser.parse_args()

    # Default screenshot_dir to ./screenshots in headless mode unless disabled.
    # --screenshot_phases is an explicit request to capture, so honour it on its
    # own rather than silently doing nothing without --headless.
    if (not args.no_screenshot and args.screenshot_dir is None
            and (args.headless or args.screenshot_phases)):
        args.screenshot_dir = "./screenshots"

    if args.layout_only:
        args.headless = True
        args.no_screenshot = True
        args.screenshot_dir = None

    cleanup_processes()

    sec("Startup")
    if args.layout_only:
        # No Vite, no WebSocket, no Arrow, no browser. `total` on the normal
        # path is dominated by those (11,960ms vs a 4,382ms layout_done on a
        # 3-phase activsg70k run), and serialising every phase to Arrow is also
        # what puts large graphs over a small card's VRAM.
        vite_process = None
        vite_boot_ms = 0.0
        print("layout_only: skipping Vite / WebSocket / frontend")
    else:
        _wait_port_free(args.vite_port, timeout=5.0)
        print("Starting Vite dev server...")
        vite_env = {**__import__("os").environ,
                    "VITE_PORT": str(args.vite_port),
                    "VITE_WS_PORT": str(args.ws_port)}
        vite_process = subprocess.Popen(
            ["npm", "run", "dev"],
            cwd="../benchmark",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=vite_env,
        )
        if not _wait_port_listening(args.vite_port, timeout=30.0):
            print(f"  WARNING       | vite not listening on :{args.vite_port} after 30s")
        vite_boot_ms = (time.time() - PROC_START) * 1000
        print(f"Vite server running ({vite_boot_ms:.0f}ms harness startup, excluded from metrics)")
    print("Loading data...")

    DATA_START = time.time()
    _DATA_START = DATA_START
    nodes = pd.read_csv(args.node_path)
    edges = pd.read_csv(args.edge_path)
    if args.node_id_col != "node_id":
        nodes = nodes.rename(columns={args.node_id_col: "node_id"})
    if args.source_col != "source_id":
        edges = edges.rename(columns={args.source_col: "source_id"})
    if args.target_col != "target_id":
        edges = edges.rename(columns={args.target_col: "target_id"})
    graph_spec = LayoutSpec(
        max_edges=args.max_edges,
        phase_count=args.phase_count,
        max_iter=args.max_iter,
        scaling_ratio=args.scaling_ratio,
        gravity=args.gravity,
        fragment_gravity_boost=args.fragment_gravity_boost,
        fragment_threshold=args.fragment_threshold,
        iter_allocation=args.iter_allocation,
        min_phase_iters=args.min_phase_iters,
        enable_batching=args.enable_batching,
        batching_mode=args.batching_mode,
        phase_mode=args.phase_mode,
        priority_mode=args.priority_mode,
        stitch_phase=args.stitch_phase,
        phase_cap=args.phase_cap,
        edge_opacity=args.edge_opacity,
        prevent_overlapping=args.prevent_overlapping,
        node_radius=args.node_radius,
        max_interphase_edges=args.max_interphase_edges,
        mass_min=args.mass_min,
        mass_max=args.mass_max,
        mass_score_source=args.mass_score_source,
        refinement_mode=args.refinement_mode,
        anchor_mode=args.anchor_mode,
        overlap_prelim_split=args.overlap_prelim_split,
        verbose=args.verbose,
        run_metrics=args.run_metrics,
        metric_stress_samples=args.metric_stress_samples,
        metric_stress_max_hops=args.metric_stress_max_hops,
        metric_np_samples=args.metric_np_samples,
        metric_crossing_samples=args.metric_crossing_samples,
        metric_iterations=args.metric_iterations,
    )

    start_cpu_gpu = time.time()
    graph = Graph(nodes, edges, graph_spec,
                  domain_cols=args.domain_cols,
                  domain_weights=args.domain_weights,
                  pca_metrics=args.pca_metrics)
    if graph_spec.phase_mode == "parallel":
        init_worker_pool(graph_spec.phase_count)
    cpu_to_gpu_time = (time.time() - start_cpu_gpu) * 1000
    csv_read_ms = (start_cpu_gpu - DATA_START) * 1000
    data_total_ms = (time.time() - DATA_START) * 1000

    # PrioriNet's own work starts here: data is loaded and resident on GPU.
    PIPELINE_START = time.time()
    _PIPELINE_START = PIPELINE_START
    _graph_mod._wall_start = PIPELINE_START

    print(f"  Data loaded   | CSV: {csv_read_ms:.0f}ms  CPU→GPU: {cpu_to_gpu_time:.0f}ms"
          f"  (total {data_total_ms:.0f}ms, excluded from metrics)")
    print(f"  T+0           | pipeline start")

    layout_phase_1 = None
    phase_1_time = None
    layout_1_bytes = edges_1_bytes = None
    _phase1_metrics_args = None

    async def _run_capture(args, total_phases):
        import os
        per_phase_req = getattr(args, "screenshot_phases", False)

        # Sanitise title into a filesystem-safe filename stem
        safe_title = (args.metrics_title or "layout").replace(" | ", "_").replace(" ", "_").replace("/", "-")

        # Same name, just used as a directory when a run produces many images.
        if per_phase_req and total_phases > 1:
            screenshot_dir = Path(args.screenshot_dir) / safe_title
        else:
            screenshot_dir = Path(args.screenshot_dir)
        screenshot_dir.mkdir(parents=True, exist_ok=True)

        capture_script = Path(__file__).parent.parent / "benchmark" / "capture.mjs"
        per_phase = per_phase_req
        capture_cmd = [
            "node", str(capture_script),
            str(screenshot_dir.resolve()),
            str(total_phases),
            safe_title,
            str(args.vite_port),
            "1" if per_phase else "0",
        ]

        if per_phase and total_phases > 1:
            print(f"  Screenshot    | capturing → {screenshot_dir}/"
                  f"  ({total_phases} per-phase + {total_phases - 1} cumulative "
                  f"+ combined)")
        else:
            print(f"  Screenshot    | capturing → {screenshot_dir / safe_title}.png")
        proc = await asyncio.create_subprocess_exec(
            *capture_cmd,
            cwd=str(Path(__file__).parent.parent / "benchmark"),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        # Per-phase capture adds ~1s of settle time per phase, so the fixed
        # 60s budget is not enough once there are several phases.
        cap_timeout = 60 + (2 * total_phases * 3 if per_phase else 0)
        stdout, stderr = await asyncio.wait_for(proc.communicate(),
                                               timeout=cap_timeout)
        if proc.returncode != 0:
            print(f"  Screenshot    | capture failed: {stderr.decode().strip()}")
            return None

        # Path relative to --screenshot_dir, so it still resolves when a
        # per-phase run nests its images in a subdirectory.
        nested = per_phase and total_phases > 1
        rel_main = f"{safe_title}/{safe_title}.png" if nested else f"{safe_title}.png"

        if args.metrics_output and Path(args.metrics_output).exists():
            with open(args.metrics_output) as f:
                entries = json.load(f)
            for entry in entries:
                if entry.get("title") == args.metrics_title:
                    entry["screenshot"] = rel_main
                    if nested:
                        entry["screenshot_dir"] = safe_title
            with open(args.metrics_output, "w") as f:
                json.dump(entries, f, indent=2)
            print(f"  Screenshot    | recorded in {args.metrics_output}")
        return rel_main

    async def run_server():
        app = web.Application()
        app["edge_opacity"] = graph_spec.edge_opacity
        app["wall_start"] = PIPELINE_START
        app["phases"] = {}
        app["capture_done"] = asyncio.Event()
        app["frontend_complete"] = [False]
        app["timing"] = {}
        app["phase_count"] = (
            graph_spec.phase_count + (1 if graph_spec.stitch_phase else 0)
            if graph_spec.enable_batching and graph_spec.batching_mode == "hierarchical"
            else 1
        )
        app["phase_acks"] = {}
        app["metric_futures"] = []
        app["layout_done_ms"] = None

        runner = await start_websocket_server(app, port=args.ws_port)

        # Phase 1 metrics fired after all FA2 calls complete (see end of sequential loop)

        if not args.headless:
            print(f"  Browser       | http://localhost:{args.vite_port}")

            # Opening the browser must not gate the layout pipeline. The WebSocket
            # server is already listening, so the page can connect whenever it is
            # ready; the frontend buffers until phase data arrives.
            async def _open_browser_later():
                await asyncio.sleep(args.browser_delay)
                try:
                    webbrowser.open(f"http://localhost:{args.vite_port}")
                except Exception:
                    pass

            asyncio.create_task(_open_browser_later())

        async def compute_phases():
            if not (
                graph_spec.enable_batching
                and graph_spec.batching_mode == "hierarchical"
            ):
                return

            if graph_spec.phase_mode == "parallel":
                parallel_phase_events = {
                    i: asyncio.Event() for i in range(graph_spec.phase_count)
                }
                loop = asyncio.get_event_loop()

                def on_phase_ready(phase_index):
                    loop.call_soon_threadsafe(parallel_phase_events[phase_index].set)

                graph._phases = graph._phase_split(graph.spec.phase_count)
                graph._completed_layouts = []
                sec("Layout")

                executor_future = asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: graph._force_layout_parallel(
                        phase_ready_callback=on_phase_ready
                    ),
                )

                metric_futures = []

                for i in range(graph_spec.phase_count):
                    await parallel_phase_events[i].wait()
                    phase_num = i + 1
                    start_phase = time.time()
                    new_layout_pd = graph._completed_layouts[i]
                    new_layout_cudf = cudf.from_pandas(new_layout_pd)
                    delta_layout = graph.nodes_df.merge(
                        new_layout_cudf, on="node_id", how="inner"
                    )
                    phase_time = (time.time() - start_phase) * 1000

                    layout_bytes, edges_bytes = prepare_arrow_data(
                        delta_layout, graph.get_phase_edges(i)
                    )

                    app["phases"][phase_num] = {
                        "layout_time": phase_time,
                        "ready_ms": round((time.time() - PIPELINE_START) * 1000),
                        "node_count": len(delta_layout),
                        "edge_count": len(graph.get_phase_edges(i)),
                        "layout_bytes": layout_bytes,
                        "edges_bytes": edges_bytes,
                    }
                    node_mb_p = len(layout_bytes) / 1e6
                    edge_mb_p = len(edges_bytes) / 1e6
                    print(f"  Phase {phase_num}    | {phase_time:.0f}ms  {node_mb_p:.2f}MB + {edge_mb_p:.2f}MB{ts()}")
                    if graph_spec.run_metrics:
                        _lo = delta_layout.to_pandas()
                        _ed = graph.get_phase_edges(i).to_pandas()
                        fut = asyncio.get_event_loop().run_in_executor(
                            None,
                            lambda lo=_lo, ed=_ed, pn=phase_num: run_phase_metrics(
                                graph=graph,
                                layout_pd=lo,
                                edges_pd=ed,
                                label=f"Phase {pn}",
                                output_path=args.metrics_output,
                                spec=graph_spec,
                                title=args.metrics_title,
                            ),
                        )
                        metric_futures.append(fut)

                await executor_future
                # All parallel FA2 workers have returned: this is the parallel
                # equivalent of the sequential loop's layout-done marker.
                app["layout_done_ms"] = round((time.time() - PIPELINE_START) * 1000)
                app["metric_futures"].extend(metric_futures)
                await asyncio.gather(*metric_futures)
                app["phase_acks"][graph_spec.phase_count].set()

            else:
                sec("Layout")
                t_split_start = time.time()
                graph._phases = graph._phase_split(graph_spec.phase_count)
                print(f"  Prelim split  | {(time.time()-t_split_start)*1000:.0f}ms{ts()}")
                graph._completed_layouts = []
                seq_metric_snapshots = []
                for i in range(0, graph_spec.phase_count):
                    if i > 0:
                        await app["phase_acks"][i].wait()
                    start_phase = time.time()
                    layout_phase = await asyncio.get_event_loop().run_in_executor(
                        None, graph.force_layout_phase, i
                    )
                    phase_time = (time.time() - start_phase) * 1000

                    phase_edges = graph.get_phase_edges(i) if graph_spec.enable_batching else graph.edges_df
                    overlap_mean = float('nan')
                    if len(phase_edges) > 0:
                        _ov = Graph.compute_overlap_similarity(phase_edges)
                        if _ov is not None:
                            overlap_mean = _ov['overlap_coeff'].mean()
                    layout_bytes, edges_bytes = prepare_arrow_data(layout_phase, phase_edges)
                    node_mb_s = len(layout_bytes) / 1e6
                    edge_mb_s = len(edges_bytes) / 1e6
                    overlap_str = f"{overlap_mean:.3f}" if overlap_mean == overlap_mean else "N/A"
                    print(f"  Phase {i + 1}    | {phase_time:.0f}ms  overlap {overlap_str}  {node_mb_s:.2f}MB + {edge_mb_s:.2f}MB{ts()}")
                    if graph_spec.run_metrics:
                        cumulative_edges = graph.get_cumulative_edges(i) if i > 0 else phase_edges
                        seq_metric_snapshots.append((
                            layout_phase.to_pandas(),
                            cumulative_edges.to_pandas(),
                            i + 1,
                        ))

                    app["phases"][i + 1] = {
                        "layout_time": phase_time,
                        # Timestamp from pipeline start, not a duration: this is
                        # when the phase became renderable.
                        "ready_ms": round((time.time() - PIPELINE_START) * 1000),
                        "node_count": len(layout_phase),
                        "edge_count": len(phase_edges),
                        "layout_bytes": layout_bytes,
                        "edges_bytes": edges_bytes,
                    }
                    app["phase_acks"][i + 1].set()
                    # Drop this phase's GPU intermediates before the next phase
                    # allocates its own (large graphs are VRAM-bound).
                    del layout_bytes, edges_bytes, phase_edges, layout_phase
                    graph._free_gpu()
                    if graph_spec.verbose:
                        _m = graph.gpu_mem_report(f"after phase {i + 1}")
                        if _m: print(_m)

                # record layout_done_ms: all sequential FA2 calls finished
                app["layout_done_ms"] = round((time.time() - PIPELINE_START) * 1000)

                seq_metric_futures = [
                    asyncio.get_event_loop().run_in_executor(
                        None,
                        lambda lo=lo, ed=ed, pn=pn: run_phase_metrics(
                            graph=graph,
                            layout_pd=lo,
                            edges_pd=ed,
                            label=f"Phase {pn}",
                            output_path=args.metrics_output,
                            spec=graph_spec,
                            title=args.metrics_title,
                        ),
                    )
                    for lo, ed, pn in seq_metric_snapshots
                ]
                app["metric_futures"].extend(seq_metric_futures)

            await app["phase_acks"][graph_spec.phase_count].wait()
            if not graph_spec.stitch_phase:
                return
            stitch_num = graph_spec.phase_count + 1
            print(f"Stitch Phase ({stitch_num}): computing cross-phase edges")
            stitch_edges = graph.get_stitch_edges()
            full_layout = graph.force_layout_phase_stitch()
            empty_layout = graph.nodes_df.head(0)
            layout_bytes, edges_bytes = prepare_arrow_data(empty_layout, stitch_edges)
            if graph_spec.run_metrics:
                run_phase_metrics(
                    graph=graph,
                    layout_pd=full_layout.to_pandas(),
                    edges_pd=graph.edges_df.to_pandas(),
                    label="Final (Stitch)",
                    output_path=args.metrics_output,
                    spec=graph_spec,
                    title=args.metrics_title,
                )

            app["phases"][stitch_num] = {
                "layout_time": 0,
                "node_count": 0,
                "edge_count": len(stitch_edges),
                "layout_bytes": layout_bytes,
                "edges_bytes": edges_bytes,
            }
            print("Stitch phase ready")

        phase_acks = {i: asyncio.Event() for i in range(1, graph_spec.phase_count + 1)}
        app["phase_acks"].update(phase_acks)
        compute_phases_task = asyncio.create_task(compute_phases())
        await asyncio.sleep(0)

        try:
            timeout = 120 if not args.headless else 20
            start = time.time()

            # all_phases_ready_ms: every phase's bytes are serialised and queued.
            # This is NOT the same as layout_done_ms (last FA2 call returning) --
            # it also includes the stitch phase and Arrow serialisation.
            all_phases_ready_ms = None
            captured = False
            captured_name = None
            while not app["frontend_complete"][0]:
                elapsed = time.time() - start
                # --screenshot_phases is an explicit capture request, so it also
                # triggers the headless capture path (puppeteer runs its own
                # browser regardless of whether a UI window was opened).
                _want_capture = args.headless or args.screenshot_phases
                if _want_capture and len(app["phases"]) >= app["phase_count"]:
                    if all_phases_ready_ms is None:
                        all_phases_ready_ms = round((time.time() - PIPELINE_START) * 1000)
                    if not captured and args.screenshot_dir:
                        captured = True
                        captured_name = await _run_capture(args, app["phase_count"])
                        break
                    elif args.capture_delay > 0 and not captured:
                        captured = True
                        try:
                            await asyncio.wait_for(app["capture_done"].wait(), timeout=args.capture_delay)
                        except asyncio.TimeoutError:
                            pass
                        break
                    elif captured:
                        break
                if elapsed > timeout:
                    break
                await asyncio.sleep(0.1)
            await compute_phases_task

            # Read AFTER awaiting the layout task: the screenshot path breaks out
            # of the wait loop before compute_phases() reaches its end, so the
            # marker is still unset at that point.
            layout_done_ms = app.get("layout_done_ms") or all_phases_ready_ms

            if app["metric_futures"]:
                await asyncio.gather(*app["metric_futures"])

            total_s = time.time() - PIPELINE_START

            if args.metrics_output:
                got_frontend = bool(app["timing"])
                # Without a frontend ack we have no render time. Record backend
                # layout durations under their own key rather than passing them
                # off as render times.
                timing = app["timing"] or {
                    phase_num: {"layout_time_ms": round(data["layout_time"])}
                    for phase_num, data in app["phases"].items()
                    if isinstance(data, dict) and "layout_time" in data
                }
                if timing:
                    _patch_run_timing(
                        timing=timing,
                        total_s=total_s,
                        title=args.metrics_title,
                        output_path=args.metrics_output,
                        first_render_ms=(app["timing"][min(app["timing"])]["wall_ms"]
                                         if got_frontend else None),
                        layout_done_ms=layout_done_ms,
                        write_if_missing=not graph_spec.run_metrics,
                        first_render_source=("frontend_ack" if got_frontend
                                             else "backend_only_no_frontend_ack"),
                        all_phases_ready_ms=all_phases_ready_ms,
                        first_phase_ready_ms=(app["phases"].get(1) or {}).get("ready_ms"),
                        headless=args.headless,
                        screenshot=captured_name,
                        first_render_coverage={
                            "nodes_rendered": app["phases"][1]["node_count"],
                            "nodes_total": int(len(graph.nodes_df)),
                            "phase_mode": graph_spec.phase_mode,
                            "phase_count": graph_spec.phase_count,
                        } if app["phases"].get(1) else None,
                        excluded={
                            "vite_boot_ms": round(vite_boot_ms),
                            "csv_read_ms": round(csv_read_ms),
                            "cpu_to_gpu_ms": round(cpu_to_gpu_time),
                            "process_total_ms": round((time.time() - PROC_START) * 1000),
                        },
                    )

            await asyncio.sleep(0.5)
            await runner.cleanup()
            vite_process.terminate()
            try:
                vite_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                vite_process.kill()

        except KeyboardInterrupt:
            print("\nShutting down...")
            await runner.cleanup()
            vite_process.terminate()
            try:
                vite_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                vite_process.kill()
        finally:
            if graph_spec.phase_mode == "parallel":
                shutdown_worker_pool()
            cleanup_processes()

    def run_layout_only():
        """Layout timings with no serialisation, server or frontend involved."""
        sec("Layout")
        phase_times = []
        seq_metric_snapshots = []

        if graph_spec.phase_mode == "parallel":
            graph._phases = graph._phase_split(graph_spec.phase_count)
            graph._completed_layouts = []
            t0 = time.time()
            graph._force_layout_parallel()
            for i in range(graph_spec.phase_count):
                phase_times.append({"phase": i + 1,
                                    "nodes": len(graph._phases[i]),
                                    "ready_ms": round((time.time() - PIPELINE_START) * 1000)})
            print(f"  All phases  | {(time.time()-t0)*1000:.0f}ms")
        else:
            graph._phases = graph._phase_split(graph_spec.phase_count)
            graph._completed_layouts = []
            for i in range(graph_spec.phase_count):
                t0 = time.time()
                layout_phase = graph.force_layout_phase(i)
                ready = round((time.time() - PIPELINE_START) * 1000)
                n = len(layout_phase)
                phase_times.append({"phase": i + 1, "nodes": n, "ready_ms": ready})
                print(f"  Phase {i+1}    | {(time.time()-t0)*1000:.0f}ms  "
                      f"{n:,} nodes  [T+{ready/1000:.1f}s]")
                if graph_spec.run_metrics:
                    # force_layout_phase returns the CUMULATIVE layout (phases
                    # 0..i). _completed_layouts[i] holds only phase i's own
                    # nodes, so scoring that instead would report a 3-phase run
                    # as three equal-sized fragments rather than a graph that
                    # grows -- which is exactly what it looked like before.
                    seq_metric_snapshots.append((
                        layout_phase.to_pandas(),
                        graph.get_cumulative_edges(i).to_pandas(),
                        i + 1,
                    ))
                del layout_phase
                graph._free_gpu()

        layout_done_ms = round((time.time() - PIPELINE_START) * 1000)
        first_phase_ready_ms = phase_times[0]["ready_ms"] if phase_times else None

        if graph_spec.run_metrics:
            if graph_spec.phase_mode == "parallel":
                # Parallel phases are independent, so each is scored on its own
                # nodes and its own intra-phase edges.
                for i in range(len(graph._completed_layouts)):
                    seq_metric_snapshots.append((
                        graph._completed_layouts[i],
                        graph.get_phase_edges(i).to_pandas(),
                        i + 1,
                    ))
            for lo, ed, pn in seq_metric_snapshots:
                run_phase_metrics(
                    graph=graph, layout_pd=lo, edges_pd=ed,
                    label=f"Phase {pn}",
                    output_path=args.metrics_output or "readability_metrics.json",
                    spec=graph_spec, title=args.metrics_title,
                )

        total_s = time.time() - PIPELINE_START
        if args.metrics_output:
            n_total = len(graph.nodes_df)
            first_cov = None
            if phase_times:
                pn = phase_times[0]["nodes"]
                first_cov = {"nodes_rendered": pn, "nodes_total": n_total,
                             "fraction": round(pn / n_total, 4) if n_total else None}
            timing = {p["phase"]: {"wall_ms": p["ready_ms"]} for p in phase_times}
            _patch_run_timing(
                timing, total_s, args.metrics_title, args.metrics_output,
                first_render_ms=None,
                layout_done_ms=layout_done_ms,
                write_if_missing=True,
                headless=True,
                first_render_source="layout_only — no frontend",
                all_phases_ready_ms=layout_done_ms,
                first_render_coverage=first_cov,
                first_phase_ready_ms=first_phase_ready_ms,
                excluded={"vite_boot_ms": 0,
                          "csv_read_ms": round(csv_read_ms),
                          "cpu_to_gpu_ms": round(cpu_to_gpu_time),
                          "process_total_ms": round((time.time() - PROC_START) * 1000)},
            )
        if graph_spec.phase_mode == "parallel":
            shutdown_worker_pool()
        cleanup_processes()

    if args.layout_only:
        try:
            run_layout_only()
        except KeyboardInterrupt:
            cleanup_processes()
            print("Cleanup complete")
        return

    try:
        asyncio.run(run_server())
    except KeyboardInterrupt:
        vite_process.terminate()
        try:
            vite_process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            vite_process.kill()
        cleanup_processes()
        print("Cleanup complete")


if __name__ == "__main__":
    main()
