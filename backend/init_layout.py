import argparse
import asyncio
import io
import json
import subprocess
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import cudf
import pandas as pd
import pyarrow as pa
from aiohttp import web
from graph import Graph, init_worker_pool, shutdown_worker_pool
from spec import LayoutSpec

_cuda_executor = ThreadPoolExecutor(max_workers=1)


async def websocket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    print("Frontend connected via WebSocket")

    phase_count = request.app["phase_count"]

    for phase_num in range(1, phase_count + 1):
        while phase_num not in request.app["phases"]:
            await asyncio.sleep(0.1)

        phase_data = request.app["phases"][phase_num]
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
        print(
            f"Phase {phase_num} streamed: {len(phase_data['layout_bytes'])} + {len(phase_data['edges_bytes'])} bytes"
        )

        got_ack = False
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                data = json.loads(msg.data)
                if (
                    data.get("type") == "frontend_timings"
                    and data.get("phase") == phase_num
                ):
                    print(f"\n--- Phase {phase_num} Frontend Benchmarks ---")
                    print(f"Arrow Parsing: {data['arrow_parsing']}ms")
                    print(f"Data Conversion: {data['data_conversion']}ms")
                    print(f"Edge Preparation: {data['edge_preparation']}ms")
                    print(f"Phase {phase_num} Total: {data['total_time']}ms")
                    print(
                        f"[T+{(time.time() - request.app['wall_start'])*1000:.0f}ms] "
                        f"Phase {phase_num} rendered by frontend"
                    )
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

    request.app["frontend_complete"] = True
    await ws.close()
    return ws


async def start_websocket_server(app, port=8765):
    app.router.add_get("/ws", websocket_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "localhost", port, reuse_address=True)
    await site.start()
    print(f"WebSocket server started on ws://localhost:{port}/ws")
    return runner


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


def run_phase_metrics(graph, layout_cudf, edges_cudf, label, output_path, spec, title=""):
    print(f"\n--- Readability Metrics: {label} ---")
    result = {
        "title": title,
        "label": label,
        "timestamp": datetime.now().isoformat(),
    }

    E = len(edges_cudf)
    N = len(layout_cudf)

    total_pairs = E * (E - 1) // 2
    crossing_sample_size = min(total_pairs, spec.metric_crossing_samples)
    crossing_label = (
        f"exhaustive {total_pairs:,}"
        if crossing_sample_size == total_pairs
        else f"sampled {crossing_sample_size:,}"
    )
    stress_sample_nodes = min(N, spec.metric_stress_samples)
    np_sample_nodes = min(N, spec.metric_np_samples)

    print(f"  [{label}] Edge crossing angle (E={E:,}, {crossing_label} pairs)...")
    eca = graph.metric_edge_crossing_angle(
        layout_cudf, edges_cudf, sample_size=crossing_sample_size
    )
    result["edge_crossing_angle"] = eca
    print(
        f"  [{label}] Edge Crossing Angle:       {eca['score']:.4f} "
        f"({eca['crossings_found']} crossings / {eca['edges_checked']:,} pairs, "
        f"{eca['compute_time_ms']:.0f}ms)"
    )

    print(f"  [{label}] Angular resolution...")
    ar = graph.metric_angular_resolution(layout_cudf, edges_cudf)
    result["angular_resolution"] = ar
    print(
        f"  [{label}] Angular Resolution:        {ar['score']:.4f} "
        f"({ar['nodes_evaluated']:,} nodes, {ar['compute_time_ms']:.0f}ms)"
    )

    print(f"  [{label}] Edge length uniformity...")
    elu = graph.metric_edge_length_uniformity(layout_cudf, edges_cudf)
    result["edge_length_uniformity"] = elu
    print(
        f"  [{label}] Edge Length Uniformity:    {elu['score']:.4f} "
        f"(CV={elu['coefficient_of_variation']:.4f}, {elu['compute_time_ms']:.0f}ms)"
    )

    print(f"  [{label}] Stress ({stress_sample_nodes}/{N} nodes)...")
    st = graph.metric_stress(layout_cudf, edges_cudf, sample_nodes=stress_sample_nodes)
    result["stress"] = st
    print(
        f"  [{label}] Stress:                    {st['score']:.4f} "
        f"(norm={st['normalised_stress']:.4f}, "
        f"{st['pairs_evaluated']:,} pairs, {st['compute_time_ms']:.0f}ms)"
    )

    print(
        f"  [{label}] Neighborhood preservation (k=10, {np_sample_nodes}/{N} nodes)..."
    )
    np_result = graph.metric_neighborhood_preservation(
        layout_cudf, edges_cudf, k=10, sample_nodes=np_sample_nodes
    )
    result["neighborhood_preservation"] = np_result
    print(
        f"  [{label}] Neighborhood Preservation: {np_result['score']:.4f} "
        f"({np_result['nodes_evaluated']} nodes, {np_result['compute_time_ms']:.0f}ms)"
    )

    print(f"  [{label}] Node occlusion (all {N} nodes)...")
    no = graph.metric_node_occlusion(layout_cudf, sample_nodes=None)
    result["node_occlusion"] = no
    print(
        f"  [{label}] Node Occlusion:            {no['score']:.4f} "
        f"({no['occluded_nodes']} / {no['total_nodes']} occluded, "
        f"{no['compute_time_ms']:.0f}ms)"
    )

    graph.save_metrics(result, output_path)
    print(f"  [{label}] Saved to {output_path}")
    return result


def main():
    WALL_START = time.time()

    def wall(label):
        print(f"[T+{(time.time() - WALL_START)*1000:.0f}ms] {label}")

    parser = argparse.ArgumentParser(
        description="Create visual force-based layout on vite w/ cugraph",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--node_path", metavar="FILE", help="Path of network nodes")
    parser.add_argument("--edge_path", metavar="FILE", help="Path of network edges")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening browser (for benchmarking)",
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
    parser.add_argument("--run_metrics", action="store_true", default=False)
    parser.add_argument("--metric_stress_samples", type=int, default=2000)
    parser.add_argument("--metric_np_samples", type=int, default=5000)
    parser.add_argument("--metric_crossing_samples", type=int, default=2_000_000)

    args = parser.parse_args()

    cleanup_processes()
    time.sleep(1)

    print("Starting Vite dev server...")
    vite_process = subprocess.Popen(
        ["npm", "run", "dev"],
        cwd="../benchmark",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(3)
    print("Vite server running")
    wall("vite ready")

    print("Loading data...")
    nodes = pd.read_csv(args.node_path)
    edges = pd.read_csv(args.edge_path)
    graph_spec = LayoutSpec(
        max_edges=args.max_edges,
        phase_count=args.phase_count,
        max_iter=args.max_iter,
        scaling_ratio=args.scaling_ratio,
        gravity=args.gravity,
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
        run_metrics=args.run_metrics,
        metric_stress_samples=args.metric_stress_samples,
        metric_np_samples=args.metric_np_samples,
        metric_crossing_samples=args.metric_crossing_samples,
    )

    start_cpu_gpu = time.time()
    graph = Graph(nodes, edges, graph_spec)
    if graph_spec.phase_mode == "parallel":
        init_worker_pool(graph_spec.phase_count)
    cpu_to_gpu_time = (time.time() - start_cpu_gpu) * 1000
    print(f"CPU preprocessing + pandas→cudf: {cpu_to_gpu_time:.2f}ms")
    wall("data loaded + cudf transfer complete")

    if graph_spec.phase_mode != "parallel":
        print("High-Priority Layout (Phase 1)")
        start_phase_1 = time.time()
        layout_phase_1 = graph.force_layout()
        phase_1_time = (time.time() - start_phase_1) * 1000

        overlap_df = Graph.compute_overlap_similarity(graph.get_phase_edges(0))
        print(
            f"Phase 1 mean overlap coefficient: {overlap_df['overlap_coeff'].mean():.4f}"
        )

        layout_1_bytes, edges_1_bytes = prepare_arrow_data(
            layout_phase_1, graph.get_phase_edges(0)
        )
        print(f"Phase 1 backend time: {phase_1_time:.2f}ms")
        wall("Phase 1 FA2 complete + serialized")
        if graph_spec.run_metrics:
            run_phase_metrics(
                graph=graph,
                layout_cudf=layout_phase_1,
                edges_cudf=graph.get_phase_edges(0),
                label="Phase 1",
                output_path=args.metrics_output,
                spec=graph_spec,
                title=args.metrics_title,
            )
            wall("Phase 1 metrics complete")
    else:
        layout_phase_1 = None
        phase_1_time = None
        layout_1_bytes = edges_1_bytes = None

    async def run_server():
        app = web.Application()
        app["edge_opacity"] = graph_spec.edge_opacity
        app["wall_start"] = WALL_START
        app["phases"] = {}
        if graph_spec.phase_mode != "parallel":
            app["phases"][1] = {
                "layout_time": phase_1_time,
                "node_count": len(layout_phase_1),
                "edge_count": len(graph.get_phase_edges(0)),
                "layout_bytes": layout_1_bytes,
                "edges_bytes": edges_1_bytes,
            }
        app["frontend_complete"] = False
        app["phase_count"] = (
            graph_spec.phase_count + (1 if graph_spec.stitch_phase else 0)
            if graph_spec.enable_batching and graph_spec.batching_mode == "hierarchical"
            else 1
        )

        runner = await start_websocket_server(app)
        wall("websocket server started")

        if not args.headless:
            print("Open browser to: http://localhost:5173")
            await asyncio.sleep(2)
            try:
                webbrowser.open("http://localhost:5173")
            except Exception:
                pass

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
                    wall(f"Phase {phase_index + 1} FA2 complete (thread)")
                    loop.call_soon_threadsafe(parallel_phase_events[phase_index].set)

                graph._phases = graph._phase_split(graph.spec.phase_count)
                graph._completed_layouts = []

                executor_future = asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: graph._force_layout_parallel(
                        phase_ready_callback=on_phase_ready
                    ),
                )

                metric_futures = []

                for i in range(graph_spec.phase_count):
                    await parallel_phase_events[i].wait()
                    wall(f"Phase {i + 1} event received on event loop")

                    phase_num = i + 1
                    print(
                        f"{'High' if i == 0 else 'Low'}-Priority Layout (Phase {phase_num})"
                    )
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
                        "node_count": len(delta_layout),
                        "edge_count": len(graph.get_phase_edges(i)),
                        "layout_bytes": layout_bytes,
                        "edges_bytes": edges_bytes,
                    }
                    print(f"Phase {phase_num} backend time: {phase_time:.2f}ms")
                    wall(f"Phase {phase_num} ready to stream")
                    _layout_snapshot = delta_layout.copy()
                    _edges_snapshot = graph.get_phase_edges(i)
                    if graph_spec.run_metrics:
                        fut = asyncio.get_event_loop().run_in_executor(
                            None,
                            lambda lo=_layout_snapshot, ed=_edges_snapshot, pn=phase_num: run_phase_metrics(
                                graph=graph,
                                layout_cudf=lo,
                                edges_cudf=ed,
                                label=f"Phase {pn}",
                                output_path=args.metrics_output,
                                spec=graph_spec,
                                title=args.metrics_title,
                            ),
                        )
                        metric_futures.append(fut)

                await executor_future
                await asyncio.gather(*metric_futures)

            else:
                for i in range(1, graph_spec.phase_count):
                    await app["phase_acks"][i].wait()
                    wall(f"Phase {i} ack received, starting Phase {i + 1} FA2")

                    print(f"Low-Priority Layout (Phase {i + 1})")
                    start_phase = time.time()
                    layout_phase = await asyncio.get_event_loop().run_in_executor(
                        None, graph.force_layout_phase, i
                    )
                    phase_time = (time.time() - start_phase) * 1000

                    phase_edges = graph.get_phase_edges(i)
                    if len(phase_edges) > 0:
                        overlap_df = Graph.compute_overlap_similarity(phase_edges)
                        print(
                            f"Phase {i + 1} mean overlap coefficient: {overlap_df['overlap_coeff'].mean():.4f}"
                        )
                    else:
                        print(
                            f"Phase {i + 1} mean overlap coefficient: N/A (no intra-phase edges)"
                        )

                    layout_bytes, edges_bytes = prepare_arrow_data(
                        layout_phase, graph.get_phase_edges(i)
                    )
                    print(f"Phase {i + 1} backend time: {phase_time:.2f}ms")
                    if graph_spec.run_metrics:
                        run_phase_metrics(
                            graph=graph,
                            layout_cudf=layout_phase,
                            edges_cudf=graph.get_phase_edges(i),
                            label=f"Phase {i + 1}",
                            output_path=args.metrics_output,
                            spec=graph_spec,
                            title=args.metrics_title,
                        )

                    app["phases"][i + 1] = {
                        "layout_time": phase_time,
                        "node_count": len(layout_phase),
                        "edge_count": len(graph.get_phase_edges(i)),
                        "layout_bytes": layout_bytes,
                        "edges_bytes": edges_bytes,
                    }
                    if args.headless:
                        app["phase_acks"][i + 1].set()
                    wall(f"Phase {i + 1} ready to stream")

            await app["phase_acks"][graph_spec.phase_count].wait()
            if not graph_spec.stitch_phase:
                wall("stitch disabled, done")
                return
            wall("all phases acked, starting stitch")
            stitch_num = graph_spec.phase_count + 1
            print(f"Stitch Phase ({stitch_num}): computing cross-phase edges")
            stitch_edges = graph.get_stitch_edges()
            full_layout = graph.force_layout_phase_stitch()
            empty_layout = graph.nodes_df.head(0)
            layout_bytes, edges_bytes = prepare_arrow_data(empty_layout, stitch_edges)
            if graph_spec.run_metrics:
                run_phase_metrics(
                    graph=graph,
                    layout_cudf=full_layout,
                    edges_cudf=graph.edges_df,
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
            wall("stitch ready to stream")

        phase_acks = {i: asyncio.Event() for i in range(1, graph_spec.phase_count + 1)}
        if graph_spec.phase_mode != "parallel":
            phase_acks[1].set()
        app["phase_acks"] = phase_acks
        asyncio.create_task(compute_phases())
        await asyncio.sleep(0)

        try:
            timeout = 120 if not args.headless else 20
            start = time.time()

            while not app.get("frontend_complete", False):
                elapsed = time.time() - start
                if args.headless and len(app["phases"]) >= app["phase_count"]:
                    break
                if elapsed > timeout:
                    break
                await asyncio.sleep(0.1)

            wall("all phases complete, shutting down")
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
