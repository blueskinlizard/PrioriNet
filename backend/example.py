import argparse
import asyncio
import io
import json
import subprocess
import time
import webbrowser

import pandas as pd
import pyarrow as pa
from aiohttp import web
from graph import Graph
from spec import LayoutSpec


async def websocket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    print("Frontend connected via WebSocket")

    while "phase_1_data" not in request.app:
        await asyncio.sleep(0.1)

    phase_1 = request.app["phase_1_data"]
    await ws.send_json(
        {
            "type": "metadata",
            "phase": 1,
            "backend_layout_time": phase_1["layout_time"],
            "node_count": phase_1["node_count"],
            "edge_count": phase_1["edge_count"],
        }
    )
    await ws.send_bytes(phase_1["layout_bytes"])
    await ws.send_bytes(phase_1["edges_bytes"])
    print(
        f"Phase 1 streamed: {len(phase_1['layout_bytes'])} + {len(phase_1['edges_bytes'])} bytes"
    )

    phase_1_complete = False
    async for msg in ws:
        if msg.type == web.WSMsgType.TEXT:
            data = json.loads(msg.data)
            if data.get("type") == "frontend_timings" and data.get("phase") == 1:
                print("\n--- Phase 1 Frontend Benchmarks ---")
                print(f"Arrow Parsing: {data['arrow_parsing']}ms")
                print(f"Data Conversion: {data['data_conversion']}ms")
                print(f"Edge Preparation: {data['edge_preparation']}ms")
                print(f"Phase 1 Total: {data['total_time']}ms")
                phase_1_complete = True
                break

    if not phase_1_complete:
        await ws.close()
        return ws

    print("\nWaiting for phase 2 layout...")
    while "phase_2_data" not in request.app:
        await asyncio.sleep(0.1)
    phase_2 = request.app["phase_2_data"]
    await ws.send_json(
        {
            "type": "metadata",
            "phase": 2,
            "backend_layout_time": phase_2["layout_time"],
            "node_count": phase_2["node_count"],
            "edge_count": phase_2["edge_count"],
        }
    )
    await ws.send_bytes(phase_2["layout_bytes"])
    await ws.send_bytes(phase_2["edges_bytes"])
    print(
        f"Phase 2 streamed: {len(phase_2['layout_bytes'])} + {len(phase_2['edges_bytes'])} bytes"
    )

    async for msg in ws:
        if msg.type == web.WSMsgType.TEXT:
            data = json.loads(msg.data)
            if data.get("type") == "frontend_timings" and data.get("phase") == 2:
                print("\n--- Phase 2 Frontend Benchmarks ---")
                print(f"Arrow Parsing: {data['arrow_parsing']}ms")
                print(f"Data Conversion: {data['data_conversion']}ms")
                print(f"Edge Preparation: {data['edge_preparation']}ms")
                print(f"Phase 2 Total: {data['total_time']}ms")

                request.app["frontend_complete"] = True
                break
        elif msg.type == web.WSMsgType.ERROR:
            print(f"WebSocket error: {ws.exception()}")
            break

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
    """Kill any lingering Vite processes"""
    try:
        subprocess.run(["pkill", "-f", "vite"], check=False, capture_output=True)
        subprocess.run(["pkill", "-f", "npm run dev"], check=False, capture_output=True)
    except:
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


def main():
    parser = argparse.ArgumentParser(
        description="Create visual force-based layout on vite w/ cugraph",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--node_path", metavar="FILE", help="Path of network nodes")
    parser.add_argument("--edge_path", metavar="FILE", help="Path of network edges")
    parser.add_argument(
        "--layout_spec",
        metavar="STR",
        help="JSON for layout calculation spec",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening browser (for benchmarking)",
    )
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

    print("Loading data...")
    nodes = pd.read_csv(args.node_path)
    edges = pd.read_csv(args.edge_path)
    layout_spec_options = json.loads(args.layout_spec)
    graph_spec = LayoutSpec(**layout_spec_options)

    start_cpu_gpu = time.time()
    graph = Graph(nodes, edges, graph_spec)
    cpu_to_gpu_time = (time.time() - start_cpu_gpu) * 1000
    print(f"CPU preprocessing + pandas→cudf: {cpu_to_gpu_time:.2f}ms")

    print("Running GPU warmup...")
    _ = graph.force_layout()

    print("High-Priority Layout (Phase 1)")
    start_phase_1 = time.time()
    layout_phase_1 = graph.force_layout()
    phase_1_time = (time.time() - start_phase_1) * 1000

    overlap_df = Graph.compute_overlap_similarity(graph.get_phase_1_edges())
    print(f"Phase 1 mean overlap coefficient: {overlap_df['overlap_coeff'].mean():.4f}")

    layout_1_bytes, edges_1_bytes = prepare_arrow_data(layout_phase_1, graph.edges_df)

    print(f"Phase 1 backend time: {phase_1_time:.2f}ms")

    async def run_server():
        app = web.Application()
        app["phase_1_data"] = {
            "layout_time": phase_1_time,
            "node_count": len(layout_phase_1),
            "edge_count": len(graph.edges_df),
            "layout_bytes": layout_1_bytes,
            "edges_bytes": edges_1_bytes,
        }
        app["frontend_complete"] = False

        runner = await start_websocket_server(app)

        if not args.headless:
            print("Open browser to: http://localhost:5173")
            await asyncio.sleep(2)
            try:
                webbrowser.open("http://localhost:5173")
            except:
                pass

        # Wait a bit, then compute phase 2 in background
        await asyncio.sleep(5)

        if graph_spec.enable_batching and graph_spec.batching_mode == "hierarchical":
            print("Low-Priority Layout (Phase 2)")
            start_phase_2 = time.time()
            layout_phase_2 = graph.force_layout_phase_2()
            phase_2_time = (time.time() - start_phase_2) * 1000

            overlap_df = Graph.compute_overlap_similarity(graph.edges_df)
            print(
                f"Phase 2 mean overlap coefficient: {overlap_df['overlap_coeff'].mean():.4f}"
            )

            layout_2_bytes, edges_2_bytes = prepare_arrow_data(
                layout_phase_2, graph.edges_df
            )

            print(f"Phase 2 backend time: {phase_2_time:.2f}ms")

            app["phase_2_data"] = {
                "layout_time": phase_2_time,
                "node_count": len(layout_phase_2),
                "edge_count": len(graph.edges_df),
                "layout_bytes": layout_2_bytes,
                "edges_bytes": edges_2_bytes,
            }

        try:
            timeout = 120 if not args.headless else 20
            start = time.time()

            while not app.get("frontend_complete", False):
                elapsed = time.time() - start
                if elapsed > timeout:
                    if not args.headless:
                        print(f"\nTimeout waiting for frontend ({timeout}s)")
                    break

                await asyncio.sleep(0.1)

            await asyncio.sleep(0.5)
            await runner.cleanup()
            vite_process.terminate()
            try:
                vite_process.wait(timeout=2)
            except:
                vite_process.kill()

        except KeyboardInterrupt:
            print("\nShutting down...")
            await runner.cleanup()
            vite_process.terminate()
            try:
                vite_process.wait(timeout=2)
            except:
                vite_process.kill()
        finally:
            cleanup_processes()

    try:
        asyncio.run(run_server())
    except KeyboardInterrupt:
        vite_process.terminate()
        try:
            vite_process.wait(timeout=2)
        except:
            vite_process.kill()
        cleanup_processes()
        print("Cleanup complete")


if __name__ == "__main__":
    main()
