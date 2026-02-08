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

    while "arrow_data" not in request.app:
        await asyncio.sleep(0.1)

    data = request.app["arrow_data"]
    await ws.send_json(
        {
            "type": "metadata",
            "backend_layout_time": data["layout_time"],
            "node_count": data["node_count"],
            "edge_count": data["edge_count"],
        }
    )
    await ws.send_bytes(data["layout_bytes"])
    await ws.send_bytes(data["edges_bytes"])

    print(f"Streamed {len(data['layout_bytes'])} + {len(data['edges_bytes'])} bytes")

    async for msg in ws:
        if msg.type == web.WSMsgType.TEXT:
            frontend_data = json.loads(msg.data)
            if frontend_data.get("type") == "frontend_timings":
                print("\n--- Frontend Benchmarks ---")
                print(f"Arrow Parsing: {frontend_data['arrow_parsing']}ms")
                print(f"Data Conversion: {frontend_data['data_conversion']}ms")
                print(f"Edge Preparation: {frontend_data['edge_preparation']}ms")
                print(
                    f"Frontend Total: {frontend_data['arrow_parsing'] + frontend_data['data_conversion'] + frontend_data['edge_preparation']}ms"
                )
                print(
                    f"\n=== TOTAL END-TO-END TIME: {frontend_data['total_time']}ms ===\n"
                )

                # Signal that we're done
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

    cleanup_processes()  # Clean up any previous processes (ran into prior issues w/ port confliction)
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

    start_layout = time.time()
    layout_cudf = graph.force_layout()
    layout_time = (time.time() - start_layout) * 1000
    print(f"ForceAtlas2 computation: {layout_time:.2f}ms")

    start_conversion = time.time()
    layout_data = graph.to_arrow(layout_cudf)
    edges_arrow = graph.edges_df.to_arrow()
    conversion_time = (time.time() - start_conversion) * 1000
    print(f"GPU → CPU Arrow conversion: {conversion_time:.2f}ms")

    total_backend = cpu_to_gpu_time + layout_time + conversion_time

    print(f"CPU → GPU transfer: {cpu_to_gpu_time:.2f}ms")
    print(f"ForceAtlas2 compute: {layout_time:.2f}ms")
    print(f"GPU → CPU transfer: {conversion_time:.2f}ms")
    print(f"TOTAL backend time: {total_backend:.2f}ms")

    layout_sink = io.BytesIO()
    with pa.ipc.new_stream(layout_sink, layout_data.schema) as writer:
        writer.write_table(layout_data)
    layout_bytes = layout_sink.getvalue()

    edges_sink = io.BytesIO()
    with pa.ipc.new_stream(edges_sink, edges_arrow.schema) as writer:
        writer.write_table(edges_arrow)
    edges_bytes = edges_sink.getvalue()

    async def run_server():
        app = web.Application()
        app["arrow_data"] = {
            "layout_time": total_backend,
            "node_count": len(layout_data),
            "edge_count": len(edges_arrow),
            "layout_bytes": layout_bytes,
            "edges_bytes": edges_bytes,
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

        try:
            timeout = 60 if not args.headless else 10
            start = time.time()

            while not app.get("frontend_complete", False):
                elapsed = time.time() - start
                if elapsed > timeout:
                    if not args.headless:
                        print(f"\nTimeout waiting for frontend ({timeout}s)")
                        print("Did you open http://localhost:5173 in your browser?")
                    break

                if not args.headless and int(elapsed) % 5 == 0 and elapsed > 0:
                    print(f"Waiting for frontend connection... ({int(elapsed)}s)")

                await asyncio.sleep(0.1)

            await asyncio.sleep(0.5)

            if app.get("frontend_complete", False):
                print("Frontend processing complete, shutting down...")
            else:
                print("Shutting down (no frontend connection)...")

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

