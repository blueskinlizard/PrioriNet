import argparse
import asyncio
import io
import json
import subprocess
import time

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

    await ws.close()
    return ws


async def start_websocket_server(app, port=8765):
    app.router.add_get("/ws", websocket_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "localhost", port)
    await site.start()
    print(f"WebSocket server started on ws://localhost:{port}/ws")
    return runner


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
    args = parser.parse_args()
    print("Starting Vite dev server...")
    vite_process = subprocess.Popen(
        ["npm", "run", "dev"],
        cwd="../benchmark",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(3)
    print("Vite server running")
    print("Loading data and calculating layout...")
    nodes = pd.read_csv(args.node_path)
    edges = pd.read_csv(args.edge_path)
    layout_spec_options = json.loads(args.layout_spec)
    graph_spec = LayoutSpec(**layout_spec_options)

    start_filter = time.time()
    graph = Graph(nodes, edges, graph_spec)
    filter_time = (time.time() - start_filter) * 1000
    print(f"Data Filtering: {filter_time:.2f}ms")
    start_layout = time.time()
    layout_cudf = graph.force_layout()
    layout_time = (time.time() - start_layout) * 1000
    print(f"cuGraph Layout Only: {layout_time:.2f}ms")
    print(f"Total (filter + layout): {filter_time + layout_time:.2f}ms")

    layout_data = graph.to_arrow(layout_cudf)
    edges_arrow = graph.edges_df.to_arrow()
    layout_time = (time.time() - start_layout) * 1000

    print(f"cuGraph Layout Computation: {layout_time:.2f}ms")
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
            "layout_time": layout_time,
            "node_count": len(layout_data),
            "edge_count": len(edges_arrow),
            "layout_bytes": layout_bytes,
            "edges_bytes": edges_bytes,
        }

        runner = await start_websocket_server(app)
        try:
            while True:
                await asyncio.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down...")
            await runner.cleanup()
            vite_process.terminate()

    try:
        asyncio.run(run_server())
    except KeyboardInterrupt:
        vite_process.terminate()
        print("Cleanup complete")


if __name__ == "__main__":
    main()
