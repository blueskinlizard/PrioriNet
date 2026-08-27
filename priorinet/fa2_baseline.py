import argparse
import asyncio
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cudf
import cugraph as cg
import pandas as pd

import init_layout as il
from init_layout import (
    _patch_run_timing,
    _wait_port_free,
    _wait_port_listening,
    cleanup_processes,
    prepare_arrow_data,
    sec,
    start_websocket_server,
    ts,
)
from spec import LayoutSpec


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Plain FA2 baseline (no prioritisation) rendered in the "
                    "same frontend as PrioriNet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--node_path", metavar="FILE", required=True)
    p.add_argument("--edge_path", metavar="FILE", required=True)
    p.add_argument("--node_id_col", default="node_id", metavar="COL")
    p.add_argument("--source_col", default="source_id", metavar="COL")
    p.add_argument("--target_col", default="target_id", metavar="COL")

    p.add_argument("--headless", action="store_true",
                   help="Run without opening a browser")
    p.add_argument("--screenshot_dir", metavar="DIR", default=None,
                   help="Directory for the layout screenshot + metadata. "
                        "Defaults to ./screenshots when --headless is set.")
    p.add_argument("--layout_only", action="store_true",
                   help="Measure layout only: no Vite, no WebSocket, no Arrow, no "
                        "frontend, no screenshot. Must match init_layout.py's "
                        "--layout_only whenever the two are compared -- otherwise "
                        "the baseline carries ~6s of harness cost that PrioriNet "
                        "does not, which inflates PrioriNet's speedup.")
    p.add_argument("--no_screenshot", action="store_true", default=False,
                   help="Disable screenshot capture even in headless mode.")
    p.add_argument("--vite_port", type=int, default=5173)
    p.add_argument("--ws_port", type=int, default=8765)
    p.add_argument("--browser_delay", type=float, default=0.0, metavar="SECONDS",
                   help="Delay before opening the browser (runs off the "
                        "critical path, so it does not gate the layout)")
    p.add_argument("--capture_delay", type=float, default=0, metavar="SECONDS")

    p.add_argument("--max_iter", type=int, default=500)
    p.add_argument("--scaling_ratio", type=float, default=2.0)
    p.add_argument("--gravity", type=float, default=1.0)
    p.add_argument("--prevent_overlapping", action="store_true", default=False)
    p.add_argument("--node_radius", type=float, default=10.0)
    p.add_argument("--edge_opacity", type=float, default=0.15)
    p.add_argument("--max_edges", type=int, default=None)

    p.add_argument("--metrics_output", metavar="FILE",
                   default="readability_metrics.json")
    p.add_argument("--metrics_title", metavar="STR", default="FA2 baseline")
    p.add_argument("--run_metrics", action="store_true", default=False,
                   help="Compute readability metrics on the final layout")
    p.add_argument("--metric_stress_samples", type=int, default=1000)
    p.add_argument("--metric_stress_max_hops", type=int, default=5)
    p.add_argument("--metric_np_samples", type=int, default=5000)
    p.add_argument("--metric_crossing_samples", type=int, default=2_000_000)
    p.add_argument("--metric_iterations", type=int, default=1,
                   help="Independent sample draws per sampled metric; scores are "
                        "averaged and a std reported. Must match init_layout.py's "
                        "value whenever the two are compared.")
    p.add_argument("--verbose", action="store_true", default=False)
    return p


def load_graph(args):
    nodes = pd.read_csv(args.node_path)
    edges = pd.read_csv(args.edge_path)
    if args.node_id_col != "node_id":
        nodes = nodes.rename(columns={args.node_id_col: "node_id"})
    if args.source_col != "source_id":
        edges = edges.rename(columns={args.source_col: "source_id"})
    if args.target_col != "target_id":
        edges = edges.rename(columns={args.target_col: "target_id"})

    if args.max_edges and args.max_edges < len(edges):
        edges = edges.head(args.max_edges)
        needed = pd.concat([edges["source_id"], edges["target_id"]]).unique()
        nodes = nodes[nodes["node_id"].isin(needed)]

    uniq = nodes["node_id"].unique()
    id_map = pd.Series(range(len(uniq)), index=uniq)
    nodes = nodes.copy()
    edges = edges.copy()
    nodes["node_id"] = nodes["node_id"].map(id_map)
    edges["source_id"] = edges["source_id"].map(id_map)
    edges["target_id"] = edges["target_id"].map(id_map)
    edges = edges.dropna(subset=["source_id", "target_id"])
    edges["source_id"] = edges["source_id"].astype("int64")
    edges["target_id"] = edges["target_id"].astype("int64")

    return cudf.from_pandas(nodes), cudf.from_pandas(edges)


def run_fa2(nodes_df, edges_df, args):
    G = cg.Graph()
    G.from_cudf_edgelist(
        edges_df,
        source="source_id",
        destination="target_id",
        renumber=False,
        vertices=nodes_df["node_id"],
    )

    vertex_radius = None
    if args.prevent_overlapping:
        import cupy as cp
        n = len(nodes_df)
        vertex_radius = cudf.DataFrame({
            "vertex": cp.arange(n, dtype=cp.int64),
            "radius": cp.full(n, args.node_radius, dtype=cp.float32),
        })

    layout = cg.force_atlas2(
        G,
        max_iter=args.max_iter,
        scaling_ratio=args.scaling_ratio,
        gravity=args.gravity,
        prevent_overlapping=args.prevent_overlapping,
        vertex_radius=vertex_radius,
    )
    layout = layout.rename(columns={"vertex": "node_id"})
    layout["is_primary"] = True
    return nodes_df.merge(layout, on="node_id", how="inner")


async def run_capture(args, total_phases):
    import json
    from pathlib import Path

    screenshot_dir = Path(args.screenshot_dir)
    screenshot_dir.mkdir(parents=True, exist_ok=True)
    safe_title = (args.metrics_title or "layout").replace(" | ", "_") \
                                                 .replace(" ", "_") \
                                                 .replace("/", "-")

    capture_script = Path(__file__).parent.parent / "frontend" / "capture.mjs"
    cmd = ["node", str(capture_script), str(screenshot_dir.resolve()),
           str(total_phases), safe_title, str(args.vite_port)]

    print(f"  Screenshot    | capturing → {screenshot_dir / safe_title}.png")
    proc = await asyncio.create_subprocess_exec(
        *cmd, cwd=str(Path(__file__).parent.parent / "frontend"),
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        _out, err = await asyncio.wait_for(proc.communicate(), timeout=60)
    except asyncio.TimeoutError:
        proc.kill()
        print("  Screenshot    | capture timed out")
        return
    if proc.returncode != 0:
        print(f"  Screenshot    | capture failed: {err.decode().strip()[:200]}")
        return

    if args.metrics_output and Path(args.metrics_output).exists():
        with open(args.metrics_output) as f:
            entries = json.load(f)
        for entry in entries:
            if entry.get("title") == args.metrics_title:
                entry["screenshot"] = f"{safe_title}.png"
        with open(args.metrics_output, "w") as f:
            json.dump(entries, f, indent=2)
        print(f"  Screenshot    | recorded in {args.metrics_output}")
    return f"{safe_title}.png"


def main():
    args = build_parser().parse_args()

    if args.headless and not args.no_screenshot and args.screenshot_dir is None:
        args.screenshot_dir = "./screenshots"

    PROC_START = time.time()
    il._PROC_START = PROC_START

    if args.layout_only:
        args.headless = True
        args.no_screenshot = True
        args.screenshot_dir = None

    cleanup_processes()

    sec("Startup")
    if args.layout_only:
        vite_process = None
        vite_boot_ms = 0.0
        print("layout_only: skipping Vite / WebSocket / frontend")
    else:
        _wait_port_free(args.vite_port, timeout=5.0)
        print("Starting Vite dev server...")
        import os
        vite_env = {**os.environ,
                    "VITE_PORT": str(args.vite_port),
                    "VITE_WS_PORT": str(args.ws_port)}
        vite_process = subprocess.Popen(
            ["npm", "run", "dev"], cwd=str(Path(__file__).resolve().parent.parent / "frontend"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=vite_env,
        )
        if not _wait_port_listening(args.vite_port, timeout=30.0):
            print(f"  WARNING       | vite not listening on :{args.vite_port} after 30s")
        vite_boot_ms = (time.time() - PROC_START) * 1000
        print(f"Vite server running ({vite_boot_ms:.0f}ms harness startup, excluded from metrics)")

    print("Loading data...")
    DATA_START = time.time()
    il._DATA_START = DATA_START
    nodes_df, edges_df = load_graph(args)
    cpu_to_gpu_ms = (time.time() - DATA_START) * 1000

    PIPELINE_START = time.time()
    il._PIPELINE_START = PIPELINE_START
    print(f"  Data loaded   | {len(nodes_df):,} nodes  {len(edges_df):,} edges  "
          f"({cpu_to_gpu_ms:.0f}ms, excluded from metrics)")
    print(f"  T+0           | pipeline start")

    async def run_server():
        app = il.web.Application()
        app["edge_opacity"] = args.edge_opacity
        app["wall_start"] = PIPELINE_START
        app["phases"] = {}
        app["capture_done"] = asyncio.Event()
        app["frontend_complete"] = [False]
        app["timing"] = {}
        app["phase_count"] = 1
        app["phase_acks"] = {1: asyncio.Event()}
        app["metric_futures"] = []
        layout_done = {"ms": None}

        runner = await start_websocket_server(app, port=args.ws_port)

        if not args.headless:
            print(f"  Browser       | http://localhost:{args.vite_port}")

            async def _open_browser_later():
                await asyncio.sleep(args.browser_delay)
                try:
                    webbrowser.open(f"http://localhost:{args.vite_port}")
                except Exception:
                    pass

            asyncio.create_task(_open_browser_later())

        async def compute():
            sec("Layout")
            t0 = time.time()
            layout = await asyncio.get_event_loop().run_in_executor(
                None, run_fa2, nodes_df, edges_df, args
            )
            fa2_ms = (time.time() - t0) * 1000
            layout_done["ms"] = round((time.time() - PIPELINE_START) * 1000)

            layout_bytes, edges_bytes = prepare_arrow_data(layout, edges_df)
            print(f"  FA2           | {fa2_ms:.0f}ms  {len(layout):,} nodes  "
                  f"{len(layout_bytes)/1e6:.2f}MB + {len(edges_bytes)/1e6:.2f}MB{ts()}")

            app["phases"][1] = {
                "layout_time": fa2_ms,
                "ready_ms": round((time.time() - PIPELINE_START) * 1000),
                "node_count": len(layout),
                "edge_count": len(edges_df),
                "layout_bytes": layout_bytes,
                "edges_bytes": edges_bytes,
            }

            if args.run_metrics:
                from graph import Graph
                spec = LayoutSpec(
                    max_iter=args.max_iter,
                    verbose=args.verbose,
                    run_metrics=True,
                    metric_stress_samples=args.metric_stress_samples,
                    metric_stress_max_hops=args.metric_stress_max_hops,
                    metric_np_samples=args.metric_np_samples,
                    metric_crossing_samples=args.metric_crossing_samples,
                )
                g = Graph.__new__(Graph)
                g.spec = spec
                g._vprint = print if args.verbose else (lambda *a, **k: None)
                fut = asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: il.run_phase_metrics(
                        graph=g,
                        layout_pd=layout.to_pandas(),
                        edges_pd=edges_df.to_pandas(),
                        label="FA2 baseline",
                        output_path=args.metrics_output,
                        spec=spec,
                        title=args.metrics_title,
                    ),
                )
                app["metric_futures"].append(fut)

        compute_task = asyncio.create_task(compute())

        def _surface(task):
            if not task.cancelled() and task.exception() is not None:
                import traceback
                print("\n  ERROR         | layout task failed:")
                traceback.print_exception(task.exception())

        compute_task.add_done_callback(_surface)

        try:
            timeout = 120 if not args.headless else 60
            start = time.time()
            captured = False
            captured_name = None
            while not app["frontend_complete"][0]:
                if args.headless and len(app["phases"]) >= app["phase_count"]:
                    if not captured and args.screenshot_dir:
                        captured = True
                        captured_name = await run_capture(args, app["phase_count"])
                        break
                    if args.capture_delay > 0:
                        try:
                            await asyncio.wait_for(app["capture_done"].wait(),
                                                   timeout=args.capture_delay)
                        except asyncio.TimeoutError:
                            pass
                    break
                waited = time.time() - start
                if waited > timeout:
                    print(f"  WARNING       | no frontend ack after {timeout:.0f}s; "
                          f"exiting with backend timings only")
                    break
                if args.verbose and int(waited) and int(waited) % 10 == 0:
                    print(f"  Waiting       | {waited:.0f}s  phases_queued="
                          f"{len(app['phases'])}  acks={len(app['timing'])}"
                          f"  ws_connected={app.get('ws_seen', 0)}")
                    await asyncio.sleep(1)
                await asyncio.sleep(0.1)

            await compute_task
            if app["metric_futures"]:
                await asyncio.gather(*app["metric_futures"])

            total_s = time.time() - PIPELINE_START

            if args.metrics_output:
                got_fe = bool(app["timing"])
                if got_fe:
                    timing = app["timing"]
                elif app["phases"]:
                    timing = {1: {"layout_time_ms":
                                  round(app["phases"][1]["layout_time"])}}
                else:
                    timing = {}
                if timing:
                    _patch_run_timing(
                        timing=timing,
                        total_s=total_s,
                        title=args.metrics_title,
                        output_path=args.metrics_output,
                        first_render_ms=(app["timing"][min(app["timing"])]["wall_ms"]
                                         if got_fe else None),
                        layout_done_ms=layout_done["ms"],
                        headless=args.headless,
                        screenshot=captured_name,
                        first_phase_ready_ms=(app["phases"].get(1) or {}).get("ready_ms"),
                        write_if_missing=not args.run_metrics,
                        first_render_source=("frontend_ack" if got_fe
                                             else "backend_only_no_frontend_ack"),
                        first_render_coverage={
                            "nodes_rendered": app["phases"][1]["node_count"],
                            "nodes_total": int(len(nodes_df)),
                            "phase_mode": "baseline_single_fa2",
                            "phase_count": 1,
                        } if app["phases"].get(1) else None,
                        excluded={
                            "vite_boot_ms": round(vite_boot_ms),
                            "csv_read_ms": 0,
                            "cpu_to_gpu_ms": round(cpu_to_gpu_ms),
                            "process_total_ms": round((time.time() - PROC_START) * 1000),
                        },
                    )

            await asyncio.sleep(0.5)
            await runner.cleanup()
        finally:
            vite_process.terminate()
            try:
                vite_process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                vite_process.kill()
            cleanup_processes()

    def run_layout_only():
        sec("Layout")
        t0 = time.time()
        layout = run_fa2(nodes_df, edges_df, args)
        layout_done_ms = round((time.time() - PIPELINE_START) * 1000)
        print(f"  FA2         | {(time.time()-t0)*1000:.0f}ms  {len(layout):,} nodes")

        if args.run_metrics:
            lspec = LayoutSpec(
                max_iter=args.max_iter, scaling_ratio=args.scaling_ratio,
                gravity=args.gravity, node_radius=args.node_radius,
                prevent_overlapping=args.prevent_overlapping,
                run_metrics=True, metric_iterations=args.metric_iterations,
                metric_stress_samples=args.metric_stress_samples,
                metric_stress_max_hops=args.metric_stress_max_hops,
                metric_np_samples=args.metric_np_samples,
                metric_crossing_samples=args.metric_crossing_samples,
                verbose=args.verbose,
            )
            g = il.Graph(nodes_df.to_pandas(), edges_df.to_pandas(), lspec)
            il.run_phase_metrics(
                graph=g, layout_pd=layout.to_pandas(),
                edges_pd=edges_df.to_pandas(),
                label="Phase 1",
                output_path=args.metrics_output or "readability_metrics.json",
                spec=lspec, title=args.metrics_title,
            )

        total_s = time.time() - PIPELINE_START
        if args.metrics_output:
            n = len(nodes_df)
            il._patch_run_timing(
                {1: {"wall_ms": layout_done_ms}}, total_s,
                args.metrics_title, args.metrics_output,
                first_render_ms=None,
                layout_done_ms=layout_done_ms,
                write_if_missing=True,
                headless=True,
                first_render_source="layout_only — no frontend",
                all_phases_ready_ms=layout_done_ms,
                first_render_coverage={"nodes_rendered": n, "nodes_total": n,
                                       "fraction": 1.0},
                first_phase_ready_ms=layout_done_ms,
                excluded={"vite_boot_ms": 0,
                          "csv_read_ms": 0,
                          "cpu_to_gpu_ms": round(cpu_to_gpu_ms),
                          "process_total_ms": round((time.time() - PROC_START) * 1000)},
            )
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
        cleanup_processes()
        print("Cleanup complete")


if __name__ == "__main__":
    main()
