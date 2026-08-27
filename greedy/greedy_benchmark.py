
import argparse
import json
import random
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BACKEND_DIR = Path(__file__).parent
BENCHMARK_DIR = BACKEND_DIR.parent / "benchmark"
CAPTURE_SCRIPT = BENCHMARK_DIR / "capture.mjs"

GREEDY_VITE_PORT = 5174
GREEDY_WS_PORT = 8766

SEARCH_SPACE = {
    "max_iter":       [500, 1000, 2000, 5000, 10000],
    "scaling_ratio":  [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
    "gravity":        [0.01, 0.1, 0.5, 1.0, 2.0, 5.0],
    "prevent_overlapping": [True, False],
    "node_radius":    [1.0, 5.0, 10.0, 20.0, 50.0],
}

METRIC_KEYS = [
    "edge_crossing_angle",
    "angular_resolution",
    "edge_length_uniformity",
    "stress",
    "neighborhood_preservation",
    "node_occlusion",
]

def composite_score(metrics_entry):
    scores = [
        metrics_entry[k]["score"]
        for k in METRIC_KEYS
        if k in metrics_entry and "score" in metrics_entry[k]
    ]
    return sum(scores) / len(scores) if scores else 0.0

def wait_for_vite(label, port=GREEDY_VITE_PORT, timeout=30):
    for _ in range(timeout * 2):
        try:
            with socket.create_connection(("localhost", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    print(f"  WARNING: Vite did not start in time for condition '{label}'")
    return False

def cleanup():
    subprocess.run(["pkill", "-9", "-f", "vite"], capture_output=True)
    subprocess.run(["pkill", "-9", "-f", "npm run dev"], capture_output=True)
    subprocess.run(["pkill", "-9", "-f", "init_layout.py"], capture_output=True)
    time.sleep(2)

def run_fa2_headless(node_path, edge_path, node_id_col, source_col, target_col,
                     max_edges, max_iter, scaling_ratio, gravity,
                     prevent_overlapping, node_radius, metrics_path, title):
    cmd = [
        sys.executable, "init_layout.py",
        "--headless",
        "--capture_delay=0",
        "--node_path", str(node_path),
        "--edge_path", str(edge_path),
        "--node_id_col", node_id_col,
        "--source_col", source_col,
        "--target_col", target_col,
        "--run_metrics",
        "--metrics_output", str(metrics_path),
        "--metrics_title", title,
        "--max_iter", str(max_iter),
        "--scaling_ratio", str(scaling_ratio),
        "--gravity", str(gravity),
        "--node_radius", str(node_radius),
        "--vite_port", str(GREEDY_VITE_PORT),
        "--ws_port", str(GREEDY_WS_PORT),
    ]
    if max_edges:
        cmd += ["--max_edges", str(max_edges)]
    if prevent_overlapping:
        cmd.append("--prevent_overlapping")

    proc = subprocess.Popen(cmd, cwd=str(BACKEND_DIR),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    wait_for_vite(title, port=GREEDY_VITE_PORT)
    proc.wait()
    cleanup()

    if not Path(metrics_path).exists():
        return None
    with open(metrics_path) as f:
        data = json.load(f)
    if not data:
        return None
    return max(data, key=lambda e: e.get("graph", {}).get("nodes", 0))

def run_optimized_condition(output_dir, node_path, edge_path, node_id_col,
                            source_col, target_col, max_edges, n_trials, seed):
    print(f"\n{'='*55}")
    print(f"  Condition: Optimized (random search, {n_trials} trials)")
    print(f"{'='*55}")

    rng = random.Random(seed)
    best_score = -1.0
    best_config = None
    best_entry = None
    search_dir = output_dir / "_search"
    search_dir.mkdir(parents=True, exist_ok=True)

    for trial in range(n_trials):
        config = {
            "max_iter":            rng.choice(SEARCH_SPACE["max_iter"]),
            "scaling_ratio":       rng.choice(SEARCH_SPACE["scaling_ratio"]),
            "gravity":             rng.choice(SEARCH_SPACE["gravity"]),
            "prevent_overlapping": rng.choice(SEARCH_SPACE["prevent_overlapping"]),
            "node_radius":         rng.choice(SEARCH_SPACE["node_radius"]),
        }
        trial_path = search_dir / f"trial_{trial:03d}.json"

        print(f"\n  Trial {trial+1}/{n_trials}: iter={config['max_iter']}  "
              f"scale={config['scaling_ratio']}  grav={config['gravity']}  "
              f"overlap={config['prevent_overlapping']}  radius={config['node_radius']}")

        entry = run_fa2_headless(
            node_path=node_path, edge_path=edge_path,
            node_id_col=node_id_col, source_col=source_col, target_col=target_col,
            max_edges=max_edges, metrics_path=trial_path, title=f"search_trial_{trial}",
            **config,
        )

        if entry is None:
            print(f"  Trial {trial+1}: FAILED")
            continue

        score = composite_score(entry)
        scores_str = "  ".join(
            f"{k.split('_')[0][:4]}={entry[k]['score']:.3f}"
            for k in METRIC_KEYS if k in entry
        )
        print(f"  Trial {trial+1}: composite={score:.4f}  [{scores_str}]")

        if score > best_score:
            best_score = score
            best_config = config
            best_entry = entry
            print(f"  *** New best: {score:.4f} ***")

    if best_config is None:
        print("  All trials failed — falling back to default config")
        best_config = {
            "max_iter": 500, "scaling_ratio": 2.0, "gravity": 1.0,
            "prevent_overlapping": False, "node_radius": 10.0,
        }

    print(f"\n  Best config: {best_config}")
    print(f"  Best composite score: {best_score:.4f}")

    extra_args = [
        "--max_iter", str(best_config["max_iter"]),
        "--scaling_ratio", str(best_config["scaling_ratio"]),
        "--gravity", str(best_config["gravity"]),
        "--node_radius", str(best_config["node_radius"]),
    ]
    if best_config["prevent_overlapping"]:
        extra_args.append("--prevent_overlapping")

    return extra_args, best_config, best_score

def run_condition(label, extra_layout_args, output_dir, node_path, edge_path,
                  node_id_col, source_col, target_col, max_edges, capture_delay=30):
    print(f"\n{'='*55}")
    print(f"  Condition: {label}")
    print(f"{'='*55}")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"metrics_{label.lower().replace(' ', '_')}.json"

    layout_cmd = [
        sys.executable, "init_layout.py",
        "--headless",
        f"--capture_delay={capture_delay}",
        "--node_path", str(node_path),
        "--edge_path", str(edge_path),
        "--node_id_col", node_id_col,
        "--source_col", source_col,
        "--target_col", target_col,
        "--run_metrics",
        "--metrics_output", str(metrics_path),
        "--metrics_title", label,
        "--vite_port", str(GREEDY_VITE_PORT),
        "--ws_port", str(GREEDY_WS_PORT),
    ]
    if max_edges:
        layout_cmd += ["--max_edges", str(max_edges)]
    layout_cmd += extra_layout_args

    total_phases = 1
    if "--enable_batching" in extra_layout_args:
        idx = extra_layout_args.index("--phase_count") if "--phase_count" in extra_layout_args else -1
        phase_count = int(extra_layout_args[idx + 1]) if idx >= 0 else 2
        stitch = "--no_stitch_phase" not in extra_layout_args
        total_phases = phase_count + (1 if stitch else 0)

    t_start = time.time()
    backend = subprocess.Popen(layout_cmd, cwd=str(BACKEND_DIR))
    wait_for_vite(label, port=GREEDY_VITE_PORT)

    capture_cmd = [
        "node", str(CAPTURE_SCRIPT),
        str(output_dir.resolve()),
        str(total_phases),
        label.lower().replace(" ", "_"),
        str(GREEDY_VITE_PORT),
    ]
    capture = subprocess.run(capture_cmd, cwd=str(BENCHMARK_DIR))
    backend.wait()
    elapsed = time.time() - t_start

    if capture.returncode != 0:
        print(f"  WARNING: capture script failed for condition '{label}'")

    print(f"  Condition '{label}' done in {elapsed:.1f}s")
    print(f"  Metrics    → {metrics_path}")
    return metrics_path

def load_metrics(path):
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    if not data:
        return None
    best = max(data, key=lambda e: e.get("graph", {}).get("nodes", 0))
    for e in data:
        if "total_time_ms" in e:
            best["total_time_ms"] = e["total_time_ms"]
            break
    return best

def print_comparison(results):
    metrics_keys = [
        ("edge_crossing_angle",      "Edge crossing angle"),
        ("angular_resolution",       "Angular resolution"),
        ("edge_length_uniformity",   "Edge length uniformity"),
        ("stress",                   "Stress"),
        ("neighborhood_preservation","Neighborhood pres."),
        ("node_occlusion",           "Node occlusion"),
    ]

    print(f"\n{'='*65}")
    print("  Results Comparison")
    print(f"{'='*65}")

    labels = list(results.keys())
    col_w = 13

    header = f"  {'Metric':<28}" + "".join(f"{l:>{col_w}}" for l in labels)
    print(header)
    print("  " + "-" * (28 + col_w * len(labels)))

    for key, display in metrics_keys:
        row = f"  {display:<28}"
        for label in labels:
            entry = results[label]
            if entry and key in entry:
                score = entry[key].get("score", float("nan"))
                row += f"{score:>{col_w}.4f}"
            else:
                row += f"{'N/A':>{col_w}}"
        print(row)

    print()
    composites = {}
    for label in labels:
        e = results[label]
        composites[label] = composite_score(e) if e else 0.0
    row = f"  {'Composite (mean)':<28}" + "".join(f"{composites[l]:>{col_w}.4f}" for l in labels)
    print(row)

    print()
    print(f"  {'Total time (s)':<28}" + "".join(
        f"{results[l].get('total_time_ms', 0)/1000:>{col_w}.1f}" if results[l] else f"{'N/A':>{col_w}}"
        for l in labels
    ))

def main():
    parser = argparse.ArgumentParser(
        description="Compare FA2 conditions + optimized search vs PrioriNet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--node_path", required=True)
    parser.add_argument("--edge_path", required=True)
    parser.add_argument("--node_id_col", default="node_id")
    parser.add_argument("--source_col", default="source_id")
    parser.add_argument("--target_col", default="target_id")
    parser.add_argument("--output_dir", default="./greedy_results")
    parser.add_argument("--phase_count", type=int, default=3)
    parser.add_argument("--max_edges", type=int, default=None)
    parser.add_argument("--baseline_iter", type=int, default=500)
    parser.add_argument("--greedy_iter", type=int, default=2000)
    parser.add_argument("--priorinet_iter", type=int, default=500)
    parser.add_argument("--search_trials", type=int, default=20,
                        help="Number of random configs to try for the Optimized condition")
    parser.add_argument("--search_seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"Greedy benchmark — {timestamp}")
    print(f"Output → {output_dir.resolve()}")
    print(f"Search trials: {args.search_trials}")

    optimized_args, best_config, best_search_score = run_optimized_condition(
        output_dir=output_dir,
        node_path=args.node_path,
        edge_path=args.edge_path,
        node_id_col=args.node_id_col,
        source_col=args.source_col,
        target_col=args.target_col,
        max_edges=args.max_edges,
        n_trials=args.search_trials,
        seed=args.search_seed,
    )

    conditions = {
        "Baseline": [
            "--max_iter", str(args.baseline_iter),
            "--scaling_ratio", "2.0",
            "--gravity", "1.0",
        ],
        "Greedy": [
            "--max_iter", str(args.greedy_iter),
            "--scaling_ratio", "10.0",
            "--gravity", "1.0",
            "--prevent_overlapping",
        ],
        "Optimized": optimized_args,
        "PrioriNet": [
            "--max_iter", str(args.priorinet_iter),
            "--scaling_ratio", "2.0",
            "--gravity", "1.0",
            "--enable_batching",
            "--phase_count", str(args.phase_count),
            "--priority_mode", "pca",
            "--no_stitch_phase",
        ],
    }

    results = {}
    for label, extra_args in conditions.items():
        mpath = run_condition(
            label=label,
            extra_layout_args=extra_args,
            output_dir=output_dir,
            node_path=args.node_path,
            edge_path=args.edge_path,
            node_id_col=args.node_id_col,
            source_col=args.source_col,
            target_col=args.target_col,
            max_edges=args.max_edges,
        )
        results[label] = load_metrics(mpath)

    print_comparison(results)

    summary_path = output_dir / f"summary_{timestamp}.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "best_search_config": best_config,
                "best_search_composite": best_search_score,
                "results": {label: results[label] for label in conditions},
            },
            f, indent=2,
        )
    print(f"\nSummary → {summary_path}")

if __name__ == "__main__":
    main()
