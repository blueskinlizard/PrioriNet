
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from metrics_api import (
    CudaMetrics,
    Reference,
    Topology,
    build_stress_pairs,
    build_topo_neighbors,
    crossing_sample,
)

TOL = {
    np.dtype(np.float64): dict(rel=1e-9, abs=1e-12),
    np.dtype(np.float32): dict(rel=2e-3, abs=1e-6),
}

GREEN = "\033[32m"; RED = "\033[31m"; YEL = "\033[33m"; DIM = "\033[2m"; OFF = "\033[0m"

def synth_layout(kind, n, seed=7):
    rng = np.random.default_rng(seed)
    if kind == "grid":
        side = int(np.ceil(np.sqrt(n)))
        gx, gy = np.meshgrid(np.arange(side), np.arange(side))
        pos = np.stack([gx.ravel(), gy.ravel()], axis=1)[:n].astype(np.float64)
        return pos * 10.0
    if kind == "collinear":
        x = np.arange(n, dtype=np.float64) * 3.0
        return np.stack([x, np.zeros(n)], axis=1)
    if kind == "coincident":
        pos = rng.normal(0, 100, size=(n, 2))

        pos[1::2] = pos[0::2][: len(pos[1::2])]
        return pos
    if kind == "random":
        return rng.normal(0, 500, size=(n, 2))
    raise ValueError(kind)

def synth_graph(n, kind, seed=7):
    rng = np.random.default_rng(seed + 1)
    if kind == "grid":
        side = int(np.ceil(np.sqrt(n)))
        src, dst = [], []
        for i in range(n):
            r, c = divmod(i, side)
            if c + 1 < side and i + 1 < n:
                src.append(i); dst.append(i + 1)
            if (r + 1) * side + c < n:
                src.append(i); dst.append(i + side)
        return np.asarray(src), np.asarray(dst)
    m = max(n, int(n * 1.5))
    src = rng.integers(0, n, size=m)
    dst = rng.integers(0, n, size=m)
    keep = src != dst
    return src[keep], dst[keep]

def cmp(name, ref, gpu, key, tol, extra=""):
    r = ref[key]
    g = gpu[key]
    if isinstance(r, (int, np.integer)) and isinstance(g, (int, np.integer)):
        ok = int(r) == int(g)
        delta = f"{int(g) - int(r):+d}"
        rel = 0.0 if ok else float("inf")
    else:
        r = float(r); g = float(g)
        diff = abs(g - r)
        denom = max(abs(r), 1e-300)
        rel = diff / denom
        ok = diff <= tol["abs"] or rel <= tol["rel"]
        delta = f"{g - r:+.3e}"

    mark = f"{GREEN}PASS{OFF}" if ok else f"{RED}FAIL{OFF}"
    print(f"    {mark}  {name:<28} ref={r!s:<22.22} gpu={g!s:<22.22} "
          f"d={delta:<12} rel={rel:.2e} {DIM}{extra}{OFF}")
    return ok

def run(pos, node_ids, esrc, edst, dtype, args):
    print(f"\n{'='*100}")
    print(f"  N={len(pos):,}  E={len(esrc):,}  dtype={np.dtype(dtype).name}")
    print(f"{'='*100}")

    tol = TOL[np.dtype(dtype)]

    t0 = time.time()
    topo = Topology.build(node_ids, esrc, edst)
    print(f"  {DIM}topology built in {(time.time()-t0)*1000:.0f}ms "
          f"({len(topo.edge_src):,} edges kept){OFF}")

    ref = Reference(topo)
    gpu = CudaMetrics(topo, dtype=dtype).upload_positions(pos)

    pos64 = np.ascontiguousarray(pos, dtype=np.float64)

    results = {}
    N = topo.n_nodes
    rng = np.random.default_rng(42)

    print(f"\n  {YEL}deterministic{OFF}")

    r = ref.edge_length_uniformity(pos64)
    g = gpu.edge_length_uniformity()
    results["edge_length_uniformity"] = all([
        cmp("elu.score", r, g, "score", tol),
        cmp("elu.mean_length", r, g, "mean_edge_length", tol),
        cmp("elu.cv", r, g, "coefficient_of_variation", tol),
    ])

    r = ref.angular_resolution(pos64)
    g = gpu.angular_resolution()
    results["angular_resolution"] = all([
        cmp("angres.score", r, g, "score", tol),
        cmp("angres.nodes_evaluated", r, g, "nodes_evaluated", tol),
    ])

    print(f"\n  {YEL}sampled — exact mode (same indices both sides){OFF}")

    E = len(topo.edge_src)
    if E >= 2:
        i_idx, j_idx, exh = crossing_sample(E, args.crossing_samples)
        gpu.upload_crossing_sample(i_idx, j_idx)
        r = ref.crossing_angle(pos64, i_idx, j_idx)
        g = gpu.crossing_angle()
        results["edge_crossing_angle"] = all([
            cmp("cross.score", r, g, "score", tol,
                f"{len(i_idx):,} pairs{' exhaustive' if exh else ''}"),
            cmp("cross.crossings_found", r, g, "crossings_found", tol),
            cmp("cross.score_count", r, g, "score_count", tol),
        ])

    t0 = time.time()
    pairs = build_stress_pairs(topo, sample_nodes=min(args.stress_samples, N),
                              max_hops=args.stress_max_hops)
    t_pairs = (time.time() - t0) * 1000
    if len(pairs[0]):
        gpu.upload_stress_pairs(pairs)

        scale = ref.layout_scale(pos64)
        r = ref.stress(pos64, pairs, scale)
        g = gpu.stress(scale)
        results["stress"] = all([
            cmp("stress.score", r, g, "score", tol,
                f"{len(pairs[0]):,} pairs, BFS {t_pairs:.0f}ms"),
            cmp("stress.normalised", r, g, "normalised_stress", tol),
            cmp("stress.pairs_evaluated", r, g, "pairs_evaluated", tol),
        ])
    else:
        print(f"    {DIM}stress: no pairs within {args.stress_max_hops} hops{OFF}")

    print(f"\n  {YEL}grid-based{OFF}")

    node_radius = 8.5
    radii = np.full(N, node_radius, dtype=np.float64)
    n_occ = min(args.occlusion_samples, N)
    occ_idx = (np.arange(N, dtype=np.int32) if n_occ >= N
               else rng.choice(N, size=n_occ, replace=False).astype(np.int32))

    gpu.build_grid(cell_size=4.0 * node_radius)
    gpu.upload_occlusion_sample(occ_idx, radii)
    r = ref.node_occlusion(pos64, occ_idx, radii)
    g = gpu.node_occlusion()
    results["node_occlusion"] = all([
        cmp("occl.score", r, g, "score", tol, f"{n_occ:,} sampled"),
        cmp("occl.occluded_nodes", r, g, "occluded_nodes", tol),
    ])

    k = args.np_k
    n_np = min(args.np_samples, N)
    np_idx = (np.arange(N, dtype=np.int32) if n_np >= N
              else rng.choice(N, size=n_np, replace=False).astype(np.int32))
    topo_nbrs, topo_counts = build_topo_neighbors(topo, np_idx, k=k)
    gpu.upload_np_sample(np_idx, topo_nbrs, topo_counts, k)
    r = ref.neighborhood_preservation(pos64, np_idx, k=k)
    g = gpu.neighborhood_preservation()

    ties = ref.kth_distance_ties(pos64, np_idx, k=k)
    tie_frac = ties / max(n_np, 1)
    np_tol = tol
    note = f"{n_np:,} sampled, k={k}"
    if tie_frac > 0.01:

        np_tol = dict(rel=max(tol["rel"], 0.08 * tie_frac), abs=tol["abs"])
        note += (f"  {YEL}[{ties}/{n_np} kNN ties at cutoff "
                 f"-> rel tol {np_tol['rel']:.1%}]{OFF}")

    results["neighborhood_preservation"] = all([
        cmp("nbpres.score", r, g, "score", np_tol, note),
        cmp("nbpres.nodes_evaluated", r, g, "nodes_evaluated", tol),
    ])

    if args.bench:
        bench(ref, gpu, pos64, topo, pairs, scale, occ_idx, radii,
              np_idx, topo_nbrs, topo_counts, k, i_idx, j_idx)

    return results

def bench(ref, gpu, pos64, topo, pairs, scale, occ_idx, radii,
          np_idx, topo_nbrs, topo_counts, k, i_idx, j_idx):
    print(f"\n  {YEL}steady-state cost per evaluation (topology/BFS excluded){OFF}")

    def timeit(fn, n=5):
        fn()
        t0 = time.time()
        for _ in range(n):
            fn()
        return (time.time() - t0) / n * 1000

    rows = [
        ("edge_length_uniformity",
         lambda: ref.edge_length_uniformity(pos64),
         lambda: gpu.edge_length_uniformity()),
        ("angular_resolution",
         lambda: ref.angular_resolution(pos64),
         lambda: gpu.angular_resolution()),
        ("edge_crossing_angle",
         lambda: ref.crossing_angle(pos64, i_idx, j_idx),
         lambda: gpu.crossing_angle()),
        ("stress",
         lambda: ref.stress(pos64, pairs, scale),
         lambda: gpu.stress(scale)),
        ("node_occlusion",
         lambda: ref.node_occlusion(pos64, occ_idx, radii),
         lambda: gpu.node_occlusion()),
        ("neighborhood_preservation",
         lambda: ref.neighborhood_preservation(pos64, np_idx, k=k),
         lambda: gpu.neighborhood_preservation()),
    ]

    print(f"    {'metric':<28} {'CPU ref':>12} {'CUDA':>12} {'speedup':>10}")
    print(f"    {'-'*64}")
    tc = tg = 0.0
    for name, f_ref, f_gpu in rows:
        a = timeit(f_ref, n=3)
        b = timeit(f_gpu, n=10)
        tc += a; tg += b
        print(f"    {name:<28} {a:>10.2f}ms {b:>10.2f}ms {a/b:>9.1f}x")
    print(f"    {'-'*64}")
    print(f"    {'TOTAL (all six)':<28} {tc:>10.2f}ms {tg:>10.2f}ms {tc/tg:>9.1f}x")

    print(f"\n    {DIM}a 5,000-evaluation greedy run: "
          f"CPU {tc*5000/1000/60:.1f} min  vs  CUDA {tg*5000/1000/60:.2f} min{OFF}")

def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--node_path")
    p.add_argument("--edge_path")
    p.add_argument("--synthetic", choices=["grid", "collinear", "coincident", "random", "all"],
                   default="all")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--dtype", choices=["float64", "float32", "both"], default="both")
    p.add_argument("--max_nodes", type=int, default=None,
                   help="Subsample a real dataset. The CPU reference is O(N) "
                        "Python loops, so full 68k runs take minutes.")
    p.add_argument("--crossing_samples", type=int, default=200_000)
    p.add_argument("--stress_samples", type=int, default=300)
    p.add_argument("--stress_max_hops", type=int, default=5)
    p.add_argument("--occlusion_samples", type=int, default=2000)
    p.add_argument("--np_samples", type=int, default=1000)
    p.add_argument("--np_k", type=int, default=10)
    p.add_argument("--bench", action="store_true")
    args = p.parse_args()

    dtypes = ([np.float64, np.float32] if args.dtype == "both"
              else [getattr(np, args.dtype)])

    cases = []
    if args.node_path and args.edge_path:
        import pandas as pd
        nodes = pd.read_csv(args.node_path)
        edges = pd.read_csv(args.edge_path)
        node_ids = nodes["node_id"].values
        if args.max_nodes and args.max_nodes < len(node_ids):
            node_ids = node_ids[: args.max_nodes]
            keep = edges["source_id"].isin(node_ids) & edges["target_id"].isin(node_ids)
            edges = edges[keep]

        for kind in ["random", "grid"]:
            pos = synth_layout(kind, len(node_ids))
            cases.append((f"{Path(args.node_path).stem}/{kind}", pos, node_ids,
                          edges["source_id"].values, edges["target_id"].values))
    else:
        kinds = (["grid", "collinear", "coincident", "random"]
                 if args.synthetic == "all" else [args.synthetic])
        for kind in kinds:
            pos = synth_layout(kind, args.n)
            esrc, edst = synth_graph(args.n, kind)
            cases.append((f"synthetic/{kind}", pos,
                          np.arange(args.n), esrc, edst))

    all_results = {}
    for label, pos, node_ids, esrc, edst in cases:
        for dt in dtypes:
            print(f"\n\n{'#'*100}")
            print(f"#  {label}   [{np.dtype(dt).name}]")
            print(f"{'#'*100}")
            res = run(pos, node_ids, esrc, edst, dt, args)
            for m, ok in res.items():
                all_results.setdefault((label, np.dtype(dt).name, m), ok)

    print(f"\n\n{'='*100}")
    print("  SUMMARY")
    print(f"{'='*100}")
    failed = [(k, v) for k, v in all_results.items() if not v]
    by_dtype = {}
    for (label, dt, metric), ok in all_results.items():
        by_dtype.setdefault(dt, []).append(ok)
    for dt, oks in sorted(by_dtype.items()):
        n_ok = sum(oks)
        col = GREEN if n_ok == len(oks) else RED
        print(f"  {dt:<10} {col}{n_ok}/{len(oks)}{OFF} metric checks passed")
    if failed:
        print(f"\n  {RED}failures:{OFF}")
        for (label, dt, metric), _ in failed:
            print(f"    {label:<30} {dt:<10} {metric}")
        return 1
    print(f"\n  {GREEN}all checks passed{OFF}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
