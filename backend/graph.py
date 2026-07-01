import fcntl
import io
import json
import math
import multiprocessing as mp
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from multiprocessing import Queue
from pathlib import Path

import cudf
import cugraph as cg
import cupy as cp
import networkx as nx
import numpy as np
import nx_cugraph as nxcg
import pandas as pd
import pyarrow as pa
from scipy.spatial import cKDTree
from spec import LayoutSpec

_worker_pool = None
_worker_input_queues = []
_worker_output_queue = None


def _persistent_worker(input_queue, output_queue):

    while True:
        msg = input_queue.get()
        if msg is None:
            break

        (
            phase_index,
            node_ids_sorted,
            subgraph_edges_pd,
            spec_dict,
            reverse_map,
            node_ids,
            score_lookup,
        ) = msg

        from spec import LayoutSpec

        spec = LayoutSpec(**spec_dict)

        node_mass_df = None
        if score_lookup is not None:
            raw = np.array(
                [score_lookup.get(int(nid), 0.5) for nid in node_ids_sorted],
                dtype=np.float32,
            )
            priority = 1.0 - raw
            mass = spec.mass_min + priority * (spec.mass_max - spec.mass_min)
            node_mass_df = cudf.DataFrame(
                {
                    "vertex": list(range(len(node_ids_sorted))),
                    "mass": mass.tolist(),
                }
            )

        subgraph_edges_cudf = cudf.from_pandas(subgraph_edges_pd)
        local_vertices = cudf.Series(list(range(len(node_ids_sorted))))
        G = cg.Graph()
        G.from_cudf_edgelist(
            subgraph_edges_cudf,
            source="source_id",
            destination="target_id",
            renumber=False,
            vertices=local_vertices,
        )
        vertex_radius_df = (
            cudf.DataFrame(
                {
                    "vertex": list(range(len(node_ids_sorted))),
                    "radius": [spec.node_radius] * len(node_ids_sorted),
                }
            )
            if spec.prevent_overlapping
            else None
        )

        layout = cg.force_atlas2(
            G,
            max_iter=spec.max_iter,
            scaling_ratio=spec.scaling_ratio,
            gravity=spec.gravity,
            prevent_overlapping=spec.prevent_overlapping,
            vertex_radius=vertex_radius_df,
            vertex_mass=node_mass_df,
        )

        cp.cuda.Stream.null.synchronize()

        layout_pd = layout.to_pandas()
        print(
            f"[Worker {phase_index}] x range: {layout_pd['x'].min():.1f} to {layout_pd['x'].max():.1f}, y range: {layout_pd['y'].min():.1f} to {layout_pd['y'].max():.1f}"
        )
        layout_pd["vertex"] = layout_pd["vertex"].map(reverse_map)
        layout_pd = layout_pd.rename(columns={"vertex": "node_id"})
        layout_pd = layout_pd[layout_pd["node_id"].isin(node_ids)]
        layout_pd["is_primary"] = True
        output_queue.put((phase_index, layout_pd))


def init_worker_pool(num_workers):
    global _worker_pool, _worker_input_queues, _worker_output_queue
    ctx = mp.get_context("spawn")
    _worker_output_queue = ctx.Queue()
    _worker_input_queues = [ctx.Queue() for _ in range(num_workers)]
    _worker_pool = [
        ctx.Process(
            target=_persistent_worker,
            args=(_worker_input_queues[i], _worker_output_queue),
            daemon=True,
        )
        for i in range(num_workers)
    ]
    for p in _worker_pool:
        p.start()
    print(f"Worker pool started: {num_workers} persistent CUDA processes")


def shutdown_worker_pool():
    for q in _worker_input_queues:
        q.put(None)
    for p in _worker_pool:
        p.join()


class Graph:
    def __init__(self, nodes_df, edges_df, spec: LayoutSpec) -> None:
        self.spec = spec
        self._node_composite_scores = None
        if spec.max_edges and spec.max_edges < len(edges_df):
            edges_df = edges_df.head(spec.max_edges)
            needed_ids = pd.concat(
                [edges_df["source_id"], edges_df["target_id"]]
            ).unique()
            nodes_df = nodes_df[nodes_df["node_id"].isin(needed_ids)]
            print(f"Edge limiting: → {len(edges_df)} edges")
            print(f"Node filtering: → {len(nodes_df)} nodes")
        unique_ids = nodes_df["node_id"].unique()
        id_mapping = pd.Series(range(len(unique_ids)), index=unique_ids)
        nodes_df = nodes_df.copy()
        nodes_df["node_id"] = nodes_df["node_id"].map(id_mapping)
        edges_df = edges_df.copy()
        edges_df["source_id"] = edges_df["source_id"].map(id_mapping)
        edges_df["target_id"] = edges_df["target_id"].map(id_mapping)
        self.edges_df = cudf.from_pandas(edges_df)
        self.nodes_df = cudf.from_pandas(nodes_df)

    def _random_priority_split(self):
        all_node_ids = self.nodes_df["node_id"].to_pandas().tolist()
        np.random.seed(41)
        priorities = np.random.random(len(all_node_ids))
        threshold = np.median(priorities)
        high_priority_mask = priorities >= threshold
        high_priority = set(np.array(all_node_ids)[high_priority_mask])
        low_priority = set(np.array(all_node_ids)[~high_priority_mask])
        print(f"High Priority: {len(high_priority)} nodes")
        print(f"Low Priority: {len(low_priority)} nodes")
        return high_priority, low_priority

    def _layout_subgraph(
        self,
        node_ids,
        edges_df,
        phase_name,
        iterations=None,
        pos_list=None,
        anchor_ids=None,
        score_lookup=None,
    ):
        all_node_ids = node_ids
        if anchor_ids is not None:
            all_node_ids = node_ids | anchor_ids

        all_node_ids_sorted = sorted(list(all_node_ids))
        local_map = {orig: i for i, orig in enumerate(all_node_ids_sorted)}
        reverse_map = {i: orig for orig, i in local_map.items()}

        all_node_ids_cudf = cudf.Series(all_node_ids_sorted)
        subgraph_edges_pd = (
            edges_df[
                edges_df["source_id"].isin(all_node_ids_cudf)
                & edges_df["target_id"].isin(all_node_ids_cudf)
            ]
            .to_pandas()
            .copy()
        )

        subgraph_edges_pd["source_id"] = subgraph_edges_pd["source_id"].map(local_map)
        subgraph_edges_pd["target_id"] = subgraph_edges_pd["target_id"].map(local_map)
        subgraph_edges_cudf = cudf.from_pandas(subgraph_edges_pd)
        local_vertices = cudf.Series(list(range(len(all_node_ids_sorted))))

        if pos_list is not None:
            pos_pd = pos_list.to_pandas().copy()
            pos_pd["vertex"] = pos_pd["vertex"].map(local_map)
            pos_pd = pos_pd.dropna(subset=["vertex"])
            pos_pd["vertex"] = pos_pd["vertex"].astype(int)
            covered = set(pos_pd["vertex"].tolist())
            missing = [i for i in range(len(all_node_ids_sorted)) if i not in covered]
            if missing:
                filler = pd.DataFrame(
                    {"vertex": missing, "x": np.float32(0.0), "y": np.float32(0.0)}
                )
                pos_pd = pd.concat([pos_pd, filler], ignore_index=True)
            pos_pd = pos_pd.sort_values("vertex").reset_index(drop=True)
            pos_list = cudf.from_pandas(pos_pd)

        G = cg.Graph()
        G.from_cudf_edgelist(
            subgraph_edges_cudf,
            source="source_id",
            destination="target_id",
            renumber=False,
            vertices=local_vertices,
        )
        fa2_kwargs = dict(
            max_iter=iterations,
            scaling_ratio=self.spec.scaling_ratio,
            gravity=self.spec.gravity,
            prevent_overlapping=self.spec.prevent_overlapping,
            vertex_radius=self._make_vertex_radius(len(all_node_ids_sorted)),
            vertex_mass=self._make_vertex_mass(all_node_ids_sorted, score_lookup),
        )
        print(
            f"[{phase_name}] FA2 input: {len(all_node_ids_sorted)} nodes, {len(subgraph_edges_pd)} edges"
        )
        layout = cg.force_atlas2(G, **fa2_kwargs)
        layout_pd = layout.to_pandas()
        layout_pd["vertex"] = layout_pd["vertex"].map(reverse_map)
        layout_pd = layout_pd.rename(columns={"vertex": "node_id"})

        return layout_pd[layout_pd["node_id"].isin(node_ids)]

    def _merge_subgraph_layouts(self, layout1, layout2):
        merged = pd.concat([layout1, layout2], ignore_index=True)
        print(f"Merged layout: {len(merged)} total nodes")
        return merged

    def _random_phase_split(self, phase_count):
        all_node_ids = self.nodes_df["node_id"].to_pandas().tolist()
        np.random.seed(41)
        shuffled = np.random.permutation(all_node_ids)
        chunks = np.array_split(shuffled, phase_count)
        phases = [set(chunk.tolist()) for chunk in chunks]
        for i, phase in enumerate(phases):
            print(f"Phase {i + 1}: {len(phase)} nodes")
        return phases

    def _make_pos_list_for_phase(self, phase_index: int) -> tuple:
        if not self._completed_layouts:
            return None, None
        prev_merged = pd.concat(self._completed_layouts, ignore_index=True)
        anchor_ids = set(prev_merged["node_id"].tolist())
        pos_df = (
            prev_merged[["node_id", "x", "y"]]
            .rename(columns={"node_id": "vertex"})
            .reset_index(drop=True)
        )
        pos_df["x"] = pos_df["x"].astype("float32")
        pos_df["y"] = pos_df["y"].astype("float32")
        pos_list = cudf.from_pandas(pos_df)
        return pos_list, anchor_ids

    def _make_vertex_radius(self, n: int):
        if not self.spec.prevent_overlapping:
            return None
        return cudf.DataFrame(
            {
                "vertex": list(range(n)),
                "radius": [self.spec.node_radius] * n,
            }
        )

    def force_layout(self) -> cudf.DataFrame:
        if not self.spec.enable_batching:
            print("Running standard single-pass layout")
            G = cg.Graph()
            G.from_cudf_edgelist(
                self.edges_df,
                source="source_id",
                destination="target_id",
                renumber=False,
                vertices=self.nodes_df["node_id"],
            )
            layout = cg.force_atlas2(
                G,
                max_iter=self.spec.max_iter,
                scaling_ratio=self.spec.scaling_ratio,
                gravity=self.spec.gravity,
                prevent_overlapping=self.spec.prevent_overlapping,
                vertex_radius=self._make_vertex_radius(len(self.nodes_df)),
            )
            layout = layout.rename(columns={"vertex": "node_id"})
            layout = layout.to_pandas()
            layout["is_primary"] = True
            layout = cudf.from_pandas(layout)
            nodes_with_positions = self.nodes_df.merge(
                layout, on="node_id", how="inner"
            )
            return nodes_with_positions

        elif self.spec.batching_mode == "hierarchical":
            phase_count = self.spec.phase_count
            self._phases = self._phase_split(phase_count)
            self._completed_layouts = []

            if self.spec.phase_mode == "parallel":
                return self._force_layout_parallel()
            else:
                return self.force_layout_phase(0)

        else:
            raise ValueError(f"Unknown batching_mode: {self.spec.batching_mode}")

    def _force_layout_parallel(self, phase_ready_callback=None) -> cudf.DataFrame:
        print(f"Running parallel layout across {self.spec.phase_count} phases")
        if not hasattr(self, "_phases") or self._phases is None:
            self._phases = self._phase_split(self.spec.phase_count)
        self._completed_layouts = [None] * self.spec.phase_count

        edges_pd = self.edges_df.to_pandas()
        for i in range(self.spec.phase_count):
            node_ids = self._phases[i]
            node_ids_sorted = sorted(list(node_ids))
            local_map = {orig: j for j, orig in enumerate(node_ids_sorted)}
            reverse_map = {j: orig for orig, j in local_map.items()}
            mask = edges_pd["source_id"].isin(node_ids) & edges_pd["target_id"].isin(
                node_ids
            )
            subgraph_edges_pd = edges_pd[mask].copy()
            subgraph_edges_pd["source_id"] = subgraph_edges_pd["source_id"].map(
                local_map
            )
            subgraph_edges_pd["target_id"] = subgraph_edges_pd["target_id"].map(
                local_map
            )
            print(
                f"[Phase {i+1}] FA2 input: {len(node_ids_sorted)} nodes, {len(subgraph_edges_pd)} edges"
            )
            score_lookup = None
            if self._node_composite_scores is not None:
                score_lookup = dict(
                    zip(
                        self._node_composite_scores["node_id"],
                        self._node_composite_scores["pc1"],
                    )
                )
            _worker_input_queues[i].put(
                (
                    i,
                    node_ids_sorted,
                    subgraph_edges_pd,
                    self.spec.__dict__,
                    reverse_map,
                    node_ids,
                    score_lookup,
                )
            )

        t_launch = time.time()
        results = [_worker_output_queue.get() for _ in range(self.spec.phase_count)]
        print(f"[Parallel] all processes done: {(time.time() - t_launch)*1000:.0f}ms")

        for phase_index, layout_pd in sorted(results):
            self._completed_layouts[phase_index] = layout_pd
            if phase_ready_callback:
                phase_ready_callback(phase_index)

        merged = pd.concat(self._completed_layouts, ignore_index=True)
        merged_cudf = cudf.from_pandas(merged)
        nodes_with_positions = self.nodes_df.merge(
            merged_cudf, on="node_id", how="inner"
        )
        print(f"Parallel layout complete: {len(nodes_with_positions)} nodes total\n")
        return nodes_with_positions

    def force_layout_phase(self, phase_index: int) -> cudf.DataFrame:
        if not self.spec.enable_batching or self.spec.batching_mode != "hierarchical":
            raise RuntimeError("Phase layout only available for hierarchical batching")

        node_ids = self._phases[phase_index]
        phase_name = f"Phase {phase_index + 1}"

        pos_list, anchor_ids = None, None
        if self.spec.phase_mode == "sequential" and phase_index > 0:
            pos_list, anchor_ids = self._make_pos_list_for_phase(phase_index)

        score_lookup = None
        if self._node_composite_scores is not None:
            score_lookup = dict(
                zip(
                    self._node_composite_scores["node_id"],
                    self._node_composite_scores["pc1"],
                )
            )

        phase_layout = self._layout_subgraph(
            node_ids,
            self.edges_df,
            phase_name,
            iterations=self.spec.max_iter,
            pos_list=pos_list,
            anchor_ids=anchor_ids,
            score_lookup=score_lookup,
        )
        phase_layout["is_primary"] = True
        self._completed_layouts.append(phase_layout)
        merged = pd.concat(self._completed_layouts, ignore_index=True)
        merged_cudf = cudf.from_pandas(merged)
        nodes_with_positions = self.nodes_df.merge(
            merged_cudf, on="node_id", how="inner"
        )
        print(
            f"{phase_name} ready for rendering ({len(nodes_with_positions)} nodes total)\n"
        )
        return nodes_with_positions

    def get_phase_edges(self, phase_index: int):
        node_ids = cudf.Series(list(self._phases[phase_index]))
        return self.edges_df[
            self.edges_df["source_id"].isin(node_ids)
            & self.edges_df["target_id"].isin(node_ids)
        ]

    @staticmethod
    def compute_overlap_similarity(edges_df):
        G = cg.Graph()
        G.from_cudf_edgelist(edges_df, source="source_id", destination="target_id")
        return cg.overlap(G)

    def get_stitch_edges(self):
        intra_phase_indices = set()
        for phase_nodes in self._phases:
            node_ids_cudf = cudf.Series(list(phase_nodes))
            intra = self.edges_df[
                self.edges_df["source_id"].isin(node_ids_cudf)
                & self.edges_df["target_id"].isin(node_ids_cudf)
            ]
            intra_phase_indices.update(intra.index.to_pandas().tolist())
        edges_pd = self.edges_df.to_pandas()
        cross_phase = cudf.from_pandas(
            edges_pd[~edges_pd.index.isin(intra_phase_indices)]
        )
        print(f"Stitch: {len(cross_phase)} cross-phase edges")
        return cross_phase

    def force_layout_phase_stitch(self) -> cudf.DataFrame:
        merged = pd.concat(self._completed_layouts, ignore_index=True)
        merged_cudf = cudf.from_pandas(merged)
        return self.nodes_df.merge(merged_cudf, on="node_id", how="inner")

    @staticmethod
    def _seg_intersect(p1, p2, p3, p4):
        d1 = p2 - p1
        d2 = p4 - p3
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-10:
            return None
        t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / cross
        u = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / cross
        if 1e-6 < t < 1 - 1e-6 and 1e-6 < u < 1 - 1e-6:
            return p1 + t * d1
        return None

    @staticmethod
    def _acute_angle(d1, d2):
        n1 = np.linalg.norm(d1)
        n2 = np.linalg.norm(d2)
        if n1 < 1e-10 or n2 < 1e-10:
            return None
        cos_a = np.clip(abs(np.dot(d1, d2)) / (n1 * n2), 0.0, 1.0)
        angle = math.degrees(math.acos(cos_a))
        return min(angle, 180.0 - angle)

    @staticmethod
    def _build_positions_and_edges(layout_cudf, edges_cudf):
        layout_pd = layout_cudf[["node_id", "x", "y"]].to_pandas()
        edges_pd = edges_cudf[["source_id", "target_id"]].to_pandas()
        node_ids = layout_pd["node_id"].values
        id_to_idx = {int(nid): idx for idx, nid in enumerate(node_ids)}
        positions = layout_pd[["x", "y"]].values.astype(np.float64)
        edge_rows = [
            (id_to_idx[int(r.source_id)], id_to_idx[int(r.target_id)])
            for r in edges_pd.itertuples()
            if int(r.source_id) in id_to_idx and int(r.target_id) in id_to_idx
        ]
        edges_arr = (
            np.array(edge_rows, dtype=np.int64)
            if edge_rows
            else np.empty((0, 2), dtype=np.int64)
        )
        return positions, edges_arr, id_to_idx

    def metric_stress(
        self,
        layout_cudf,
        edges_cudf,
        sample_nodes: int = 500,
        max_hops: int = 10,
        seed: int = 42,
    ) -> dict:
        import time
        from collections import deque

        import numpy as np

        t0 = time.time()

        layout_pd = layout_cudf[["node_id", "x", "y"]].to_pandas()
        edges_pd = edges_cudf[["source_id", "target_id"]].to_pandas()
        node_ids = layout_pd["node_id"].values.tolist()
        N = len(node_ids)

        if N < 2:
            return {
                "score": 1.0,
                "pairs_evaluated": 0,
                "normalised_stress": 0.0,
                "compute_time_ms": 0.0,
            }

        id_to_idx = {int(nid): i for i, nid in enumerate(node_ids)}
        pos = layout_pd[["x", "y"]].values.astype(np.float64)

        adj = [[] for _ in range(N)]
        for row in edges_pd.itertuples(index=False):
            s = id_to_idx.get(int(row.source_id))
            t = id_to_idx.get(int(row.target_id))
            if s is not None and t is not None:
                adj[s].append(t)
                adj[t].append(s)

        edge_lengths = []
        for row in edges_pd.itertuples(index=False):
            s = id_to_idx.get(int(row.source_id))
            t = id_to_idx.get(int(row.target_id))
            if s is not None and t is not None:
                edge_lengths.append(np.linalg.norm(pos[s] - pos[t]))
        if not edge_lengths:
            return {
                "score": 1.0,
                "pairs_evaluated": 0,
                "normalised_stress": 0.0,
                "compute_time_ms": 0.0,
            }
        layout_scale = float(np.mean(edge_lengths))

        def bfs_distances(src, max_hops):
            dist = {src: 0}
            queue = deque([(src, 0)])
            while queue:
                u, depth = queue.popleft()
                if depth >= max_hops:
                    continue
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = depth + 1
                        queue.append((v, dist[v]))
            return dist

        rng = np.random.default_rng(seed)
        sample_size = min(sample_nodes, N)
        sources = rng.choice(N, size=sample_size, replace=False).tolist()

        stress_sum = 0.0
        pair_count = 0

        for src in sources:
            d_graph = bfs_distances(src, max_hops)
            p_src = pos[src]
            for dst, g_dist in d_graph.items():
                if dst <= src or g_dist == 0:
                    continue
                d_layout_raw = float(np.linalg.norm(pos[dst] - p_src))
                d_layout_norm = d_layout_raw / layout_scale
                stress_sum += (d_layout_norm - g_dist) ** 2 / (g_dist**2)
                pair_count += 1

        if pair_count == 0:
            return {
                "score": 1.0,
                "pairs_evaluated": 0,
                "normalised_stress": 0.0,
                "compute_time_ms": 0.0,
                "note": "no reachable pairs within max_hops",
            }

        normalised_stress = stress_sum / pair_count
        score = 1.0 / (1.0 + normalised_stress)

        return {
            "score": round(score, 4),
            "normalised_stress": round(normalised_stress, 4),
            "pairs_evaluated": pair_count,
            "sample_nodes_used": sample_size,
            "max_hops": max_hops,
            "layout_scale": round(layout_scale, 4),
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def metric_neighborhood_preservation(
        self,
        layout_cudf,
        edges_cudf,
        k: int = 10,
        sample_nodes: int = 1000,
        seed: int = 42,
    ) -> dict:
        t0 = time.time()

        layout_pd = layout_cudf[["node_id", "x", "y"]].to_pandas()
        edges_pd = edges_cudf[["source_id", "target_id"]].to_pandas()
        node_ids = layout_pd["node_id"].values.tolist()
        N = len(node_ids)

        if N < 2:
            return {"score": 1.0, "nodes_evaluated": 0, "k": k, "compute_time_ms": 0.0}

        id_to_idx = {int(nid): i for i, nid in enumerate(node_ids)}
        pos = layout_pd[["x", "y"]].values.astype(np.float64)

        adj = [[] for _ in range(N)]
        for row in edges_pd.itertuples(index=False):
            s = id_to_idx.get(int(row.source_id))
            t = id_to_idx.get(int(row.target_id))
            if s is not None and t is not None:
                adj[s].append(t)
                adj[t].append(s)

        tree = cKDTree(pos)
        k_spatial = min(k + 1, N)

        def bfs_k_neighbors(src, k):
            visited = {src}
            queue = deque([(src, 0)])
            result = []
            while queue and len(result) < k:
                u, depth = queue.popleft()
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        result.append(v)
                        if len(result) < k:
                            queue.append((v, depth + 1))
            return set(result[:k])

        rng = np.random.default_rng(seed)
        sample_size = min(sample_nodes, N)
        sampled = rng.choice(N, size=sample_size, replace=False).tolist()

        scores = []
        for idx in sampled:
            topo_nbrs = bfs_k_neighbors(idx, k)
            if not topo_nbrs:
                continue

            _, sp_indices = tree.query(pos[idx], k=k_spatial)
            spatial_nbrs = set(int(i) for i in sp_indices if int(i) != idx)

            topo_k = set(list(topo_nbrs)[:k])
            spatial_k = set(list(spatial_nbrs)[:k])

            intersection = len(topo_k & spatial_k)
            union = len(topo_k | spatial_k)
            scores.append(intersection / union if union > 0 else 0.0)

        global_score = float(np.mean(scores)) if scores else 0.0

        return {
            "score": round(global_score, 4),
            "k": k,
            "nodes_evaluated": len(scores),
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def metric_node_occlusion(
        self,
        layout_cudf,
        node_radius: float = 8.5,
        sample_nodes: int = 2000,
        seed: int = 42,
    ) -> dict:
        t0 = time.time()
        cols = [c for c in layout_cudf.columns]
        has_mass = "mass" in cols
        fetch = ["node_id", "x", "y"] + (["mass"] if has_mass else [])
        layout_pd = layout_cudf[fetch].to_pandas()
        N = len(layout_pd)

        if N < 2:
            return {
                "score": 1.0,
                "occluded_nodes": 0,
                "total_nodes": N,
                "node_radius": node_radius,
                "compute_time_ms": 0.0,
            }

        pos = layout_pd[["x", "y"]].values.astype(np.float64)

        if has_mass:
            radii = np.maximum(5.0, layout_pd["mass"].values / 2.0).astype(np.float64)
        else:
            radii = np.full(N, node_radius)

        if sample_nodes is not None and N > sample_nodes:
            rng = np.random.default_rng(seed)
            indices = rng.choice(N, size=sample_nodes, replace=False)
            sampled_pos = pos[indices]
            sampled_rad = radii[indices]
            sampled_N = sample_nodes
            global_idx = indices
        else:
            sampled_pos = pos
            sampled_rad = radii
            sampled_N = N
            global_idx = np.arange(N)

        tree = cKDTree(pos)
        occluded = 0

        for local_i in range(sampled_N):
            r = (sampled_rad[local_i] + radii[int(global_idx[local_i])]) * 2
            neighbours = tree.query_ball_point(sampled_pos[local_i], r=r)
            own_global = int(global_idx[local_i])
            if any(n != own_global for n in neighbours):
                occluded += 1

        score = 1.0 - (occluded / sampled_N)

        return {
            "score": round(score, 4),
            "occluded_nodes": occluded,
            "total_nodes": sampled_N,
            "node_radius": node_radius,
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def metric_edge_crossing_angle(
        self,
        layout_cudf: cudf.DataFrame,
        edges_cudf: cudf.DataFrame,
        sample_size: int = 50_000,
        ideal_angle: float = 70.0,
        seed: int = 42,
    ) -> dict:
        positions, edges_arr, _ = self._build_positions_and_edges(
            layout_cudf, edges_cudf
        )
        t0 = time.time()
        rng = np.random.default_rng(seed)
        E = len(edges_arr)
        if E < 2:
            return {
                "score": 1.0,
                "crossings_found": 0,
                "edges_checked": 0,
                "compute_time_ms": 0.0,
            }

        if sample_size < E * (E - 1) // 2:
            i_idx = rng.integers(0, E, size=sample_size)
            j_idx = rng.integers(0, E, size=sample_size)
            mask = i_idx != j_idx
            pairs = list(zip(i_idx[mask].tolist(), j_idx[mask].tolist()))
        else:
            pairs = [(i, j) for i in range(E) for j in range(i + 1, E)]

        crossing_scores = []
        crossings_found = 0
        for i, j in pairs:
            s1, t1 = edges_arr[i]
            s2, t2 = edges_arr[j]
            if s1 == s2 or s1 == t2 or t1 == s2 or t1 == t2:
                continue
            p1, p2 = positions[s1], positions[t1]
            p3, p4 = positions[s2], positions[t2]
            if self._seg_intersect(p1, p2, p3, p4) is not None:
                crossings_found += 1
                theta = self._acute_angle(p2 - p1, p4 - p3)
                if theta is not None:
                    crossing_scores.append(
                        max(0.0, 1.0 - abs(theta - ideal_angle) / ideal_angle)
                    )

        global_score = float(np.mean(crossing_scores)) if crossing_scores else 1.0
        return {
            "score": round(global_score, 4),
            "crossings_found": crossings_found,
            "edges_checked": len(pairs),
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def metric_angular_resolution(
        self,
        layout_cudf: cudf.DataFrame,
        edges_cudf: cudf.DataFrame,
    ) -> dict:
        positions, edges_arr, _ = self._build_positions_and_edges(
            layout_cudf, edges_cudf
        )
        t0 = time.time()
        N = len(positions)
        neighbors = [[] for _ in range(N)]
        for s, t in edges_arr:
            if 0 <= s < N and 0 <= t < N:
                neighbors[s].append(t)
                neighbors[t].append(s)

        node_scores = []
        for node_idx in range(N):
            nbrs = neighbors[node_idx]
            if len(nbrs) < 2:
                continue
            origin = positions[node_idx]
            angles = []
            for nbr in nbrs:
                diff = positions[nbr] - origin
                if np.linalg.norm(diff) >= 1e-10:
                    angles.append(math.atan2(diff[1], diff[0]))
            if len(angles) < 2:
                continue
            angles.sort()
            diffs = [
                angles[(k + 1) % len(angles)] - angles[k] for k in range(len(angles))
            ]
            diffs[-1] = (2 * math.pi + angles[0]) - angles[-1]
            min_angle = min(abs(d) for d in diffs)
            ideal = 2 * math.pi / len(nbrs)
            node_scores.append(min(1.0, min_angle / ideal))

        global_score = float(np.mean(node_scores)) if node_scores else 1.0
        return {
            "score": round(global_score, 4),
            "nodes_evaluated": len(node_scores),
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def metric_edge_length_uniformity(
        self,
        layout_cudf: cudf.DataFrame,
        edges_cudf: cudf.DataFrame,
    ) -> dict:
        positions, edges_arr, _ = self._build_positions_and_edges(
            layout_cudf, edges_cudf
        )
        t0 = time.time()
        if len(edges_arr) == 0:
            return {
                "score": 1.0,
                "mean_edge_length": 0.0,
                "std_edge_length": 0.0,
                "coefficient_of_variation": 0.0,
                "compute_time_ms": 0.0,
            }

        lengths = np.linalg.norm(
            positions[edges_arr[:, 0]] - positions[edges_arr[:, 1]], axis=1
        )
        mean_len = float(np.mean(lengths))
        std_len = float(np.std(lengths))
        cv = std_len / mean_len if mean_len > 0 else 0.0
        return {
            "score": round(float(np.exp(-cv)), 4),
            "mean_edge_length": round(mean_len, 4),
            "std_edge_length": round(std_len, 4),
            "coefficient_of_variation": round(cv, 4),
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def _degree_centrality_phase_split(self, phase_count):
        edges_pd = self.edges_df[["source_id", "target_id"]].to_pandas()

        degree = (
            pd.concat([edges_pd["source_id"], edges_pd["target_id"]])
            .value_counts()
            .rename("degree")
            .reset_index()
            .rename(columns={"index": "node_id"})
        )

        all_node_ids = self.nodes_df["node_id"].to_pandas()

        node_degrees = (
            all_node_ids.to_frame()
            .merge(degree, on="node_id", how="left")
            .fillna({"degree": 0})
            .sort_values("degree", ascending=False)
        )

        ordered_ids = node_degrees["node_id"].tolist()

        chunks = np.array_split(ordered_ids, phase_count)
        phases = [set(chunk.tolist()) for chunk in chunks]

        adjacency = {}
        for row in edges_pd.itertuples(index=False):
            adjacency.setdefault(row.source_id, []).append(row.target_id)
            adjacency.setdefault(row.target_id, []).append(row.source_id)

        phases = self._refine_phases(phases, adjacency)

        for i, phase in enumerate(phases):
            if not phase:
                print(f"Phase {i + 1}: 0 nodes (empty)")
                continue
            hi = node_degrees[node_degrees["node_id"].isin(phase)]["degree"]
            print(
                f"Phase {i + 1}: {len(phase)} nodes  "
                f"(degree range {int(hi.min())}–{int(hi.max())}, "
                f"mean {hi.mean():.1f})"
            )
        return phases

    def _refine_phases(self, phases, adjacency, max_iterations=10):
        refinement_mode = self._get_refinement_mode()
        if refinement_mode == "none":
            return phases

        node_to_phase = {}
        for i, phase in enumerate(phases):
            for node in phase:
                node_to_phase[node] = i

        total_nodes = sum(len(p) for p in phases)
        phase_cap = (
            int(total_nodes * self.spec.phase_cap)
            if self.spec.phase_cap
            else total_nodes
        )

        for iteration in range(max_iterations):
            swaps = 0

            if refinement_mode == "promote":
                for node, current_phase in list(node_to_phase.items()):
                    phase_connections = {}
                    for neighbor in adjacency.get(node, []):
                        p = node_to_phase.get(neighbor, current_phase)
                        phase_connections[p] = phase_connections.get(p, 0) + 1

                    if not phase_connections:
                        continue

                    best_phase = max(phase_connections, key=phase_connections.get)
                    if (
                        best_phase < current_phase
                        and len(phases[best_phase]) < phase_cap
                    ):
                        phases[current_phase].discard(node)
                        phases[best_phase].add(node)
                        node_to_phase[node] = best_phase
                        swaps += 1

            elif refinement_mode == "bidirectional":
                pending_swaps = []

                for node, current_phase in list(node_to_phase.items()):
                    phase_connections = {}
                    for neighbor in adjacency.get(node, []):
                        p = node_to_phase.get(neighbor, current_phase)
                        phase_connections[p] = phase_connections.get(p, 0) + 1

                    if not phase_connections:
                        continue

                    best_phase = max(phase_connections, key=phase_connections.get)
                    if best_phase == current_phase:
                        continue

                    if len(phases[best_phase]) < phase_cap:
                        pending_swaps.append((node, current_phase, best_phase, None))
                    else:
                        best_swap_candidate = None
                        best_swap_gain = 0
                        for candidate in list(phases[best_phase]):
                            candidate_connections = {}
                            for neighbor in adjacency.get(candidate, []):
                                p = node_to_phase.get(
                                    neighbor, node_to_phase[candidate]
                                )
                                candidate_connections[p] = (
                                    candidate_connections.get(p, 0) + 1
                                )
                            gain = candidate_connections.get(
                                current_phase, 0
                            ) - candidate_connections.get(best_phase, 0)
                            if gain > best_swap_gain:
                                best_swap_gain = gain
                                best_swap_candidate = candidate

                        if best_swap_candidate is not None:
                            pending_swaps.append(
                                (node, current_phase, best_phase, best_swap_candidate)
                            )

                swapped_nodes = set()
                for node, from_phase, to_phase, candidate in pending_swaps:
                    if node in swapped_nodes or (
                        candidate and candidate in swapped_nodes
                    ):
                        continue
                    phases[from_phase].discard(node)
                    phases[to_phase].add(node)
                    node_to_phase[node] = to_phase
                    swapped_nodes.add(node)
                    if candidate is not None:
                        phases[to_phase].discard(candidate)
                        phases[from_phase].add(candidate)
                        node_to_phase[candidate] = from_phase
                        swapped_nodes.add(candidate)
                    swaps += 1

            print(f"Refinement iteration {iteration + 1}: {swaps} swaps")
            if swaps == 0:
                break

        return phases

    def _build_nxcg_graph(self):
        edges_pd = self.edges_df[["source_id", "target_id"]].to_pandas()
        G_nx = nx.from_pandas_edgelist(
            edges_pd, source="source_id", target="target_id", create_using=nx.Graph()
        )
        all_nodes = self.nodes_df["node_id"].to_pandas().tolist()
        G_nx.add_nodes_from(all_nodes)
        return nxcg.from_networkx(G_nx)

    def _pagerank_phase_split(self, phase_count):
        G = self._build_nxcg_graph()
        scores = nx.pagerank(G)

        all_node_ids = self.nodes_df["node_id"].to_pandas().tolist()
        node_scores = pd.DataFrame(
            [{"node_id": nid, "score": scores.get(nid, 0.0)} for nid in all_node_ids]
        ).sort_values("score", ascending=False)

        ordered_ids = node_scores["node_id"].tolist()
        chunks = np.array_split(ordered_ids, phase_count)
        phases = [set(chunk.tolist()) for chunk in chunks]

        edges_pd = self.edges_df[["source_id", "target_id"]].to_pandas()
        adjacency = {}
        for row in edges_pd.itertuples(index=False):
            adjacency.setdefault(row.source_id, []).append(row.target_id)
            adjacency.setdefault(row.target_id, []).append(row.source_id)

        phases = self._refine_phases(phases, adjacency)

        for i, phase in enumerate(phases):
            if not phase:
                print(f"Phase {i + 1}: 0 nodes (empty)")
                continue
            hi = node_scores[node_scores["node_id"].isin(phase)]["score"]
            print(
                f"Phase {i + 1}: {len(phase)} nodes  "
                f"(pagerank range {hi.min():.6f}–{hi.max():.6f}, "
                f"mean {hi.mean():.6f})"
            )
        return phases

    def _eigenvector_centrality_phase_split(self, phase_count):
        G = self._build_nxcg_graph()
        try:
            scores = nx.eigenvector_centrality(G, max_iter=1000)
        except nx.PowerIterationFailedConvergence:
            print(
                "Warning: eigenvector centrality failed to converge, falling back to PageRank"
            )
            return self._pagerank_phase_split(phase_count)

        all_node_ids = self.nodes_df["node_id"].to_pandas().tolist()
        node_scores = pd.DataFrame(
            [{"node_id": nid, "score": scores.get(nid, 0.0)} for nid in all_node_ids]
        ).sort_values("score", ascending=False)

        ordered_ids = node_scores["node_id"].tolist()
        chunks = np.array_split(ordered_ids, phase_count)
        phases = [set(chunk.tolist()) for chunk in chunks]

        edges_pd = self.edges_df[["source_id", "target_id"]].to_pandas()
        adjacency = {}
        for row in edges_pd.itertuples(index=False):
            adjacency.setdefault(row.source_id, []).append(row.target_id)
            adjacency.setdefault(row.target_id, []).append(row.source_id)

        phases = self._refine_phases(phases, adjacency)

        for i, phase in enumerate(phases):
            if not phase:
                print(f"Phase {i + 1}: 0 nodes (empty)")
                continue
            hi = node_scores[node_scores["node_id"].isin(phase)]["score"]
            print(
                f"Phase {i + 1}: {len(phase)} nodes  "
                f"(eigenvector range {hi.min():.6f}–{hi.max():.6f}, "
                f"mean {hi.mean():.6f})"
            )
        return phases

    def _pca_priority_phase_split(
        self,
        phase_count,
        metrics: list[str] | None = None,
        domain_df: pd.DataFrame | None = None,
        domain_cols: list[str] | None = None,
        domain_weights: list[float] | None = None,
    ):
        from sklearn.decomposition import PCA

        t0 = time.time()

        def elapsed():
            return f"{(time.time() - t0)*1000:.0f}ms"

        print(f"[PCA] Starting PCA priority split (phase_count={phase_count})")

        if metrics is None:
            metrics = ["degree_centrality", "pagerank", "eigenvector_centrality"]

        use_domain = domain_df is not None
        if use_domain:
            if domain_cols is None or domain_weights is None:
                raise ValueError(
                    "domain_cols and domain_weights must both be specified when domain_df is provided"
                )
            if len(domain_cols) != len(domain_weights):
                raise ValueError(
                    f"domain_cols ({len(domain_cols)}) and domain_weights ({len(domain_weights)}) must be the same length"
                )
            if any(w < 0 for w in domain_weights):
                raise ValueError("All domain_weights must be >= 0")
            total_domain_weight = sum(domain_weights)
            if total_domain_weight >= 1.0:
                raise ValueError(
                    f"Sum of domain_weights ({total_domain_weight:.2f}) must be < 1.0 to leave room for graph metrics"
                )
            if "node_id" not in domain_df.columns:
                raise ValueError("domain_df must have a 'node_id' column")
            for col in domain_cols:
                if col not in domain_df.columns:
                    raise ValueError(f"domain_df has no column '{col}'")
            graph_total_weight = 1.0 - total_domain_weight
            graph_metric_weight = graph_total_weight / len(metrics)
            print(
                f"[PCA] Domain features={domain_cols} weights={domain_weights} total={total_domain_weight:.2f} | "
                f"graph total={graph_total_weight:.2f} (each metric={graph_metric_weight:.3f})"
            )

        print(f"[PCA] Metrics requested: {metrics}")

        all_node_ids = self.nodes_df["node_id"].to_pandas().tolist()
        n = len(all_node_ids)
        score_df = pd.DataFrame({"node_id": all_node_ids})
        edges_pd = self.edges_df[["source_id", "target_id"]].to_pandas()
        print(f"[PCA] Nodes={n:,} | Edges={len(edges_pd):,} | {elapsed()}")

        if use_domain:
            print(f"[PCA] Merging domain features {domain_cols}... | {elapsed()}")
            score_df = score_df.merge(
                domain_df[["node_id"] + domain_cols], on="node_id", how="left"
            )
            for col in domain_cols:
                missing = score_df[col].isna().sum()
                if missing > 0:
                    print(
                        f"[PCA] WARNING: {missing:,} nodes missing '{col}', filling with 0"
                    )
                score_df[col] = score_df[col].fillna(0.0)
                print(
                    f"[PCA] '{col}' range=[{score_df[col].min():.4f}, {score_df[col].max():.4f}]"
                )
            print(f"[PCA] Domain merge done | {elapsed()}")

        if "degree_centrality" in metrics:
            print(f"[PCA] Computing degree centrality... | {elapsed()}")
            degree = (
                pd.concat([edges_pd["source_id"], edges_pd["target_id"]])
                .value_counts()
                .rename("degree_centrality")
                .reset_index()
                .rename(columns={"index": "node_id"})
            )
            score_df = score_df.merge(degree, on="node_id", how="left").fillna(
                {"degree_centrality": 0}
            )
            print(
                f"[PCA] Degree centrality done. range=[{score_df['degree_centrality'].min():.4f}, "
                f"{score_df['degree_centrality'].max():.4f}] | {elapsed()}"
            )

        if "pagerank" in metrics or "eigenvector_centrality" in metrics:
            print(f"[PCA] Building nxcg graph... | {elapsed()}")
            G = self._build_nxcg_graph()
            print(f"[PCA] nxcg graph built | {elapsed()}")

            if "pagerank" in metrics:
                print(f"[PCA] Computing PageRank (GPU)... | {elapsed()}")
                pr = nx.pagerank(G)
                score_df["pagerank"] = score_df["node_id"].map(pr).fillna(0.0)
                print(
                    f"[PCA] PageRank done. range=[{score_df['pagerank'].min():.6f}, "
                    f"{score_df['pagerank'].max():.6f}] | {elapsed()}"
                )

            if "eigenvector_centrality" in metrics:
                print(
                    f"[PCA] Computing eigenvector centrality (max_iter=1000)... | {elapsed()}"
                )
                try:
                    ec = nx.eigenvector_centrality(G, max_iter=1000)
                except nx.PowerIterationFailedConvergence:
                    print(
                        f"[PCA] WARNING: eigenvector centrality failed to converge, skipping | {elapsed()}"
                    )
                    metrics = [m for m in metrics if m != "eigenvector_centrality"]
                else:
                    score_df["eigenvector_centrality"] = (
                        score_df["node_id"].map(ec).fillna(0.0)
                    )
                    print(
                        f"[PCA] Eigenvector centrality done. range=[{score_df['eigenvector_centrality'].min():.6f}, "
                        f"{score_df['eigenvector_centrality'].max():.6f}] | {elapsed()}"
                    )

        if len(metrics) == 0:
            raise ValueError("No metrics available for PCA phase split")

        all_features = metrics + (domain_cols if use_domain else [])
        print(f"[PCA] Active features: {all_features} | {elapsed()}")

        print(f"[PCA] Ranking and normalizing all features... | {elapsed()}")
        for f in all_features:
            score_df[f"rank_{f}"] = score_df[f].rank(ascending=False, method="average")
            score_df[f"norm_{f}"] = score_df[f"rank_{f}"] / n
            print(
                f"[PCA]   norm_{f}: range=[{score_df[f'norm_{f}'].min():.4f}, {score_df[f'norm_{f}'].max():.4f}]"
            )

        if len(all_features) == 1:
            print(f"[PCA] Only 1 feature — sorting directly | {elapsed()}")
            score_df = score_df.sort_values(f"norm_{all_features[0]}", ascending=True)
            ordered_ids = score_df["node_id"].tolist()
        else:
            print(f"[PCA] Stage 1 — PCA on graph metrics {metrics}... | {elapsed()}")
            graph_matrix = score_df[[f"norm_{m}" for m in metrics]].values
            pca = PCA(n_components=1)
            pc1_graph = pca.fit_transform(graph_matrix).flatten()

            explained = pca.explained_variance_ratio_[0]
            loadings = {
                m: round(float(v), 4) for m, v in zip(metrics, pca.components_[0])
            }
            print(f"[PCA] Graph PCA explained variance: {explained:.3f}")
            print(f"[PCA] Graph PCA loadings: {loadings}")
            if explained < 0.6:
                print(
                    f"[PCA] WARNING: low explained variance ({explained:.3f}) — graph metrics may conflict"
                )

            mean_graph_rank = graph_matrix.mean(axis=1)
            corr = np.corrcoef(pc1_graph, mean_graph_rank)[0, 1]
            print(f"[PCA] PC1 vs mean graph rank correlation: {corr:.4f}")
            if corr < 0:
                print(f"[PCA] Flipping PC1 direction")
                pc1_graph = -pc1_graph

            pc1_min, pc1_max = pc1_graph.min(), pc1_graph.max()
            pc1_norm = (pc1_graph - pc1_min) / (pc1_max - pc1_min + 1e-10)
            score_df["pc1_graph"] = pc1_norm
            print(
                f"[PCA] PC1 graph (normalized) range: [{pc1_norm.min():.4f}, {pc1_norm.max():.4f}] | {elapsed()}"
            )

            if use_domain:
                print(
                    f"[PCA] Stage 2 — weighted sum: graph*{graph_total_weight:.2f} + domain features | {elapsed()}"
                )
                composite = pc1_norm * graph_total_weight
                for col, w in zip(domain_cols, domain_weights):
                    composite = composite + score_df[f"norm_{col}"].values * w
                    print(f"[PCA]   + norm_{col} * {w:.2f}")
            else:
                composite = pc1_norm

            score_df["pc1"] = composite
            print(
                f"[PCA] Final composite range: [{composite.min():.4f}, {composite.max():.4f}] | {elapsed()}"
            )
            score_df = score_df.sort_values("pc1", ascending=True)
            ordered_ids = score_df["node_id"].tolist()

        print(f"[PCA] Splitting into {phase_count} phases... | {elapsed()}")
        chunks = np.array_split(ordered_ids, phase_count)
        phases = [set(chunk.tolist()) for chunk in chunks]

        print(
            f"[PCA] Building adjacency for refinement ({len(edges_pd):,} edges)... | {elapsed()}"
        )
        adjacency = {}
        for row in edges_pd.itertuples(index=False):
            adjacency.setdefault(row.source_id, []).append(row.target_id)
            adjacency.setdefault(row.target_id, []).append(row.source_id)
        print(
            f"[PCA] Adjacency built ({len(adjacency):,} nodes with edges) | {elapsed()}"
        )

        print(f"[PCA] Running phase refinement... | {elapsed()}")
        phases = self._refine_phases(phases, adjacency)
        print(f"[PCA] Refinement done | {elapsed()}")

        if (
            hasattr(self.spec, "max_interphase_edges")
            and self.spec.max_interphase_edges
        ):
            score_col = (
                "pc1" if "pc1" in score_df.columns else f"norm_{all_features[0]}"
            )
            phases = self._enforce_interphase_edge_budget(
                phases=phases,
                max_interphase_edges=self.spec.max_interphase_edges,
                score_df=score_df,
                score_col=score_col,
            )

        for i, phase in enumerate(phases):
            if not phase:
                print(f"[PCA] Phase {i + 1}: 0 nodes (empty)")
                continue
            phase_scores = score_df[score_df["node_id"].isin(phase)]
            if "pc1" in score_df.columns:
                pc1_vals = phase_scores["pc1"]
                print(
                    f"[PCA] Phase {i + 1}: {len(phase):,} nodes "
                    f"(composite range {pc1_vals.min():.4f}–{pc1_vals.max():.4f}, "
                    f"mean {pc1_vals.mean():.4f})"
                )
            else:
                vals = phase_scores[f"norm_{all_features[0]}"]
                print(
                    f"[PCA] Phase {i + 1}: {len(phase):,} nodes "
                    f"(norm_{all_features[0]} range {vals.min():.4f}–{vals.max():.4f})"
                )

        print(f"[PCA] Phase split complete | total={elapsed()}")
        self._node_composite_scores = (
            score_df[["node_id", "pc1"]].copy()
            if "pc1" in score_df.columns
            else score_df[["node_id", f"norm_{all_features[0]}"]].rename(
                columns={f"norm_{all_features[0]}": "pc1"}
            )
        )
        return phases

    def _enforce_interphase_edge_budget(
        self,
        phases: list[set],
        max_interphase_edges: int,
        score_df: pd.DataFrame,
        score_col: str = "pc1",
        max_iterations: int = 50,
    ) -> list[set]:
        edges_pd = self.edges_df[["source_id", "target_id"]].to_pandas()

        adj = {}
        for row in edges_pd.itertuples(index=False):
            adj.setdefault(row.source_id, []).append(row.target_id)
            adj.setdefault(row.target_id, []).append(row.source_id)

        node_to_phase = {}
        for i, phase in enumerate(phases):
            for node in phase:
                node_to_phase[node] = i

        score_lookup = (
            dict(zip(score_df["node_id"], score_df[score_col]))
            if score_col in score_df.columns
            else {}
        )

        def count_interphase_edges(phase_index):
            count = 0
            for node in phases[phase_index]:
                for nb in adj.get(node, []):
                    if node_to_phase.get(nb) != phase_index:
                        count += 1
            return count

        def node_interphase_contribution(node, phase_index):
            return sum(
                1 for nb in adj.get(node, []) if node_to_phase.get(nb) != phase_index
            )

        def node_interphase_contribution_if_moved(node, target_phase):
            return sum(
                1 for nb in adj.get(node, []) if node_to_phase.get(nb) != target_phase
            )

        n_phases = len(phases)
        print(
            f"[Budget] Enforcing max_interphase_edges={max_interphase_edges} per phase"
        )

        for iteration in range(max_iterations):
            interphase_counts = [count_interphase_edges(i) for i in range(n_phases)]
            print(
                f"[Budget] Iteration {iteration + 1}: inter-phase edges per phase = {interphase_counts}"
            )

            over_budget = [
                (i, c)
                for i, c in enumerate(interphase_counts)
                if c > max_interphase_edges
            ]
            if not over_budget:
                print(
                    f"[Budget] All phases within budget after {iteration + 1} iterations"
                )
                break

            moved_nodes = set()
            total_moves = 0

            over_budget.sort(key=lambda x: -x[1])
            for phase_idx, _ in over_budget:
                candidates = []
                for node in list(phases[phase_idx]):
                    if node in moved_nodes:
                        continue
                    current = node_interphase_contribution(node, phase_idx)
                    best_gain = 0
                    best_target = None
                    for target in range(n_phases):
                        if target == phase_idx:
                            continue
                        if abs(target - phase_idx) > 1:
                            continue
                        new = node_interphase_contribution_if_moved(node, target)
                        gain = current - new
                        if gain > best_gain:
                            best_gain = gain
                            best_target = target
                    if best_gain > 0 and best_target is not None:
                        candidates.append((best_gain, node, best_target))

                candidates.sort(key=lambda x: -x[0])
                for gain, node, target in candidates:
                    if node in moved_nodes:
                        continue
                    phases[phase_idx].discard(node)
                    phases[target].add(node)
                    node_to_phase[node] = target
                    moved_nodes.add(node)
                    total_moves += 1

            print(f"[Budget] Iteration {iteration + 1}: moved {total_moves} nodes")

            if total_moves == 0:
                print(
                    f"[Budget] No improving moves found — stopping at iteration {iteration + 1}"
                )
                break
        else:
            final_counts = [count_interphase_edges(i) for i in range(n_phases)]
            print(
                f"[Budget] WARNING: hit max_iterations={max_iterations}, "
                f"final inter-phase edges = {final_counts}"
            )

        return phases

    def _phase_split(self, phase_count):
        if self.spec.priority_mode.startswith("degree_centrality"):
            return self._degree_centrality_phase_split(phase_count)
        elif self.spec.priority_mode == "pagerank":
            return self._pagerank_phase_split(phase_count)
        elif self.spec.priority_mode == "eigenvector_centrality":
            return self._eigenvector_centrality_phase_split(phase_count)
        elif self.spec.priority_mode == "pca":
            return self._pca_priority_phase_split(phase_count)
        elif self.spec.priority_mode.startswith("pca:"):
            # e.g. "pca:degree_centrality,pagerank"
            chosen = self.spec.priority_mode.split(":", 1)[1].split(",")
            return self._pca_priority_phase_split(phase_count, metrics=chosen)
        else:
            return self._random_phase_split(phase_count)

    def _get_refinement_mode(self):
        if self.spec.priority_mode in (
            "degree_centrality",
            "pagerank",
            "eigenvector_centrality",
            "pca",
        ) or self.spec.priority_mode.startswith("pca:"):
            return "none"
        elif self.spec.priority_mode in ("degree_centrality_promote",):
            return "promote"
        elif self.spec.priority_mode in ("degree_centrality_bidirectional",):
            return "bidirectional"
        return "none"

    def _make_vertex_mass(
        self, node_ids_sorted: list, score_lookup: dict | None
    ) -> cudf.DataFrame | None:
        if score_lookup is None:
            return None

        raw = np.array(
            [score_lookup.get(int(nid), 0.5) for nid in node_ids_sorted],
            dtype=np.float32,
        )

        priority = 1.0 - raw
        min_mass = self.spec.mass_min
        max_mass = self.spec.mass_max
        mass = min_mass + priority * (max_mass - min_mass)

        return cudf.DataFrame(
            {
                "vertex": list(range(len(node_ids_sorted))),
                "mass": mass.tolist(),
            }
        )

    @staticmethod
    def _append_metrics_to_json(result: dict, path: str):
        p = Path(path)
        with open(p, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                content = f.read()
                existing = json.loads(content) if content.strip() else []
                existing.append(result)
                f.seek(0)
                f.truncate()
                json.dump(existing, f, indent=2)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def save_metrics(self, result: dict, output_path: str):
        self._append_metrics_to_json(result, output_path)
        print(f"  Saved to {output_path}")

    def to_arrow(self, layout):
        return layout.to_arrow()

    def get_arrow_stream(self, table: pa.Table):
        sink = io.BytesIO()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        return sink.getvalue()
