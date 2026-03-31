import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cudf
import cugraph as cg
import cupy as cp
import numpy as np
import pandas as pd
import pyarrow as pa
from spec import LayoutSpec


class Graph:
    def __init__(self, nodes_df, edges_df, spec: LayoutSpec) -> None:
        self.spec = spec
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
                filler = pd.DataFrame({"vertex": missing, "x": 0.0, "y": 0.0})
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
        )
        if pos_list is not None:
            fa2_kwargs["pos_list"] = pos_list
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
        pos_list = cudf.from_pandas(
            prev_merged[["node_id", "x", "y"]]
            .rename(columns={"node_id": "vertex"})
            .reset_index(drop=True)
        )
        return pos_list, anchor_ids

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
            self._phases = self._random_phase_split(phase_count)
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
            self._phases = self._random_phase_split(self.spec.phase_count)
        self._completed_layouts = [None] * self.spec.phase_count

        streams = [
            cp.cuda.Stream(non_blocking=True) for _ in range(self.spec.phase_count)
        ]

        def run_phase(phase_index):
            t_start = time.time()
            node_ids = self._phases[phase_index]
            phase_name = f"Phase {phase_index + 1}"

            with streams[phase_index]:
                t_fa2_start = time.time()
                layout = self._layout_subgraph(
                    node_ids, self.edges_df, phase_name, iterations=self.spec.max_iter
                )
                t_fa2 = (time.time() - t_fa2_start) * 1000
                streams[phase_index].synchronize()

            layout["is_primary"] = True
            self._completed_layouts[phase_index] = layout

            t_total = (time.time() - t_start) * 1000
            print(
                f"[Thread Phase {phase_index+1}] fa2={t_fa2:.0f}ms  total={t_total:.0f}ms"
            )

            if phase_ready_callback:
                phase_ready_callback(phase_index)
            return layout

        t_launch = time.time()
        with ThreadPoolExecutor(max_workers=self.spec.phase_count) as executor:
            futures = [
                executor.submit(run_phase, i) for i in range(self.spec.phase_count)
            ]
            for f in futures:
                f.result()
        print(f"[Parallel] all threads joined: {(time.time() - t_launch)*1000:.0f}ms")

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

        phase_layout = self._layout_subgraph(
            node_ids,
            self.edges_df,
            phase_name,
            iterations=self.spec.max_iter,
            pos_list=pos_list,
            anchor_ids=anchor_ids,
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

    @staticmethod
    def _append_metrics_to_json(result: dict, path: str):
        p = Path(path)
        existing = []
        if p.exists():
            try:
                with open(p) as f:
                    existing = json.load(f)
            except json.JSONDecodeError:
                existing = []
        existing.append(result)
        with open(p, "w") as f:
            json.dump(existing, f, indent=2)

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
