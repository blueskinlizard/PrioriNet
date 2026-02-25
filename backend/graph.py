import io

import cudf
import cugraph as cg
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

    def _layout_subgraph(self, node_ids, edges_df, phase_name, iterations=None):
        if iterations is None:
            iterations = self.spec.max_iter

        node_ids_cudf = cudf.Series(list(node_ids))

        subgraph_edges = edges_df[
            edges_df["source_id"].isin(node_ids_cudf)
            & edges_df["target_id"].isin(node_ids_cudf)
        ]

        print(f"{phase_name}: {len(node_ids)} nodes, {len(subgraph_edges)} edges")

        if len(subgraph_edges) == 0:
            print(
                f"{phase_name}: No edges, returning isolated nodes with zero positions"
            )
            return pd.DataFrame({"node_id": list(node_ids), "x": 0.0, "y": 0.0})

        G = cg.Graph()
        G.from_cudf_edgelist(
            subgraph_edges,
            source="source_id",
            destination="target_id",
            renumber=True,
            vertices=node_ids_cudf,
        )
        layout = cg.force_atlas2(
            G,
            max_iter=iterations,
            scaling_ratio=self.spec.scaling_ratio,
            gravity=self.spec.gravity,
        )

        layout = layout.rename(columns={"vertex": "node_id"})
        layout_pd = layout.to_pandas()

        nodes_in_order = sorted(list(node_ids))
        id_map = {i: node_id for i, node_id in enumerate(nodes_in_order)}
        layout_pd["node_id"] = layout_pd["node_id"].map(id_map)

        print(f"{phase_name} complete: {len(layout_pd)} nodes positioned")
        return layout_pd

    def _merge_subgraph_layouts(self, layout1, layout2):
        merged = pd.concat([layout1, layout2], ignore_index=True)
        print(f"Merged layout: {len(merged)} total nodes")
        return merged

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
            high_priority, low_priority = self._random_priority_split()
            print(f"\nPhase 1: High-Priority Subgraph")
            phase_1_layout = self._layout_subgraph(
                high_priority, self.edges_df, "Phase 1", iterations=self.spec.max_iter
            )
            phase_1_layout["is_primary"] = True
            phase_1_cudf = cudf.from_pandas(phase_1_layout)
            nodes_with_positions = self.nodes_df.merge(
                phase_1_cudf, on="node_id", how="inner"
            )
            self._high_priority = high_priority
            self._low_priority = low_priority
            self._phase_1_layout = phase_1_layout

            print("Phase 1 ready for rendering\n")
            return nodes_with_positions

        else:
            raise ValueError(f"Unknown batching_mode: {self.spec.batching_mode}")

    def force_layout_phase_2(self) -> cudf.DataFrame:
        if not self.spec.enable_batching or self.spec.batching_mode != "hierarchical":
            raise RuntimeError("Phase 2 only available for hierarchical batching")

        print(f"\nPhase 2: Low-Priority Subgraph")
        phase_2_layout = self._layout_subgraph(
            self._low_priority,
            self.edges_df,
            "Phase 2",
            iterations=self.spec.max_iter,
        )
        merged_layout = self._merge_subgraph_layouts(
            self._phase_1_layout, phase_2_layout
        )
        merged_layout["is_primary"] = True
        merged_cudf = cudf.from_pandas(merged_layout)
        nodes_with_positions = self.nodes_df.merge(
            merged_cudf, on="node_id", how="inner"
        )

        print("Phase 2 ready for rendering\n")
        return nodes_with_positions

    def get_phase_1_edges(self):
        node_ids = cudf.Series(list(self._high_priority))
        return self.edges_df[
            self.edges_df["source_id"].isin(node_ids)
            & self.edges_df["target_id"].isin(node_ids)
        ]

    @staticmethod
    def compute_overlap_similarity(edges_df):
        G = cg.Graph()
        G.from_cudf_edgelist(
            edges_df,
            source="source_id",
            destination="target_id",
        )
        return cg.overlap(G)

    def to_arrow(self, layout):
        arrow_table = layout.to_arrow()
        return arrow_table

    def get_arrow_stream(self, table: pa.Table):

        sink = io.BytesIO()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        return sink.getvalue()
