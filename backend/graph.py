import cudf
import cugraph as cg
import numpy as np
import pandas as pd
import pyarrow as pa
from spec import LayoutSpec


class Graph:
    """
    Stores node/edge graph data
    """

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
        """Split nodes by random priority into high/low batches"""
        all_node_ids = self.nodes_df["node_id"].to_pandas().tolist()
        np.random.seed(42)
        priorities = np.random.random(len(all_node_ids))

        threshold = np.median(priorities)
        high_priority_mask = priorities >= threshold

        high_priority = set(np.array(all_node_ids)[high_priority_mask])
        low_priority = set(np.array(all_node_ids)[~high_priority_mask])
        print(f"High Priority: {len(high_priority)} nodes")  # Should be 50/50
        print(f"Low Priority: {len(low_priority)} nodes")

        return high_priority, low_priority

    def _layout_subgraph(self, node_ids, edges_df, phase_name, iterations=None):
        """
        Layout a single subgraph independently
        """
        if iterations is None:
            iterations = self.spec.max_iter

        node_ids_cudf = cudf.Series(list(node_ids))

        # Get only edges where BOTH endpoints are in this subgraph (otherwise we would need to utilize "ghost" nodes)
        subgraph_edges = edges_df[
            edges_df["source_id"].isin(node_ids_cudf)
            & edges_df["target_id"].isin(node_ids_cudf)
        ]

        print(f"{phase_name}: {len(node_ids)} nodes, {len(subgraph_edges)} edges")

        if len(subgraph_edges) == 0:
            print(f"{phase_name}: No edges, placing nodes randomly")
            layout_pd = pd.DataFrame(
                {
                    "node_id": list(node_ids),
                    "x": np.random.randn(len(node_ids)) * 100,
                    "y": np.random.randn(len(node_ids)) * 100,
                }
            )
            return layout_pd

        G = cg.Graph()
        G.from_cudf_edgelist(
            subgraph_edges, source="source_id", destination="target_id", renumber=True
        )
        layout = cg.force_atlas2(
            G,
            max_iter=iterations,
            scaling_ratio=self.spec.scaling_ratio,
            gravity=self.spec.gravity,
        )

        layout = layout.rename(columns={"vertex": "node_id"})
        layout_pd = layout.to_pandas()
        connected_node_ids = set()
        subgraph_edges_pd = subgraph_edges.to_pandas()
        for _, row in subgraph_edges_pd.iterrows():
            connected_node_ids.add(row["source_id"])
            connected_node_ids.add(row["target_id"])

        nodes_in_edges = sorted(list(connected_node_ids))
        id_map = {i: node_id for i, node_id in enumerate(nodes_in_edges)}
        layout_pd["node_id"] = layout_pd["node_id"].map(id_map)

        isolated_nodes = (
            node_ids - connected_node_ids
        )  # If we don't include isolated nodes, node count will drop severely
        if len(isolated_nodes) > 0:
            print(
                f"{phase_name}: {len(isolated_nodes)} isolated nodes, placing randomly"
            )
            if len(layout_pd) > 0:
                x_center = layout_pd["x"].mean()
                y_center = layout_pd["y"].mean()
                x_range = layout_pd["x"].max() - layout_pd["x"].min()
                y_range = layout_pd["y"].max() - layout_pd["y"].min()
                scale = max(x_range, y_range, 100)
            else:
                x_center, y_center, scale = 0, 0, 100
            isolated_layout = pd.DataFrame(
                # Cugraph gets funky when our nodes don't have edges
                # As force directed layouts use edges as a spring
                # So for now we'll give our isolated nodes a random pos
                {
                    "node_id": list(isolated_nodes),
                    "x": x_center + np.random.randn(len(isolated_nodes)) * scale * 0.5,
                    "y": y_center + np.random.randn(len(isolated_nodes)) * scale * 0.5,
                }
            )

            layout_pd = pd.concat([layout_pd, isolated_layout], ignore_index=True)

        print(f"{phase_name} complete: {len(layout_pd)} nodes positioned")
        return layout_pd

    def _merge_subgraph_layouts(self, layout1, layout2):
        """
        Merge two independently computed subgraph layouts
        Strategy: Place layout2 adjacent to layout1 based on cross-batch edge density
        """
        print(f"\n=== Merging Subgraph Layouts ===")

        nodes1 = set(layout1["node_id"].values)
        nodes2 = set(layout2["node_id"].values)
        nodes1_cudf = cudf.Series(list(nodes1))
        nodes2_cudf = cudf.Series(list(nodes2))

        cross_edges = self.edges_df[
            (
                self.edges_df["source_id"].isin(nodes1_cudf)
                & self.edges_df["target_id"].isin(nodes2_cudf)
            )
            | (
                self.edges_df["source_id"].isin(nodes2_cudf)
                & self.edges_df["target_id"].isin(nodes1_cudf)
            )
        ].to_pandas()

        print(f"Cross-batch edges: {len(cross_edges)}")

        # Calculate optimal translation for layout2 based on cross-batch edges
        # Minimize average edge length between subgraphs
        pos1 = {row["node_id"]: (row["x"], row["y"]) for _, row in layout1.iterrows()}
        pos2 = {row["node_id"]: (row["x"], row["y"]) for _, row in layout2.iterrows()}

        layout2_endpoints = []
        layout1_endpoints = []

        for _, edge in cross_edges.iterrows():
            src = edge["source_id"]
            tgt = edge["target_id"]

            if src in nodes1 and tgt in nodes2:
                layout1_endpoints.append(pos1[src])
                layout2_endpoints.append(pos2[tgt])
            elif src in nodes2 and tgt in nodes1:
                layout1_endpoints.append(pos1[tgt])
                layout2_endpoints.append(pos2[src])

        # Calculate centroids
        centroid1 = np.mean(layout1_endpoints, axis=0)
        centroid2 = np.mean(layout2_endpoints, axis=0)
        translation = (
            centroid1 - centroid2
        )  # translation vector needs to align centroids
        print(f"Aligning {len(cross_edges)} cross-batch edges")
        print(f"Translation: ({translation[0]:.2f}, {translation[1]:.2f})")
        layout2 = layout2.copy()
        layout2["x"] = layout2["x"] + translation[0]
        layout2["y"] = layout2["y"] + translation[1]
        merged = pd.concat([layout1, layout2], ignore_index=True)
        print(f"Merged layout: {len(merged)} total nodes")

        return merged

    def force_layout(self) -> cudf.DataFrame:
        """
        Main layout function for phase 1 data only
        Call force_layout_phase_2() separately for full graph
        """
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
            high_priority, low_priority = (
                self._random_priority_split()
            )  # Split by random priority
            print(f"\nPhase 1: High-Priority Subgraph")
            phase_1_layout = self._layout_subgraph(
                high_priority, self.edges_df, "Phase 1", iterations=self.spec.max_iter
            )
            phase_1_layout["is_primary"] = (
                True  # Set is_primary for ALL nodes in phase 1
            )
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
        """
        Run phase 2 of hierarchical layout (low-priority subgraph + merge)
        Must be called after force_layout() when enable_batching=True
        """
        if not self.spec.enable_batching or self.spec.batching_mode != "hierarchical":
            raise RuntimeError("Phase 2 only available for hierarchical batching")

        print(f"\nPhase 2: Low-Priority Subgraph")
        phase_2_layout = self._layout_subgraph(
            self._low_priority,
            self.edges_df,
            "Phase 2",
            iterations=self.spec.max_iter,  # For now we'll do the same amount of iterations for both phases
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

    def to_arrow(self, layout):
        """Convert layout to Arrow table"""
        arrow_table = layout.to_arrow()
        return arrow_table

    def get_arrow_stream(self, table: pa.Table):
        """Get Arrow IPC stream"""
        import io

        sink = io.BytesIO()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        return sink.getvalue()
