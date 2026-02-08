import io

import cudf
import cugraph as cg
import pandas as pd
import pyarrow as pa
from spec import LayoutSpec


class Graph:
    """
    Stores node/edge graph data with support for edge limiting
    """

    def __init__(self, nodes_df, edges_df, spec) -> None:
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

    def build_cugraph(self):
        G = cg.Graph()
        G.from_cudf_edgelist(
            self.edges_df,
            source="source_id",
            destination="target_id",
            renumber=False,
            vertices=self.nodes_df["node_id"],
        )
        return G

    def run_forceatlas2(self, G):
        layout = cg.force_atlas2(
            G,
            max_iter=self.spec.max_iter,
            scaling_ratio=self.spec.scaling_ratio,
            gravity=self.spec.gravity,
        )
        layout = layout.rename(columns={"vertex": "node_id"})
        nodes_with_positions = self.nodes_df.merge(layout, on="node_id", how="inner")
        return nodes_with_positions

    def to_arrow(self, layout):
        """Convert layout to Arrow table"""
        arrow_table = layout.to_arrow()
        return arrow_table

    def get_arrow_stream(self, table: pa.Table):
        """Get Arrow IPC stream"""
        sink = io.BytesIO()
        with pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table)
        return sink.getvalue()
