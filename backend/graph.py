import cudf
import cugraph as cg
import pyarrow as pa
from spec import LayoutSpec


class Graph:
    """
    Stores node/edge graph data with support for edge limiting
    """

    def __init__(self, nodes_df, edges_df, spec) -> None:
        self.spec = spec
        edges_cudf = cudf.from_pandas(edges_df)
        nodes_cudf = cudf.from_pandas(nodes_df)

        if spec.max_edges and spec.max_edges < len(edges_cudf):
            edges_cudf, nodes_cudf = self._limit_edges_with_nodes(
                edges_cudf, nodes_cudf, spec.max_edges
            )

        self.edges_df = edges_cudf
        self.nodes_df = nodes_cudf

    def _limit_edges_with_nodes(self, edges_df, nodes_df, max_edges):
        """
        Limit edges and filter nodes to only those connected by the limited edges (similar to our d3 rendering logic from the vis_examples).
        """
        limited_edges = edges_df.head(max_edges)
        source_ids = limited_edges["source_id"].unique()
        target_ids = limited_edges["target_id"].unique()

        needed_node_ids = cudf.concat([source_ids, target_ids]).unique()
        filtered_nodes = nodes_df[nodes_df["node_id"].isin(needed_node_ids)]

        print(f"Edge limiting: {len(edges_df)} → {len(limited_edges)} edges")
        print(f"Node filtering: {len(nodes_df)} → {len(filtered_nodes)} nodes")

        return limited_edges, filtered_nodes

    def force_layout(self) -> pa.Table:
        G = cg.Graph()
        G.from_cudf_edgelist(
            self.edges_df,
            source="source_id",
            destination="target_id",
            renumber=True,
            vertices=self.nodes_df["node_id"],
        )

        layout = cg.force_atlas2(
            G,
            max_iter=self.spec.max_iter,
            scaling_ratio=self.spec.scaling_ratio,
            gravity=self.spec.gravity,
        )

        layout = layout.rename(columns={"vertex": "node_id"})
        nodes_with_positions = self.nodes_df.merge(layout, on="node_id", how="inner")
        nodes_with_positions_pd = nodes_with_positions.to_pandas()
        nodes_with_positions_pd.to_csv(
            "../benchmark/public/calculated_layout.csv", index=False
        )

        return layout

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
