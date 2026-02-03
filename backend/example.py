import io
import json
import time

import pandas as pd
from spec import LayoutSpec

from graph import Graph

nodes = pd.read_csv("../data/dataset_2/dataset_nodes.csv")
edges = pd.read_csv("../data/dataset_2/dataset_edges.csv")
print(nodes.head())
print(edges.head())

graph_spec = LayoutSpec(max_iter=1000, max_edges=50000)
graph = Graph(nodes, edges, graph_spec)

# Time the layout computation
start_layout = time.time()
graph.force_layout()
layout_time = (time.time() - start_layout) * 1000  # Convert to ms

print(f"cuGraph Layout Computation: {layout_time:.2f}ms")

with open("../benchmark/public/graph-ready.json", "w") as f:
    json.dump({"status": "ready", "backend_layout_time": layout_time}, f)
print("Graph ready signal written!")
