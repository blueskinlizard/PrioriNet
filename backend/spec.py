from dataclasses import dataclass


@dataclass
class LayoutSpec:
    max_iter: int
    max_edges: int
    algorithm: str = "force_atlas2"
    gravity: int = 1.0
    scaling_ratio: int = 2.0
