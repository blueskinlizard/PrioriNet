from dataclasses import dataclass


@dataclass
class LayoutSpec:
    max_edges: int = None
    phase_count: int = 2
    max_iter: int = 500
    scaling_ratio: float = 2.0
    gravity: float = 1.0
    enable_batching: bool = False
    batching_mode: str = "hierarchical"
    phase_mode: str = "independent"
