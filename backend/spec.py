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
    priority_mode: str = "random"
    stitch_phase: bool = True
    phase_cap: float = None
    edge_opacity: float = 0.15
    prevent_overlapping: bool = False
    node_radius: float = 10.0
    max_interphase_edges: int = None
    mass_min: float = 1.0
    mass_max: float = 5.0
    mass_score_source: str = "pc1"
