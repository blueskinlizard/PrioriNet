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
    refinement_mode: str = "none"
    anchor_mode: str = "free"
    overlap_prelim_split: bool = False
    fragment_gravity_boost: float = 1.0
    fragment_threshold: float = 0.35
    iter_allocation: str = "full"
    min_phase_iters: int = 50
    verbose: bool = False
    run_metrics: bool = False
    metric_stress_samples: int = 1000
    metric_stress_max_hops: int = 5
    metric_np_samples: int = 5000
    metric_crossing_samples: int = 2_000_000
    metric_iterations: int = 1
