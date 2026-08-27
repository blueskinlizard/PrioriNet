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
    # How previously-laid-out nodes participate in later sequential phases:
    #   "free"     anchors are simulated and move, then their new positions are
    #              discarded (historical behaviour)
    #   "pinned"   anchors are held at their existing coordinates via
    #              vertex_mobility=0; they still exert forces on new nodes
    #   "boundary" only anchors with an edge into the current phase are included
    #              at all; interior anchors are dropped from the simulation
    anchor_mode: str = "free"
    # If True, sequential mode starts phase 1 on a fast degree-ranked split while
    # the full PCA split computes in the background; phases 2+ use the PCA split.
    # This makes phase 1 NOT PCA-ordered, so it changes what is being measured --
    # benchmarks of the PCA method must leave this False.
    overlap_prelim_split: bool = False
    # Splitting a sparse graph by centrality fragments it, and disconnected
    # fragments make FA2's layout expand without bound -- which costs time,
    # because Barnes-Hut work scales with spatial extent. When more than
    # `fragment_threshold` of a phase's vertices have degree <= 1, that phase's
    # gravity is multiplied by `fragment_gravity_boost` to contain the spread.
    #
    # Measured on phase 1 at 500 iterations:
    #   activsg70k   42% low-degree   888ms -> 506ms   (1.75x)
    #   texas        48% low-degree  1080ms -> 758ms   (1.42x)
    #   dataset      30% low-degree   344ms -> 336ms   (no change)
    #
    # OFF by default: raising gravity changes the layout, not just its runtime,
    # so enabling it mid-study makes runs non-comparable with earlier ones. The
    # degree<=1 proxy also over-triggers on cumulative later phases (dataset's
    # phase 3 reads 41% despite gaining nothing), which is harmless for time --
    # measured 759ms -> 736ms -- but still perturbs a layout that did not need
    # it. Turn it on deliberately, for the whole sweep, or not at all.
    fragment_gravity_boost: float = 1.0
    fragment_threshold: float = 0.35
    # How max_iter is distributed across phases:
    #   "full"        every phase runs max_iter (default; each phase is a
    #                 complete layout, so k phases do k times the FA2 work of a
    #                 single run)
    #   "divided"     every phase runs max_iter / phase_count, so the total
    #                 iteration budget matches one full-graph run
    #   "proportional" phase i runs max_iter * (nodes in phase i / total nodes),
    #                 which under Barnes-Hut's O(N log N) is roughly equal total
    #                 *work* rather than equal total iterations
    # A floor of `min_phase_iters` applies to the scaled modes so a small phase
    # still gets enough iterations to be worth rendering.
    iter_allocation: str = "full"
    min_phase_iters: int = 50
    verbose: bool = False
    run_metrics: bool = False
    metric_stress_samples: int = 1000
    metric_stress_max_hops: int = 5
    metric_np_samples: int = 5000
    metric_crossing_samples: int = 2_000_000
    # Number of independent sample draws per sampled metric. Scores are averaged
    # across draws and a std is reported, so sampling error is visible rather
    # than hidden behind a single fixed seed.
    metric_iterations: int = 1
