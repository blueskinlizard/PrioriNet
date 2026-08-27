import fcntl
import json
import math
import multiprocessing as mp
import time

_wall_start: float | None = None


def _ts() -> str:
    if _wall_start is None:
        return ""
    return f"  [T+{time.time() - _wall_start:.1f}s]"
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from multiprocessing import Queue
from pathlib import Path

import cudf
import cugraph as cg
import cupy as cp
import networkx as nx
import numpy as np
import nx_cugraph as nxcg
import pandas as pd
from scipy.spatial import cKDTree
from spec import LayoutSpec

_worker_pool = None
_worker_input_queues = []
_worker_output_queue = None


def _undefined_metric(reason: str, **extra) -> dict:
    """Result for a metric that has no meaningful value on this input.

    Returning 1.0 for a phase with no edges would report a *perfect* score for
    an empty graph, and averaging that across phases silently inflates the
    aggregate. A null score is skipped by consumers instead of counted.

    This is a real case, not a guard against bugs: in parallel phase mode a
    phase only keeps edges with both endpoints inside it, so late phases can
    legitimately end up with zero intra-phase edges.
    """
    return {"score": None, "undefined_reason": reason,
            "compute_time_ms": 0.0, **extra}


def _persistent_worker(input_queue, output_queue):

    while True:
        msg = input_queue.get()
        if msg is None:
            break

        (
            phase_index,
            node_ids_sorted,   # np.int64, sorted; index j == local vertex j
            edges_local,       # np.int32 (E, 2), already relabelled to 0..n-1
            spec_dict,
            mass_arr,          # np.float32 per local vertex, or None
        ) = msg

        from spec import LayoutSpec

        spec = LayoutSpec(**spec_dict)
        n = len(node_ids_sorted)

        # vertex dtype must match the graph's (int32 below), else cugraph
        # silently converts on every call.
        node_mass_df = (
            cudf.DataFrame({
                "vertex": cp.arange(n, dtype=cp.int32),
                "mass": cp.asarray(mass_arr),
            })
            if mass_arr is not None
            else None
        )

        subgraph_edges_cudf = cudf.DataFrame({
            "source_id": cp.asarray(edges_local[:, 0], dtype=cp.int32),
            "target_id": cp.asarray(edges_local[:, 1], dtype=cp.int32),
        })
        local_vertices = cudf.Series(cp.arange(n, dtype=cp.int32))
        G = cg.Graph()
        G.from_cudf_edgelist(
            subgraph_edges_cudf,
            source="source_id",
            destination="target_id",
            renumber=False,
            vertices=local_vertices,
        )
        vertex_radius_df = (
            cudf.DataFrame({
                "vertex": cp.arange(n, dtype=cp.int32),
                "radius": cp.full(n, spec.node_radius, dtype=cp.float32),
            })
            if spec.prevent_overlapping
            else None
        )

        layout = cg.force_atlas2(
            G,
            max_iter=spec.max_iter,
            scaling_ratio=spec.scaling_ratio,
            gravity=spec.gravity,
            prevent_overlapping=spec.prevent_overlapping,
            vertex_radius=vertex_radius_df,
            vertex_mass=node_mass_df,
        )

        cp.cuda.Stream.null.synchronize()

        # Local vertex j maps back to node_ids_sorted[j] -- a gather, not a dict map.
        orig = cp.asarray(node_ids_sorted)
        layout_pd = pd.DataFrame({
            "node_id": cp.asnumpy(orig[layout["vertex"].values]),
            "x": cp.asnumpy(layout["x"].values),
            "y": cp.asnumpy(layout["y"].values),
        })
        layout_pd["is_primary"] = True
        output_queue.put((phase_index, layout_pd))


def init_worker_pool(num_workers):
    global _worker_pool, _worker_input_queues, _worker_output_queue
    ctx = mp.get_context("spawn")
    _worker_output_queue = ctx.Queue()
    _worker_input_queues = [ctx.Queue() for _ in range(num_workers)]
    _worker_pool = [
        ctx.Process(
            target=_persistent_worker,
            args=(_worker_input_queues[i], _worker_output_queue),
            daemon=True,
        )
        for i in range(num_workers)
    ]
    for p in _worker_pool:
        p.start()
    print(f"  Worker pool   | {num_workers} CUDA process{'es' if num_workers > 1 else ''}")


def shutdown_worker_pool():
    for q in _worker_input_queues:
        q.put(None)
    for p in _worker_pool:
        p.join()


class Graph:
    def __init__(
        self,
        nodes_df,
        edges_df,
        spec: LayoutSpec,
        domain_cols: list[str] | None = None,
        domain_weights: list[float] | None = None,
        pca_metrics: list[str] | None = None,
    ) -> None:
        self.spec = spec
        self._node_composite_scores = None
        self._node_score_df = None
        self._vprint = print if spec.verbose else lambda *a, **k: None
        self._domain_cols = domain_cols
        self._domain_weights = domain_weights
        self._pca_metrics = pca_metrics
        if spec.max_edges and spec.max_edges < len(edges_df):
            edges_df = edges_df.head(spec.max_edges)
            needed_ids = pd.concat(
                [edges_df["source_id"], edges_df["target_id"]]
            ).unique()
            nodes_df = nodes_df[nodes_df["node_id"].isin(needed_ids)]
            self._vprint(f"Edge limiting: → {len(edges_df)} edges")
            self._vprint(f"Node filtering: → {len(nodes_df)} nodes")
        unique_ids = nodes_df["node_id"].unique()
        id_mapping = pd.Series(range(len(unique_ids)), index=unique_ids)
        nodes_df = nodes_df.copy()
        nodes_df["node_id"] = nodes_df["node_id"].map(id_mapping)
        edges_df = edges_df.copy()
        edges_df["source_id"] = edges_df["source_id"].map(id_mapping)
        edges_df["target_id"] = edges_df["target_id"].map(id_mapping)
        self._nodes_pd = nodes_df.copy()
        self.edges_df = cudf.from_pandas(edges_df)
        self.nodes_df = cudf.from_pandas(nodes_df)

    @staticmethod
    def _free_gpu():
        """Return freed device memory to the driver.

        RMM/cupy keep freed blocks in a pool, which is fine within one phase but
        means peak usage accumulates across phases on a small card.
        """
        import gc
        gc.collect()
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass

    def gpu_mem_report(self, label: str = "") -> str:
        try:
            free_b, total_b = cp.cuda.runtime.memGetInfo()
            used = (total_b - free_b) / 1e9
            return f"  GPU mem       | {used:.2f}/{total_b/1e9:.2f}GB used {label}"
        except Exception:
            return ""

    def _layout_subgraph(
        self,
        node_ids,
        edges_df,
        phase_name,
        iterations=None,
        pos_list=None,
        anchor_ids=None,
        score_lookup=None,
        sorted_ids_gpu=None,
    ):
        _t0 = time.time()
        # Build local mapping on GPU. sorted_ids_gpu lets callers hand us an
        # already-sorted device array so we skip the set -> list -> device trip.
        anchor_gpu = None
        if anchor_ids is not None:
            primary_gpu = cp.array(sorted(node_ids), dtype=cp.int64)
            anchor_gpu = cp.array(sorted(anchor_ids), dtype=cp.int64)

            if self.spec.anchor_mode == "boundary":
                # Keep only anchors with an edge into this phase; interior
                # anchors influence new nodes solely through repulsion.
                src_a = edges_df["source_id"].values
                dst_a = edges_df["target_id"].values
                s_in_p = cp.isin(src_a, primary_gpu)
                d_in_p = cp.isin(dst_a, primary_gpu)
                s_in_a = cp.isin(src_a, anchor_gpu)
                d_in_a = cp.isin(dst_a, anchor_gpu)
                touch = cp.concatenate([src_a[s_in_a & d_in_p],
                                        dst_a[d_in_a & s_in_p]])
                anchor_gpu = cp.unique(touch)
                self._vprint(
                    f"  [{phase_name}] boundary anchors {int(anchor_gpu.size):,}"
                    f" of {len(anchor_ids):,}"
                )

            orig_ids = cp.union1d(primary_gpu, anchor_gpu)
        elif sorted_ids_gpu is not None:
            orig_ids = sorted_ids_gpu
        else:
            orig_ids = cp.array(sorted(node_ids), dtype=cp.int64)

        n = int(orig_ids.size)
        local_ids = cp.arange(n, dtype=cp.int64)

        # GPU edge filter + relabel via searchsorted
        src = edges_df["source_id"].values  # cupy array
        dst = edges_df["target_id"].values

        src_local = cp.searchsorted(orig_ids, src)
        dst_local = cp.searchsorted(orig_ids, dst)
        src_local = cp.clip(src_local, 0, n - 1)
        dst_local = cp.clip(dst_local, 0, n - 1)
        valid = (orig_ids[src_local] == src) & (orig_ids[dst_local] == dst)
        src_local = src_local[valid]
        dst_local = dst_local[valid]

        subgraph_edges_cudf = cudf.DataFrame({"source_id": src_local, "target_id": dst_local})
        local_vertices = cudf.Series(local_ids)

        if pos_list is not None:
            # Relabel pos_list vertices on GPU
            verts = pos_list["vertex"].values
            mapped = cp.searchsorted(orig_ids, verts)
            mapped = cp.clip(mapped, 0, n - 1)
            found = orig_ids[mapped] == verts
            pos_local = cudf.DataFrame({
                "vertex": mapped[found],
                "x": pos_list["x"].values[found],
                "y": pos_list["y"].values[found],
            })
            covered = cp.zeros(n, dtype=bool)
            covered[mapped[found]] = True
            missing = cp.flatnonzero(~covered)
            if missing.size:
                if anchor_gpu is not None and self.spec.anchor_mode == "pinned":
                    # Every anchor must have a real seed position: mobility=0
                    # would otherwise freeze it at the filler coordinate.
                    anchor_local = cp.flatnonzero(cp.isin(orig_ids, anchor_gpu))
                    stranded = int(cp.isin(missing, anchor_local).sum())
                    if stranded:
                        raise RuntimeError(
                            f"{stranded} pinned anchors have no position in "
                            f"pos_list; they would be frozen at the origin"
                        )

                # Scatter incoming nodes in a ring around the existing layout
                # instead of stacking them all at (0,0).
                #
                # This is a large performance issue, not a cosmetic one. Seeding
                # every new node at exactly the same point makes their pairwise
                # distances zero, so FA2's repulsion term explodes and its
                # adaptive speed controller throttles to compensate; the run
                # then crawls for the rest of its iterations. Measured on
                # activsg70k phase 3 (22,633 new nodes joining a 45,267-node
                # layout of median radius ~43k): 12,733ms stacked at the origin
                # versus 1,158ms scattered -- an 11x difference for identical
                # input. Any scatter works, including jitter at 1% of the layout
                # radius; what matters is that the points are not coincident.
                if int(found.sum()):
                    px = pos_list["x"].values[found]
                    py = pos_list["y"].values[found]
                    cx = float(px.mean())
                    cy = float(py.mean())
                    # RMS radius of the placed nodes, so the ring lands inside the
                    # existing layout. RMS rather than the median because
                    # cp.median sorts the whole array (measured at ~6s here),
                    # while this is two reductions.
                    span = float(cp.sqrt(((px - cx) ** 2 + (py - cy) ** 2).mean()))
                    if not np.isfinite(span) or span <= 0:
                        span = 1.0
                else:
                    cx = cy = 0.0
                    span = 1.0
                theta = cp.linspace(0, 2 * cp.pi, int(missing.size),
                                    endpoint=False, dtype=cp.float32)
                fx = (cx + span * cp.cos(theta)).astype(cp.float32)
                fy = (cy + span * cp.sin(theta)).astype(cp.float32)
                filler = cudf.DataFrame({
                    "vertex": missing.astype(cp.int64),
                    "x": fx,
                    "y": fy,
                })
                pos_local = cudf.concat([pos_local, filler], ignore_index=True)
            pos_list = pos_local.sort_values("vertex").reset_index(drop=True)

        G = cg.Graph()
        G.from_cudf_edgelist(
            subgraph_edges_cudf,
            source="source_id",
            destination="target_id",
            renumber=False,
            vertices=local_vertices,
        )
        gravity = self._phase_gravity(src_local, dst_local, n, phase_name)
        fa2_kwargs = dict(
            max_iter=iterations,
            scaling_ratio=self.spec.scaling_ratio,
            gravity=gravity,
            prevent_overlapping=self.spec.prevent_overlapping,
            vertex_radius=self._make_vertex_radius(n),
            vertex_mass=self._make_vertex_mass(orig_ids, score_lookup),
        )
        if pos_list is not None:
            fa2_kwargs["pos_list"] = pos_list

        if anchor_gpu is not None and self.spec.anchor_mode == "pinned":
            # mobility scales a vertex's speed; 0 holds it at its pos_list
            # coordinates while it still exerts forces on the free nodes.
            is_anchor = cp.isin(orig_ids, anchor_gpu)
            fa2_kwargs["vertex_mobility"] = cudf.DataFrame({
                "vertex": cp.arange(n, dtype=cp.int32),
                "mobility": cp.where(is_anchor, cp.float32(0.0), cp.float32(1.0)),
            })
            self._vprint(
                f"  [{phase_name}] pinned {int(is_anchor.sum()):,} anchors "
                f"({n - int(is_anchor.sum()):,} free)"
            )

        _t_pre = time.time()
        print(f"[{phase_name}] FA2 input: {n} nodes, {len(src_local)} edges")

        # The relabelled edge arrays are now owned by G's CSR; drop our copies so
        # they are not held for the duration of FA2 (large graphs are VRAM-bound).
        del src_local, dst_local, subgraph_edges_cudf, src, dst, valid
        self._free_gpu()

        layout = cg.force_atlas2(G, **fa2_kwargs)
        cp.cuda.Stream.null.synchronize()
        _t_fa2 = time.time()

        # Release the graph and FA2 inputs before the post-processing allocations.
        del G, fa2_kwargs
        self._free_gpu()

        # Relabel back on GPU
        layout_orig = orig_ids[layout["vertex"].values]
        layout_cudf = cudf.DataFrame({
            "node_id": layout_orig,
            "x": layout["x"].values,
            "y": layout["y"].values,
        })

        # Filter to primary nodes only (exclude anchors)
        if anchor_ids is not None:
            primary_ids = cp.array(sorted(node_ids), dtype=cp.int64)
            keep = cp.isin(layout_cudf["node_id"].values, primary_ids)
            layout_cudf = layout_cudf[keep].reset_index(drop=True)

        out = layout_cudf.to_pandas()
        del layout, layout_cudf, layout_orig, orig_ids
        self._free_gpu()
        _t_end = time.time()
        self._vprint(
            f"  [{phase_name}] setup {(_t_pre-_t0)*1000:.0f}ms  "
            f"fa2 {(_t_fa2-_t_pre)*1000:.0f}ms  "
            f"post {(_t_end-_t_fa2)*1000:.0f}ms"
        )
        return out

    def _degree_rank_split_fast(self, phase_count):
        """Degree-ranked phase split with no adjacency build, no refinement, and
        no full sort. Used as the preliminary split so FA2 phase 1 can dispatch
        immediately while the full PCA split runs off the critical path.

        Ranking is by degree descending, matching the ordering convention of the
        PCA split (PC1 loads +0.68 on degree_centrality), so phase 1 gets a
        structurally similar node set to the one PCA would have chosen.
        """
        node_ids = self.nodes_df["node_id"].values  # cupy
        n = len(node_ids)
        if n == 0:
            return [set() for _ in range(phase_count)]

        # Degree via GPU bincount, then gather by node_id. __init__ remaps ids to
        # 0..N-1, but max_edges filtering can leave gaps, so size the bincount by
        # the observed max id rather than assuming contiguity.
        src = self.edges_df["source_id"].values
        dst = self.edges_df["target_id"].values
        if len(src):
            counts = cp.bincount(cp.concatenate([src, dst]),
                                 minlength=int(node_ids.max()) + 1)
            deg = counts[node_ids].astype(cp.int32)
        else:
            deg = cp.zeros(n, dtype=cp.int32)

        # Partition by degree descending without a full sort: argpartition at each
        # phase boundary is O(n) per cut vs O(n log n) for a sort.
        bounds = [int(round(i * n / phase_count)) for i in range(phase_count + 1)]
        kth = bounds[1:-1]
        order = cp.argpartition(-deg, kth) if kth else cp.arange(n)

        phases = []
        gpu_ids = []
        for i in range(phase_count):
            chunk = order[bounds[i]:bounds[i + 1]]
            ids = cp.sort(node_ids[chunk])
            gpu_ids.append(ids)
            phases.append(set(cp.asnumpy(ids).tolist()))

        # Pre-seed the GPU cache so downstream consumers skip the set round-trip.
        cache = self.__dict__.setdefault("_phase_gpu_cache", {})
        for i, ids in enumerate(gpu_ids):
            cache[(i, id(phases))] = ids
        return phases

    def _random_phase_split(self, phase_count):
        all_node_ids = self.nodes_df["node_id"].to_pandas().values
        rng = np.random.default_rng(41)
        shuffled = rng.permutation(all_node_ids)
        chunks = np.array_split(shuffled, phase_count)
        phases = [set(chunk.tolist()) for chunk in chunks]
        return phases

    def _make_pos_list_for_phase(self, phase_index: int) -> tuple:
        if not self._completed_layouts:
            return None, None
        prev_merged = pd.concat(self._completed_layouts, ignore_index=True)
        anchor_ids = set(prev_merged["node_id"].tolist())
        pos_df = (
            prev_merged[["node_id", "x", "y"]]
            .rename(columns={"node_id": "vertex"})
            .reset_index(drop=True)
        )
        pos_df["x"] = pos_df["x"].astype("float32")
        pos_df["y"] = pos_df["y"].astype("float32")
        pos_list = cudf.from_pandas(pos_df)
        return pos_list, anchor_ids

    def _phase_iterations(self, phase_index: int, phase_name: str = "") -> int:
        """FA2 iteration count for one phase.

        Default ("full") gives every phase the full max_iter, so a k-phase run
        does k times the FA2 iterations of a single full-graph run. The scaled
        modes exist to test whether that extra budget is buying anything.

        Note what "divided" is and is not. It equalises total *iterations*, not
        total *work*: under Barnes-Hut each iteration on a subgraph is cheaper
        than one on the full graph, so dividing by phase_count actually spends
        less compute than a single full run, not the same. "proportional" scales
        by each phase's share of the nodes, which is closer to equal work.

        In sequential mode phase i contains phases 0..i, so its share grows with
        i and the later (larger) phases correctly receive more iterations.
        """
        mode = self.spec.iter_allocation
        base = self.spec.max_iter
        if mode == "full":
            return base

        k = max(len(self._phases), 1)
        if mode == "divided":
            iters = base / k
        elif mode == "proportional":
            total = sum(len(p) for p in self._phases) or 1
            if self.spec.phase_mode == "sequential":
                # Phase i is laid out with every earlier phase present.
                covered = sum(len(self._phases[j]) for j in range(phase_index + 1))
            else:
                covered = len(self._phases[phase_index])
            iters = base * (covered / total)
        else:
            raise ValueError(
                f"unknown iter_allocation {mode!r}; expected 'full', 'divided' "
                f"or 'proportional'"
            )

        iters = max(int(round(iters)), int(self.spec.min_phase_iters))
        iters = min(iters, base)
        self._vprint(f"  [{phase_name}] iter_allocation={mode}: {iters} of {base}")
        return iters

    def _phase_gravity(self, src_local, dst_local, n, phase_name=""):
        """Gravity for one phase, raised when the subgraph is fragmented.

        Splitting a sparse graph by centrality shatters it: taking the top third
        of activsg70k by PCA score yields 2,589 disconnected components out of
        20,630 nodes, and texas yields 3,463 of 23,509. Disconnected fragments
        have no attractive force binding them, so FA2's repulsion drives them
        apart without limit and the layout keeps expanding.

        That is a performance problem, not just an aesthetic one. Barnes-Hut
        cost scales with the spatial extent of the layout (deeper tree, more
        traversal per node), so a phase that spreads wider than the full graph
        costs as much to lay out despite having a third of the nodes. Measured
        phase-1 extent relative to the full graph: dataset 0.55x (shrinks, and
        FA2 is 2.2x faster as expected), activsg70k 1.10x and texas 1.15x (both
        grow, and FA2 shows no speedup at all).

        Raising gravity contains the spread and restores the speedup:

            dataset      lowdeg 0.30   344ms -> 336ms   (1.0x, unaffected)
            activsg70k   lowdeg 0.42   888ms -> 506ms   (1.75x)
            texas        lowdeg 0.48  1080ms -> 758ms   (1.42x)

        Fragmentation is estimated from the fraction of vertices with degree <=1
        rather than by running connected_components, which would cost more than
        it saves. That proxy tracks the true component ratio across all three
        datasets above and is a single bincount.

        Gravity is only ever raised, never lowered below the user's setting, and
        a well-connected phase is left untouched.
        """
        boost = self.spec.fragment_gravity_boost
        if not boost or boost <= 1.0:
            return self.spec.gravity
        if n <= 0 or src_local.size == 0:
            return self.spec.gravity

        deg = cp.bincount(cp.concatenate([src_local, dst_local]), minlength=n)
        lowdeg = float((deg <= 1).mean())
        del deg

        # Below this the graph holds together well enough that extra gravity
        # buys nothing (measured: dataset sits at 0.30 and sees no change).
        if lowdeg < self.spec.fragment_threshold:
            return self.spec.gravity

        gravity = self.spec.gravity * boost
        self._vprint(
            f"  [{phase_name}] fragmented ({lowdeg*100:.0f}% of vertices have "
            f"degree<=1); gravity {self.spec.gravity:g} -> {gravity:g}"
        )
        return gravity

    def _make_vertex_radius(self, n: int):
        if not self.spec.prevent_overlapping:
            return None
        return cudf.DataFrame(
            {
                "vertex": cp.arange(n, dtype=cp.int64),
                "radius": cp.full(n, self.spec.node_radius, dtype=cp.float32),
            }
        )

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
                prevent_overlapping=self.spec.prevent_overlapping,
                vertex_radius=self._make_vertex_radius(len(self.nodes_df)),
            )
            layout = layout.rename(columns={"vertex": "node_id"})
            layout = layout.to_pandas()
            layout["is_primary"] = True
            layout = cudf.from_pandas(layout)
            nodes_with_positions = self.nodes_df.merge(
                layout, on="node_id", how="inner"
            )
            return self._attach_scores(nodes_with_positions)

        elif self.spec.batching_mode == "hierarchical":
            phase_count = self.spec.phase_count
            self._phases = self._phase_split(phase_count)
            self._completed_layouts = []

            if self.spec.phase_mode == "parallel":
                return self._force_layout_parallel()
            else:
                return self.force_layout_phase(0)

        else:
            raise ValueError(f"Unknown batching_mode: {self.spec.batching_mode}")

    def _force_layout_parallel(self, phase_ready_callback=None) -> cudf.DataFrame:
        self._vprint(f"Running parallel layout across {self.spec.phase_count} phases")
        if not hasattr(self, "_phases") or self._phases is None:
            self._phases = self._phase_split(self.spec.phase_count)
        self._completed_layouts = [None] * self.spec.phase_count

        # Filter + relabel each phase's edges on GPU, then hand the worker plain
        # numpy arrays. The previous version shipped ~27k-entry local/reverse map
        # dicts plus an 80k-entry score dict per phase through the mp.Queue;
        # all of that is derivable from node_ids_sorted, so it is not sent.
        src_all = self.edges_df["source_id"].values
        dst_all = self.edges_df["target_id"].values

        score_lookup = self._get_score_lookup()
        mass_by_node = None
        if score_lookup is not None:
            # Resolve masses once here rather than per-worker: the score dict is
            # phase-independent, so shipping it N times is pure overhead.
            keys = np.fromiter(score_lookup.keys(), dtype=np.int64, count=len(score_lookup))
            vals = np.fromiter(score_lookup.values(), dtype=np.float32, count=len(score_lookup))
            order_k = np.argsort(keys)
            mass_by_node = (cp.asarray(keys[order_k]), cp.asarray(vals[order_k]))

        for i in range(self.spec.phase_count):
            node_ids = self._phases[i]
            ids_gpu = self._phase_ids_gpu(i)          # sorted, cached
            n_i = int(ids_gpu.size)

            s_loc = cp.searchsorted(ids_gpu, src_all)
            d_loc = cp.searchsorted(ids_gpu, dst_all)
            s_loc = cp.clip(s_loc, 0, n_i - 1)
            d_loc = cp.clip(d_loc, 0, n_i - 1)
            keep = (ids_gpu[s_loc] == src_all) & (ids_gpu[d_loc] == dst_all)

            edges_local = np.column_stack([
                cp.asnumpy(s_loc[keep]), cp.asnumpy(d_loc[keep])
            ]).astype(np.int32, copy=False)
            node_ids_sorted = cp.asnumpy(ids_gpu)

            if mass_by_node is not None:
                k_s, v_s = mass_by_node
                idx = cp.clip(cp.searchsorted(k_s, ids_gpu), 0, k_s.size - 1)
                raw = cp.where(k_s[idx] == ids_gpu, v_s[idx], cp.float32(0.5))
                mass = (cp.float32(self.spec.mass_min)
                        + (cp.float32(1.0) - raw)
                        * cp.float32(self.spec.mass_max - self.spec.mass_min))
                mass_arr = cp.asnumpy(mass).astype(np.float32, copy=False)
            else:
                mass_arr = None

            self._vprint(
                f"[Phase {i+1}] FA2 input: {n_i} nodes, {len(edges_local)} edges"
            )
            # The worker builds its own LayoutSpec and reads spec.max_iter
            # directly, so per-phase scaling has to be baked in here rather than
            # applied inside the worker.
            spec_dict = dict(self.spec.__dict__)
            spec_dict["max_iter"] = self._phase_iterations(i, f"Phase {i+1}")
            _worker_input_queues[i].put(
                (i, node_ids_sorted, edges_local, spec_dict, mass_arr)
            )

        t_launch = time.time()
        results = [_worker_output_queue.get() for _ in range(self.spec.phase_count)]
        self._vprint(f"[Parallel] all processes done: {(time.time() - t_launch)*1000:.0f}ms")

        for phase_index, layout_pd in sorted(results, key=lambda r: r[0]):
            self._completed_layouts[phase_index] = layout_pd
            if phase_ready_callback:
                phase_ready_callback(phase_index)

        merged = pd.concat(self._completed_layouts, ignore_index=True)
        merged_cudf = cudf.from_pandas(merged)
        nodes_with_positions = self.nodes_df.merge(
            merged_cudf, on="node_id", how="inner"
        )
        self._vprint(f"Parallel layout complete: {len(nodes_with_positions)} nodes total\n")
        return self._attach_scores(nodes_with_positions)

    def force_layout_phase(self, phase_index: int) -> cudf.DataFrame:
        if not self.spec.enable_batching or self.spec.batching_mode != "hierarchical":
            raise RuntimeError("Phase layout only available for hierarchical batching")

        # For sequential PCA mode: phase 1 runs on fast split immediately.
        # Phases 2+ wait for PCA to finish, then switch to PCA-informed split.
        if phase_index > 0 and hasattr(self, "_pca_phases_ready"):
            if not self._pca_phases_ready.is_set():
                print(f"  Phase {phase_index + 1}    | waiting for PCA split...")
            if not self._pca_phases_ready.wait(timeout=300):
                print(f"  WARNING       | PCA split did not finish in 300s; "
                      f"continuing with the preliminary split")
            elif self._pca_phases_result is not None:
                self._phases = self._pca_phases_result

        node_ids = self._phases[phase_index]
        phase_name = f"Phase {phase_index + 1}"

        pos_list, anchor_ids = None, None
        if self.spec.phase_mode == "sequential" and phase_index > 0:
            _t_anchor = time.time()
            pos_list, anchor_ids = self._make_pos_list_for_phase(phase_index)
            self._vprint(f"  [{phase_name}] anchor prep {(time.time()-_t_anchor)*1000:.0f}ms")

        score_lookup = self._get_score_lookup()

        phase_layout = self._layout_subgraph(
            node_ids,
            self.edges_df,
            phase_name,
            iterations=self._phase_iterations(phase_index, phase_name),
            sorted_ids_gpu=(self._phase_ids_gpu(phase_index)
                            if anchor_ids is None else None),
            pos_list=pos_list,
            anchor_ids=anchor_ids,
            score_lookup=score_lookup,
        )
        phase_layout["is_primary"] = True
        self._completed_layouts.append(phase_layout)
        # Signal PCA thread that GPU is free after phase 1
        if phase_index == 0 and hasattr(self, "_phase1_done"):
            self._phase1_done.set()
        merged = pd.concat(self._completed_layouts, ignore_index=True)
        merged_cudf = cudf.from_pandas(merged)
        nodes_with_positions = self.nodes_df.merge(
            merged_cudf, on="node_id", how="inner"
        )
        print(
            f"{phase_name} ready for rendering ({len(nodes_with_positions)} nodes total)\n"
        )
        return self._attach_scores(nodes_with_positions)

    def _get_score_lookup(self) -> dict | None:
        """Composite score dict, cached — rebuilding it per phase costs an
        80k-entry Python dict construction each time."""
        if self._node_composite_scores is None:
            return None
        cached = self.__dict__.get("_score_lookup_cache")
        if cached is None or cached[0] is not self._node_composite_scores:
            lookup = dict(
                zip(
                    self._node_composite_scores["node_id"],
                    self._node_composite_scores["pc1"],
                )
            )
            cached = (self._node_composite_scores, lookup)
            self._score_lookup_cache = cached
        return cached[1]

    def _phase_ids_gpu(self, phase_index: int):
        """Sorted cupy array of a phase's node ids, cached to avoid repeatedly
        materialising the Python set onto the GPU."""
        cache = self.__dict__.setdefault("_phase_gpu_cache", {})
        key = (phase_index, id(self._phases))
        hit = cache.get(key)
        if hit is None:
            hit = cp.array(sorted(self._phases[phase_index]), dtype=cp.int64)
            cache[key] = hit
        return hit

    def _edges_within(self, node_ids_gpu):
        """Edges with both endpoints in node_ids_gpu (must be sorted)."""
        src = self.edges_df["source_id"].values
        dst = self.edges_df["target_id"].values
        mask = cp.isin(src, node_ids_gpu) & cp.isin(dst, node_ids_gpu)
        return self.edges_df[mask]

    def get_phase_edges(self, phase_index: int):
        return self._edges_within(self._phase_ids_gpu(phase_index))

    def get_cumulative_edges(self, phase_index: int):
        """Edges where both endpoints are in phases 0..phase_index (inclusive)."""
        parts = [self._phase_ids_gpu(i) for i in range(phase_index + 1)]
        all_ids = cp.sort(cp.concatenate(parts)) if len(parts) > 1 else parts[0]
        return self._edges_within(all_ids)

    @staticmethod
    def compute_overlap_similarity(edges_df):
        """Overlap coefficient per edge. Returns None if the GPU cannot fit it --
        this is a reported statistic only, so it must never fail a run."""
        try:
            G = cg.Graph()
            G.from_cudf_edgelist(edges_df, source="source_id", destination="target_id")
            return cg.overlap(G)
        except Exception as e:
            msg = str(e)
            reason = ("out of GPU memory" if "bad_alloc" in msg or "out_of_memory" in msg
                      else msg[:60])
            print(f"  Overlap       | skipped ({reason})")
            return None

    def get_stitch_edges(self):
        """Edges not contained within any single phase. Computed as a GPU mask
        rather than by collecting intra-phase indices into a Python set."""
        src = self.edges_df["source_id"].values
        dst = self.edges_df["target_id"].values
        intra = cp.zeros(len(src), dtype=bool)
        for i in range(len(self._phases)):
            ids = self._phase_ids_gpu(i)
            intra |= cp.isin(src, ids) & cp.isin(dst, ids)
        cross_phase = self.edges_df[~intra]
        self._vprint(f"Stitch: {len(cross_phase)} cross-phase edges")
        return cross_phase

    def force_layout_phase_stitch(self) -> cudf.DataFrame:
        merged = pd.concat(self._completed_layouts, ignore_index=True)
        merged_cudf = cudf.from_pandas(merged)
        return self.nodes_df.merge(merged_cudf, on="node_id", how="inner")

    @staticmethod
    def _seg_intersect(p1, p2, p3, p4):
        d1 = p2 - p1
        d2 = p4 - p3
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) < 1e-10:
            return None
        t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / cross
        u = ((p3[0] - p1[0]) * d1[1] - (p3[1] - p1[1]) * d1[0]) / cross
        if 1e-6 < t < 1 - 1e-6 and 1e-6 < u < 1 - 1e-6:
            return p1 + t * d1
        return None

    @staticmethod
    def _acute_angle(d1, d2):
        n1 = np.linalg.norm(d1)
        n2 = np.linalg.norm(d2)
        if n1 < 1e-10 or n2 < 1e-10:
            return None
        cos_a = np.clip(abs(np.dot(d1, d2)) / (n1 * n2), 0.0, 1.0)
        angle = math.degrees(math.acos(cos_a))
        return min(angle, 180.0 - angle)

    @staticmethod
    def _build_positions_and_edges(layout_cudf, edges_cudf):
        layout_pd = layout_cudf[["node_id", "x", "y"]].to_pandas()
        edges_pd = edges_cudf[["source_id", "target_id"]].to_pandas()
        node_ids = layout_pd["node_id"].values
        id_to_idx = {int(nid): idx for idx, nid in enumerate(node_ids)}
        positions = layout_pd[["x", "y"]].values.astype(np.float64)
        edge_rows = [
            (id_to_idx[int(r.source_id)], id_to_idx[int(r.target_id)])
            for r in edges_pd.itertuples()
            if int(r.source_id) in id_to_idx and int(r.target_id) in id_to_idx
        ]
        edges_arr = (
            np.array(edge_rows, dtype=np.int64)
            if edge_rows
            else np.empty((0, 2), dtype=np.int64)
        )
        return positions, edges_arr, id_to_idx

    @staticmethod
    def _build_cuda_metrics(layout_cudf, edges_cudf):
        """Build a CudaMetrics object with positions uploaded and topology ready.

        Returns (cuda_metrics, positions_np, edges_arr_int32, id_to_idx).
        Imports are deferred so non-metric code paths pay nothing.
        """
        import sys, os
        _greedy = os.path.join(os.path.dirname(__file__), "..", "greedy_proof", "metric_kernels")
        if _greedy not in sys.path:
            sys.path.insert(0, _greedy)
        from metrics_api import Topology, CudaMetrics

        layout_pd = layout_cudf[["node_id", "x", "y"]].to_pandas()
        edges_pd  = edges_cudf[["source_id", "target_id"]].to_pandas()
        node_ids  = layout_pd["node_id"].values
        id_to_idx = {int(nid): idx for idx, nid in enumerate(node_ids)}
        positions = layout_pd[["x", "y"]].values.astype(np.float64)

        src_ids = edges_pd["source_id"].values
        dst_ids = edges_pd["target_id"].values
        topo = Topology.build(node_ids, src_ids, dst_ids)

        cm = CudaMetrics(topo, dtype=np.float64)
        cm.upload_positions(positions)
        return cm, topo, positions, id_to_idx

    def _attach_scores(self, nodes_with_positions: cudf.DataFrame) -> cudf.DataFrame:
        if self._node_score_df is None:
            return nodes_with_positions
        scores_cudf = cudf.from_pandas(self._node_score_df)
        return nodes_with_positions.merge(scores_cudf, on="node_id", how="left")

    def metric_stress(
        self,
        layout_cudf,
        edges_cudf,
        sample_nodes: int = 1000,
        max_hops: int = 10,
        max_destinations: int = 1000,
        seed: int = 42,
    ) -> dict:
        import sys, os
        _greedy = os.path.join(os.path.dirname(__file__), "..", "greedy_proof", "metric_kernels")
        if _greedy not in sys.path:
            sys.path.insert(0, _greedy)
        from metrics_api import build_stress_pairs

        t0 = time.time()
        cm, topo, positions, _ = self._build_cuda_metrics(layout_cudf, edges_cudf)
        N = topo.n_nodes
        if N < 2 or len(topo.edge_src) == 0:
            return _undefined_metric(
                "no edges in this phase -- stress needs graph distances",
                pairs_evaluated=0, normalised_stress=None)

        pairs = build_stress_pairs(topo, sample_nodes=min(sample_nodes, N),
                                   max_hops=max_hops, max_destinations=max_destinations, seed=seed)
        layout_scale = float(np.mean(np.linalg.norm(
            positions[topo.edge_dst] - positions[topo.edge_src], axis=1)))
        if layout_scale == 0:
            return _undefined_metric(
                "all edges have zero length -- no layout scale to normalise by",
                pairs_evaluated=0, normalised_stress=None)
        if len(pairs[0]) == 0:
            return _undefined_metric(
                "no reachable node pairs within max_hops",
                pairs_evaluated=0, normalised_stress=None)

        cm.upload_stress_pairs(pairs)
        r = cm.stress(layout_scale)
        return {
            "score": round(r["score"], 4),
            "normalised_stress": round(r["normalised_stress"], 4),
            "pairs_evaluated": r["pairs_evaluated"],
            "sample_nodes_used": min(sample_nodes, N),
            "max_hops": max_hops,
            "layout_scale": round(layout_scale, 4),
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def metric_neighborhood_preservation(
        self,
        layout_cudf,
        edges_cudf,
        k: int = 10,
        sample_nodes: int = 1000,
        seed: int = 42,
    ) -> dict:
        import sys, os
        _greedy = os.path.join(os.path.dirname(__file__), "..", "greedy_proof", "metric_kernels")
        if _greedy not in sys.path:
            sys.path.insert(0, _greedy)
        from metrics_api import build_topo_neighbors

        t0 = time.time()
        cm, topo, positions, _ = self._build_cuda_metrics(layout_cudf, edges_cudf)
        N = topo.n_nodes
        if N < 2:
            return _undefined_metric(
                "fewer than 2 nodes in this phase", nodes_evaluated=0, k=k)
        if len(topo.edge_src) == 0:
            return _undefined_metric(
                "no edges in this phase -- no topological neighbourhoods to preserve",
                nodes_evaluated=0, k=k)

        rng = np.random.default_rng(seed)
        sample_idx = rng.choice(N, size=min(sample_nodes, N), replace=False).astype(np.int32)
        topo_nbrs, topo_counts = build_topo_neighbors(topo, sample_idx, k=k)

        cell_size = float(np.ptp(positions[:, 0]) / max(1, int(N ** 0.5)))
        cell_size = max(cell_size, 1e-6)
        cm.build_grid(cell_size)
        cm.upload_np_sample(sample_idx, topo_nbrs, topo_counts, k)
        r = cm.neighborhood_preservation()
        # nodes_evaluated counts only sampled nodes that had a topological
        # neighbourhood; if none did, the mean is over an empty set.
        if r["nodes_evaluated"] == 0:
            return _undefined_metric(
                f"none of the {len(sample_idx):,} sampled nodes had topological "
                f"neighbours (isolates)",
                nodes_evaluated=0, k=k)
        return {
            "score": round(r["score"], 4),
            "k": k,
            "nodes_evaluated": r["nodes_evaluated"],
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def metric_node_occlusion(
        self,
        layout_cudf,
        node_radius: float = 8.5,
        sample_nodes: int = 2000,
        seed: int = 42,
        iterations: int = 1,
    ) -> dict:
        t0 = time.time()
        cols = list(layout_cudf.columns)
        has_mass = "mass" in cols
        fetch = ["node_id", "x", "y"] + (["mass"] if has_mass else [])
        layout_pd = layout_cudf[fetch].to_pandas()
        N = len(layout_pd)

        if N < 2:
            return _undefined_metric(
                "fewer than 2 nodes in this phase",
                occluded_nodes=0, total_nodes=N, node_radius=node_radius)

        import sys, os
        _greedy = os.path.join(os.path.dirname(__file__), "..", "greedy_proof", "metric_kernels")
        if _greedy not in sys.path:
            sys.path.insert(0, _greedy)
        from metrics_api import Topology, CudaMetrics

        positions = layout_pd[["x", "y"]].values.astype(np.float64)
        if has_mass:
            radii = np.maximum(5.0, layout_pd["mass"].values / 2.0).astype(np.float64)
        else:
            radii = np.full(N, node_radius, dtype=np.float64)

        # Build a dummy topology (no edges needed for occlusion) so CudaMetrics
        # can be constructed; we only need positions uploaded.
        dummy_src = np.empty(0, dtype=np.int32)
        dummy_dst = np.empty(0, dtype=np.int32)
        topo = Topology.build(layout_pd["node_id"].values, dummy_src, dummy_dst)
        cm = CudaMetrics(topo, dtype=np.float64)
        cm.upload_positions(positions)

        exhaustive = sample_nodes is None or N <= sample_nodes
        iters = 1 if exhaustive else max(1, iterations)

        max_qr = float(np.max(radii)) * 4.0
        cm.build_grid(max_qr)

        per_iter = []
        total_occluded = 0
        total_sampled = 0

        for it in range(iters):
            if exhaustive:
                idx = np.arange(N, dtype=np.int32)
            else:
                rng = np.random.default_rng(seed + it)
                idx = rng.choice(N, size=sample_nodes, replace=False).astype(np.int32)

            cm.upload_occlusion_sample(idx, radii)
            r = cm.node_occlusion()
            total_occluded += r["occluded_nodes"]
            total_sampled += r["total_nodes"]
            per_iter.append(r["score"])

        arr = np.asarray(per_iter, dtype=np.float64)
        return {
            "score": round(float(arr.mean()), 4),
            "score_std": round(float(arr.std()), 4),
            "iterations": iters,
            "occluded_nodes": total_occluded,
            "total_nodes": total_sampled,
            "node_radius": node_radius,
            "exhaustive": bool(exhaustive),
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def metric_edge_crossing_angle(
        self,
        layout_cudf: cudf.DataFrame,
        edges_cudf: cudf.DataFrame,
        sample_size: int = 50_000,
        ideal_angle: float = 70.0,
        seed: int = 42,
        iterations: int = 1,
    ) -> dict:
        import sys, os
        _greedy = os.path.join(os.path.dirname(__file__), "..", "greedy_proof", "metric_kernels")
        if _greedy not in sys.path:
            sys.path.insert(0, _greedy)
        from metrics_api import crossing_sample

        t0 = time.time()
        cm, topo, positions, _ = self._build_cuda_metrics(layout_cudf, edges_cudf)
        E = len(topo.edge_src)
        if E < 2:
            return _undefined_metric(
                "fewer than 2 edges in this phase -- no pairs to cross",
                crossings_found=0, edges_checked=0)

        total_pairs = E * (E - 1) // 2
        exhaustive = sample_size >= total_pairs
        iters = 1 if exhaustive else max(1, iterations)

        per_iter_scores = []
        total_cross = 0
        total_checked = 0

        for it in range(iters):
            i_idx, j_idx, _ = crossing_sample(E, sample_size, seed=seed + it)
            cm.upload_crossing_sample(i_idx, j_idx)
            r = cm.crossing_angle(ideal_angle=ideal_angle)
            total_cross += r["crossings_found"]
            total_checked += len(i_idx)
            # An iteration that found no crossings has no angles to average, so
            # the kernel's 1.0 placeholder is not an observation -- drop it
            # rather than let it pull the mean toward "perfect".
            if r["score_count"] > 0:
                per_iter_scores.append(r["score"])

        if not per_iter_scores:
            return _undefined_metric(
                f"no edge crossings found in {total_checked:,} sampled pairs "
                f"-- nothing to score",
                crossings_found=total_cross, edges_checked=total_checked,
                iterations=iters)

        arr = np.asarray(per_iter_scores, dtype=np.float64)
        return {
            "score": round(float(arr.mean()), 4),
            "score_std": round(float(arr.std()), 4),
            "iterations": iters,
            "crossings_found": total_cross,
            "edges_checked": total_checked,
            "exhaustive": bool(exhaustive),
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    @staticmethod
    def _crossing_batch(positions, edges_arr, i_idx, j_idx, ideal_angle):
        """Legacy vectorised CPU crossing test. Kept for reference; no longer called."""
        s1 = edges_arr[i_idx, 0]; t1 = edges_arr[i_idx, 1]
        s2 = edges_arr[j_idx, 0]; t2 = edges_arr[j_idx, 1]
        keep = (s1 != s2) & (s1 != t2) & (t1 != s2) & (t1 != t2)
        if not keep.any():
            return 0, np.empty(0, dtype=np.float64)
        s1, t1, s2, t2 = s1[keep], t1[keep], s2[keep], t2[keep]
        p1 = positions[s1]; p2 = positions[t1]
        p3 = positions[s2]; p4 = positions[t2]
        d1 = p2 - p1; d2 = p4 - p3
        cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        ok = np.abs(cross) >= 1e-10
        if not ok.any():
            return 0, np.empty(0, dtype=np.float64)
        safe = np.where(ok, cross, 1.0)
        dx = p3[:, 0] - p1[:, 0]; dy = p3[:, 1] - p1[:, 1]
        t = (dx * d2[:, 1] - dy * d2[:, 0]) / safe
        u = (dx * d1[:, 1] - dy * d1[:, 0]) / safe
        eps = 1e-6
        hit = ok & (t > eps) & (t < 1 - eps) & (u > eps) & (u < 1 - eps)
        n_cross = int(hit.sum())
        if n_cross == 0:
            return 0, np.empty(0, dtype=np.float64)
        a = d1[hit]; b = d2[hit]
        na = np.linalg.norm(a, axis=1); nb = np.linalg.norm(b, axis=1)
        good = (na >= 1e-10) & (nb >= 1e-10)
        if not good.any():
            return n_cross, np.empty(0, dtype=np.float64)
        a, b, na, nb = a[good], b[good], na[good], nb[good]
        cos_a = np.clip(np.abs((a * b).sum(axis=1)) / (na * nb), 0.0, 1.0)
        ang = np.degrees(np.arccos(cos_a))
        ang = np.minimum(ang, 180.0 - ang)
        scores = np.maximum(0.0, 1.0 - np.abs(ang - ideal_angle) / ideal_angle)
        return n_cross, scores

    def metric_angular_resolution(
        self,
        layout_cudf: cudf.DataFrame,
        edges_cudf: cudf.DataFrame,
    ) -> dict:
        t0 = time.time()
        cm, topo, positions, _ = self._build_cuda_metrics(layout_cudf, edges_cudf)
        if len(topo.edge_src) == 0:
            return _undefined_metric(
                "no edges in this phase -- no angles between incident edges",
                nodes_evaluated=0)
        r = cm.angular_resolution()
        # Only nodes with >=2 usable incident edges contribute an angle; a phase
        # of isolated nodes and single edges evaluates none of them.
        if r["nodes_evaluated"] == 0:
            return _undefined_metric(
                "no node in this phase has 2+ incident edges", nodes_evaluated=0)
        return {
            "score": round(r["score"], 4),
            "nodes_evaluated": r["nodes_evaluated"],
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def metric_edge_length_uniformity(
        self,
        layout_cudf: cudf.DataFrame,
        edges_cudf: cudf.DataFrame,
    ) -> dict:
        t0 = time.time()
        cm, topo, positions, _ = self._build_cuda_metrics(layout_cudf, edges_cudf)
        if len(topo.edge_src) == 0:
            return _undefined_metric(
                "no edges in this phase",
                mean_edge_length=None, std_edge_length=None,
                coefficient_of_variation=None)
        r = cm.edge_length_uniformity()
        return {
            "score": round(r["score"], 4),
            "mean_edge_length": round(r["mean_edge_length"], 4),
            "std_edge_length": round(r["std_edge_length"], 4),
            "coefficient_of_variation": round(r["coefficient_of_variation"], 4),
            "compute_time_ms": round((time.time() - t0) * 1000, 2),
        }

    def _degree_centrality_phase_split(self, phase_count):
        edges_pd = self.edges_df[["source_id", "target_id"]].to_pandas()

        degree = (
            pd.concat([edges_pd["source_id"], edges_pd["target_id"]])
            .value_counts()
            .rename("degree")
            .reset_index()
            .rename(columns={"index": "node_id"})
        )

        all_node_ids = self.nodes_df["node_id"].to_pandas()

        node_degrees = (
            all_node_ids.to_frame()
            .merge(degree, on="node_id", how="left")
            .fillna({"degree": 0})
            .sort_values("degree", ascending=False)
        )

        ordered_ids = node_degrees["node_id"].tolist()

        chunks = np.array_split(ordered_ids, phase_count)
        phases = [set(chunk.tolist()) for chunk in chunks]

        phases = self._refine_phases(phases)

        for i, phase in enumerate(phases):
            if not phase:
                print(f"Phase {i + 1}: 0 nodes (empty)")
                continue
            hi = node_degrees[node_degrees["node_id"].isin(phase)]["degree"]
            self._vprint(
                f"Phase {i + 1}: {len(phase)} nodes  "
                f"(degree range {int(hi.min())}–{int(hi.max())}, "
                f"mean {hi.mean():.1f})"
            )
        return phases

    def _refine_phases(self, phases, adjacency=None, max_iterations=10):
        """Move nodes between phases to reduce cross-phase edges.

        `adjacency` is accepted for backwards compatibility but ignored: CSR is
        built directly from the GPU edge list, which avoids materialising a
        68k-entry dict-of-lists only to immediately flatten it again.
        """
        refinement_mode = self.spec.refinement_mode
        if refinement_mode == "none":
            return phases

        t_prep = time.time()
        n_phases = len(phases)

        # all_nodes / node_phase without per-node Python loops.
        parts, labels = [], []
        for pi, phase in enumerate(phases):
            if not phase:
                continue
            arr = np.fromiter(phase, dtype=np.int64, count=len(phase))
            parts.append(arr)
            labels.append(np.full(arr.size, pi, dtype=np.int32))
        if not parts:
            return phases
        raw_nodes = np.concatenate(parts)
        raw_phase = np.concatenate(labels)
        order = np.argsort(raw_nodes, kind="stable")
        all_nodes = raw_nodes[order]
        node_phase = raw_phase[order].astype(np.int32, copy=False)
        n_nodes = all_nodes.size

        # CSR straight from the edge list: map both endpoints into local index
        # space, keep edges whose endpoints are both present, then bincount.
        nodes_gpu = cp.asarray(all_nodes)
        src = self.edges_df["source_id"].values
        dst = self.edges_df["target_id"].values
        si = cp.clip(cp.searchsorted(nodes_gpu, src), 0, n_nodes - 1)
        di = cp.clip(cp.searchsorted(nodes_gpu, dst), 0, n_nodes - 1)
        ok = (nodes_gpu[si] == src) & (nodes_gpu[di] == dst)
        si, di = si[ok], di[ok]
        # undirected: emit both directions
        u = cp.concatenate([si, di])
        v = cp.concatenate([di, si])
        srt = cp.argsort(u, kind="stable")
        adj_data = cp.asnumpy(v[srt]).astype(np.int32, copy=False)
        counts = cp.bincount(u, minlength=n_nodes)
        adj_idx = np.zeros(n_nodes + 1, dtype=np.int64)
        adj_idx[1:] = cp.asnumpy(cp.cumsum(counts))
        self._vprint(f"  [refine] CSR built in {(time.time()-t_prep)*1000:.0f}ms "
                     f"({n_nodes:,} nodes, {adj_data.size:,} arcs)")

        total_nodes = n_nodes
        balanced = total_nodes / max(n_phases, 1)
        phase_cap = (
            int(balanced * self.spec.phase_cap)
            if self.spec.phase_cap
            else int(balanced * 1.1)
        )
        phase_sizes = np.array([len(p) for p in phases], dtype=np.int32)
        # CSR structure is fixed across iterations; only node_phase changes.
        node_of_arc = np.repeat(np.arange(n_nodes, dtype=np.int32),
                                np.diff(adj_idx))

        for iteration in range(max_iterations):
            swaps = 0

            if len(adj_data) == 0:
                break

            # node index owning each CSR arc (computed once per iteration)
            nbr_phase = node_phase[adj_data]
            cur_phase = node_phase[node_of_arc]

            if refinement_mode == "promote":
                # Target = lowest-indexed phase any neighbour sits in, if lower
                # than the node's own. min-per-node via np.minimum.at.
                better = nbr_phase < cur_phase
                target = np.full(n_nodes, np.iinfo(np.int32).max, dtype=np.int32)
                if better.any():
                    np.minimum.at(target, node_of_arc[better], nbr_phase[better])
                cand = np.flatnonzero(target != np.iinfo(np.int32).max)
            else:
                # bidirectional: kept on the original pandas path. A vectorised
                # rewrite diverged from it under the phase cap because the
                # move order (pandas count-sort + drop_duplicates tie-breaking)
                # decides who claims scarce capacity, and that ordering is not
                # reproducible from the tallies alone. Not worth changing
                # layout output to speed up a mode that is not the default.
                df_edges = pd.DataFrame({"node": node_of_arc,
                                         "nbr_phase": nbr_phase,
                                         "cur_phase": cur_phase})
                df_edges = df_edges[df_edges["nbr_phase"] != df_edges["cur_phase"]]
                target = None
                if len(df_edges) > 0:
                    best = (df_edges.groupby(["node", "nbr_phase"])
                            .size().reset_index(name="cnt")
                            .sort_values("cnt", ascending=False)
                            .drop_duplicates("node"))
                    moved = set()
                    for row in best.itertuples(index=False):
                        node_i, target_p = int(row.node), int(row.nbr_phase)
                        if node_i in moved:
                            continue
                        cur_p = int(node_phase[node_i])
                        if phase_sizes[target_p] < phase_cap:
                            phase_sizes[cur_p] -= 1
                            phase_sizes[target_p] += 1
                            node_phase[node_i] = target_p
                            moved.add(node_i)
                            swaps += 1
                cand = np.empty(0, dtype=np.int64)

            # Apply moves (promote only). The cap check depends on prior moves,
            # so this stays sequential -- but runs over candidates, not all nodes.
            for node_i in cand:
                target_p = int(target[node_i])
                cur_p = int(node_phase[node_i])
                if target_p == cur_p:
                    continue
                if phase_sizes[target_p] < phase_cap:
                    phase_sizes[cur_p] -= 1
                    phase_sizes[target_p] += 1
                    node_phase[node_i] = target_p
                    swaps += 1

            self._vprint(f"Refinement iteration {iteration + 1}: {swaps} swaps")
            if swaps == 0:
                print(f"  Refinement    | converged in {iteration + 1} iteration{'s' if iteration > 0 else ''}{_ts()}")
                break
        else:
            print(f"Refinement hit max_iterations={max_iterations}")

        # Rebuild phases: one boolean-mask slice per phase rather than a
        # per-node Python loop over the whole graph.
        return [set(all_nodes[node_phase == pi].tolist())
                for pi in range(n_phases)]

    def _build_nxcg_graph(self):
        G = nxcg.from_pandas_edgelist(
            self.edges_df[["source_id", "target_id"]],
            source="source_id",
            target="target_id",
            create_using=nxcg.Graph,
        )
        # Isolates are absent from the edge list but must appear in the graph so
        # centrality dicts cover every node. add_nodes_from over the full 70k
        # node list costs ~350ms, so only the genuinely missing ids are added.
        # Done on host: at this size cupy's per-kernel launch overhead (~25ms
        # each) is far larger than the numpy equivalent (<1ms total).
        node_ids = self.nodes_df["node_id"].to_numpy()
        n_nodes = node_ids.size
        ep = self.edges_df[["source_id", "target_id"]].to_pandas()
        endpoints = np.concatenate([
            ep["source_id"].to_numpy(),
            ep["target_id"].to_numpy(),
        ])
        # __init__ relabels ids to 0..n-1, which lets bincount stand in for a
        # set difference. Fall back to np.isin if that ever stops holding.
        if node_ids[0] == 0 and node_ids[-1] == n_nodes - 1:
            missing = np.flatnonzero(np.bincount(endpoints, minlength=n_nodes) == 0)
        else:
            missing = node_ids[~np.isin(node_ids, endpoints)]
        if missing.size:
            G.add_nodes_from(missing.tolist())
        return G

    def _pagerank_phase_split(self, phase_count):
        G = self._build_nxcg_graph()
        scores = nx.pagerank(G)

        all_node_ids = self.nodes_df["node_id"].to_pandas().tolist()
        node_scores = pd.DataFrame(
            [{"node_id": nid, "score": scores.get(nid, 0.0)} for nid in all_node_ids]
        ).sort_values("score", ascending=False)

        ordered_ids = node_scores["node_id"].tolist()
        chunks = np.array_split(ordered_ids, phase_count)
        phases = [set(chunk.tolist()) for chunk in chunks]

        phases = self._refine_phases(phases)

        for i, phase in enumerate(phases):
            if not phase:
                print(f"Phase {i + 1}: 0 nodes (empty)")
                continue
            hi = node_scores[node_scores["node_id"].isin(phase)]["score"]
            self._vprint(
                f"Phase {i + 1}: {len(phase)} nodes  "
                f"(pagerank range {hi.min():.6f}–{hi.max():.6f}, "
                f"mean {hi.mean():.6f})"
            )
        return phases

    def _eigenvector_centrality_phase_split(self, phase_count):
        G = self._build_nxcg_graph()
        try:
            scores = nx.eigenvector_centrality(G, max_iter=1000)
        except nx.PowerIterationFailedConvergence:
            print(
                "Warning: eigenvector centrality failed to converge, falling back to PageRank"
            )
            return self._pagerank_phase_split(phase_count)

        all_node_ids = self.nodes_df["node_id"].to_pandas().tolist()
        node_scores = pd.DataFrame(
            [{"node_id": nid, "score": scores.get(nid, 0.0)} for nid in all_node_ids]
        ).sort_values("score", ascending=False)

        ordered_ids = node_scores["node_id"].tolist()
        chunks = np.array_split(ordered_ids, phase_count)
        phases = [set(chunk.tolist()) for chunk in chunks]

        phases = self._refine_phases(phases)

        for i, phase in enumerate(phases):
            if not phase:
                print(f"Phase {i + 1}: 0 nodes (empty)")
                continue
            hi = node_scores[node_scores["node_id"].isin(phase)]["score"]
            self._vprint(
                f"Phase {i + 1}: {len(phase)} nodes  "
                f"(eigenvector range {hi.min():.6f}–{hi.max():.6f}, "
                f"mean {hi.mean():.6f})"
            )
        return phases

    def _pca_priority_phase_split(
        self,
        phase_count,
        metrics: list[str] | None = None,
        domain_df: pd.DataFrame | None = None,
        domain_cols: list[str] | None = None,
        domain_weights: list[float] | None = None,
    ):
        from sklearn.decomposition import PCA

        t0 = time.time()

        def elapsed():
            return f"{(time.time() - t0)*1000:.0f}ms"

        vprint = self._vprint
        _w = 47
        print(f"\n─── Phase Split {'─' * (_w - len('Phase Split'))}")

        if metrics is None:
            metrics = ["degree_centrality", "pagerank", "eigenvector_centrality"]

        use_domain = domain_df is not None
        if use_domain:
            if domain_cols is None or domain_weights is None:
                raise ValueError(
                    "domain_cols and domain_weights must both be specified when domain_df is provided"
                )
            if len(domain_cols) != len(domain_weights):
                raise ValueError(
                    f"domain_cols ({len(domain_cols)}) and domain_weights ({len(domain_weights)}) must be the same length"
                )
            if any(w < 0 for w in domain_weights):
                raise ValueError("All domain_weights must be >= 0")
            total_domain_weight = sum(domain_weights)
            if total_domain_weight >= 1.0:
                raise ValueError(
                    f"Sum of domain_weights ({total_domain_weight:.2f}) must be < 1.0 to leave room for graph metrics"
                )
            if "node_id" not in domain_df.columns:
                raise ValueError("domain_df must have a 'node_id' column")
            for col in domain_cols:
                if col not in domain_df.columns:
                    raise ValueError(f"domain_df has no column '{col}'")
            graph_total_weight = 1.0 - total_domain_weight
            graph_metric_weight = graph_total_weight / len(metrics)

        n_nodes = len(self.nodes_df)
        metrics_str = ", ".join(metrics)
        print(f"  Nodes         | {n_nodes:,}  |  phases: {phase_count}")
        print(f"  Graph metrics | {metrics_str}")
        if use_domain:
            domain_str = "  ".join(f"{c}×{w}" for c, w in zip(domain_cols, domain_weights))
            print(f"  Domain        | {domain_str}  →  graph weight {graph_total_weight:.2f}/metric")

        # Keep node ids as a numpy array: .tolist() materialises 70k Python ints
        # that only get handed straight back to pandas.
        all_node_ids = self.nodes_df["node_id"].to_numpy()
        n = len(all_node_ids)
        score_df = pd.DataFrame({"node_id": all_node_ids})
        edges_pd = self.edges_df[["source_id", "target_id"]].to_pandas()

        if use_domain:
            vprint(f"[PCA] Merging domain features {domain_cols}... | {elapsed()}")
            score_df = score_df.merge(
                domain_df[["node_id"] + domain_cols], on="node_id", how="left"
            )
            for col in domain_cols:
                missing = score_df[col].isna().sum()
                if missing > 0:
                    print(
                        f"[PCA] WARNING: {missing:,} nodes missing '{col}', filling with 0"
                    )
                score_df[col] = score_df[col].fillna(0.0)
                vprint(
                    f"[PCA] '{col}' range=[{score_df[col].min():.4f}, {score_df[col].max():.4f}]"
                )
            vprint(f"[PCA] Domain merge done | {elapsed()}")

        # node ids are 0..n-1 after __init__ relabelling, so a metric result can
        # be scattered into a dense array by index rather than joined through
        # pandas' hash-based .map (which costs ~70ms per metric at 70k nodes).
        node_id_arr = score_df["node_id"].to_numpy()
        contiguous_ids = (
            node_id_arr.size == n
            and node_id_arr[0] == 0
            and node_id_arr[-1] == n - 1
            and np.array_equal(node_id_arr, np.arange(n))
        )

        def scores_to_column(scores):
            if not contiguous_ids:
                return score_df["node_id"].map(scores).fillna(0.0).to_numpy()
            out = np.zeros(n, dtype=np.float64)
            keys = np.fromiter(scores.keys(), dtype=np.int64, count=len(scores))
            vals = np.fromiter(scores.values(), dtype=np.float64, count=len(scores))
            in_range = (keys >= 0) & (keys < n)
            out[keys[in_range]] = vals[in_range]
            return out

        # Native-cuGraph fast paths. Going through nx_cugraph costs ~300ms to
        # build its graph wrapper plus ~140ms for pagerank; the cuGraph calls
        # below do the same work in ~100ms total. Only metrics without a fast
        # path fall back to networkx, and the nxcg graph is then built lazily so
        # a run that needs none never pays for it.
        _cg_native = {"pagerank", "eigenvector_centrality", "katz_centrality"}

        def cg_graph():
            if getattr(self, "_pca_cg_graph", None) is None:
                CG = cg.Graph()
                CG.from_cudf_edgelist(
                    self.edges_df[["source_id", "target_id"]],
                    source="source_id", destination="target_id",
                )
                self._pca_cg_graph = CG
            return self._pca_cg_graph

        def cg_result_to_column(df, value_col, fill=0.0):
            """cuGraph returns one row per vertex present in the edge list, so
            isolates are absent from the result.

            `fill` is what those isolates get. For pagerank networkx assigns them
            the teleport floor (1-alpha)/n rather than 0; matching that keeps the
            composite ordering consistent with the pre-cuGraph implementation.
            """
            out = np.full(n, fill, dtype=np.float64)
            v = df["vertex"].to_numpy()
            vals = df[value_col].to_numpy().astype(np.float64)
            in_range = (v >= 0) & (v < n)
            out[v[in_range]] = vals[in_range]
            return out

        G = None
        failed = []
        for metric in list(metrics):
            # degree_centrality is degree/(n-1) by definition; computing it as a
            # GPU bincount avoids a full networkx pass and the dict it returns.
            if metric == "degree_centrality" and contiguous_ids:
                vprint(f"[PCA] Computing {metric} (bincount)... | {elapsed()}")
                deg = np.bincount(
                    np.concatenate([
                        edges_pd["source_id"].to_numpy(),
                        edges_pd["target_id"].to_numpy(),
                    ]),
                    minlength=n,
                ).astype(np.float64)
                score_df[metric] = deg / max(n - 1, 1)
                vprint(
                    f"[PCA] {metric} done. range=[{score_df[metric].min():.6f}, "
                    f"{score_df[metric].max():.6f}] | {elapsed()}"
                )
                continue

            if metric in _cg_native and contiguous_ids:
                vprint(f"[PCA] Computing {metric} (cugraph)... | {elapsed()}")
                try:
                    fill = 0.0
                    if metric == "pagerank":
                        # cuGraph's default tol (1e-05) is kept: matching
                        # networkx's 1e-06 measured no change in the resulting
                        # split, and 1e-07 fails to converge on this graph.
                        res = cg.pagerank(cg_graph())
                        col = "pagerank"
                        # networkx gives isolates the teleport floor, not 0.
                        fill = (1.0 - 0.85) / n
                    elif metric == "eigenvector_centrality":
                        res = cg.eigenvector_centrality(cg_graph())
                        col = "eigenvector_centrality"
                    else:
                        res = cg.katz_centrality(cg_graph())
                        col = "katz_centrality"
                    if col not in res.columns:
                        col = [c for c in res.columns if c != "vertex"][0]
                    score_df[metric] = cg_result_to_column(res, col, fill=fill)
                    vprint(
                        f"[PCA] {metric} done. range=[{score_df[metric].min():.6f}, "
                        f"{score_df[metric].max():.6f}] | {elapsed()}"
                    )
                    continue
                except Exception as e:
                    # Fall through to the networkx path rather than dropping the
                    # metric: a cuGraph-specific failure should not silently
                    # change which features the PCA sees.
                    vprint(f"[PCA] cugraph {metric} failed ({str(e)[:60]}), "
                           f"falling back to networkx | {elapsed()}")

            fn = getattr(nx, metric, None)
            if fn is None:
                print(f"  WARNING       | nx.{metric} not found, skipping")
                failed.append(metric)
                continue
            vprint(f"[PCA] Computing nx.{metric}... | {elapsed()}")
            if G is None:
                vprint(f"[PCA] Building nxcg graph (needed by {metric})... | {elapsed()}")
                G = self._build_nxcg_graph()
                vprint(f"[PCA] nxcg graph built | {elapsed()}")
            try:
                scores = fn(G)
            except nx.PowerIterationFailedConvergence:
                print(f"  WARNING       | nx.{metric} failed to converge, skipping")
                failed.append(metric)
                continue
            except Exception as e:
                err_str = str(e)
                if "bad_alloc" in err_str or "out_of_memory" in err_str or "MemoryError" in err_str:
                    reason = "out of GPU memory"
                else:
                    reason = err_str[:80]
                print(f"  WARNING       | nx.{metric} skipped ({reason})")
                failed.append(metric)
                continue
            score_df[metric] = scores_to_column(scores)
            vprint(
                f"[PCA] {metric} done. range=[{score_df[metric].min():.6f}, "
                f"{score_df[metric].max():.6f}] | {elapsed()}"
            )

        # These graphs are no longer needed; on a small card they are a large
        # chunk of VRAM that would otherwise be held until this function returns.
        # _free_gpu() runs a full gc.collect() (~150ms at this size), so only pay
        # for it when a graph was actually built.
        had_graph = G is not None or getattr(self, "_pca_cg_graph", None) is not None
        G = None
        self._pca_cg_graph = None
        if had_graph:
            self._free_gpu()

        metrics = [m for m in metrics if m not in failed]

        if len(metrics) == 0:
            raise ValueError("No metrics available for PCA phase split")

        all_features = metrics + (domain_cols if use_domain else [])
        vprint(f"[PCA] Active features: {all_features} | {elapsed()}")

        vprint(f"[PCA] Ranking and normalizing features... | {elapsed()}")
        for f in all_features:
            score_df[f"rank_{f}"] = score_df[f].rank(ascending=False, method="average")
            score_df[f"norm_{f}"] = score_df[f"rank_{f}"] / n
            vprint(
                f"[PCA]   norm_{f}: range=[{score_df[f'norm_{f}'].min():.4f}, {score_df[f'norm_{f}'].max():.4f}]"
            )

        if len(all_features) == 1:
            vprint(f"[PCA] Only 1 feature — sorting directly | {elapsed()}")
            score_df = score_df.sort_values(f"norm_{all_features[0]}", ascending=True)
            ordered_ids = score_df["node_id"].tolist()
        else:
            vprint(f"[PCA] Stage 1 — PCA on graph metrics {metrics}... | {elapsed()}")
            graph_matrix = score_df[[f"norm_{m}" for m in metrics]].values
            pca = PCA(n_components=1)
            pc1_graph = pca.fit_transform(graph_matrix).flatten()

            explained = pca.explained_variance_ratio_[0]
            loadings = {
                m: round(float(v), 4) for m, v in zip(metrics, pca.components_[0])
            }
            loadings_str = "  ".join(f"{m} {v:+.3f}" for m, v in loadings.items())
            print(f"  Explained var | {explained:.3f}")
            print(f"  PC1 loadings  | {loadings_str}")
            if explained < 0.6:
                print(f"  WARNING       | low explained variance ({explained:.3f}) — metrics may conflict")

            mean_graph_rank = graph_matrix.mean(axis=1)
            corr = np.corrcoef(pc1_graph, mean_graph_rank)[0, 1]
            vprint(f"[PCA] PC1 vs mean graph rank correlation: {corr:.4f}")
            if corr < 0:
                vprint(f"[PCA] Flipping PC1 direction")
                pc1_graph = -pc1_graph

            pc1_min, pc1_max = pc1_graph.min(), pc1_graph.max()
            pc1_norm = (pc1_graph - pc1_min) / (pc1_max - pc1_min + 1e-10)
            score_df["pc1_graph"] = pc1_norm

            if use_domain:
                vprint(f"[PCA] Stage 2 — weighted sum: graph*{graph_total_weight:.2f} + domain | {elapsed()}")
                composite = pc1_norm * graph_total_weight
                for col, w in zip(domain_cols, domain_weights):
                    composite = composite + score_df[f"norm_{col}"].values * w
                    vprint(f"[PCA]   + norm_{col} * {w:.2f}")
            else:
                composite = pc1_norm

            score_df["pc1"] = composite
            print(f"  Composite     | [{composite.min():.4f}, {composite.max():.4f}]")
            score_df = score_df.sort_values("pc1", ascending=True)
            ordered_ids = score_df["node_id"].tolist()

        chunks = np.array_split(ordered_ids, phase_count)
        phases = [set(chunk.tolist()) for chunk in chunks]

        vprint(f"[PCA] Building adjacency ({len(edges_pd):,} edges)... | {elapsed()}")
        phases = self._refine_phases(phases)

        if (
            hasattr(self.spec, "max_interphase_edges")
            and self.spec.max_interphase_edges
        ):
            score_col = (
                "pc1" if "pc1" in score_df.columns else f"norm_{all_features[0]}"
            )
            phases = self._enforce_interphase_edge_budget(
                phases=phases,
                max_interphase_edges=self.spec.max_interphase_edges,
                score_df=score_df,
                score_col=score_col,
            )

        print()
        for i, phase in enumerate(phases):
            if not phase:
                print(f"  Phase {i + 1}      | 0 nodes (empty)")
                continue
            phase_scores = score_df[score_df["node_id"].isin(phase)]
            if "pc1" in score_df.columns:
                pc1_vals = phase_scores["pc1"]
                print(
                    f"  Phase {i + 1}      | {len(phase):,} nodes  "
                    f"composite {pc1_vals.min():.3f}–{pc1_vals.max():.3f}  "
                    f"mean {pc1_vals.mean():.3f}"
                )
            else:
                vals = phase_scores[f"norm_{all_features[0]}"]
                print(
                    f"  Phase {i + 1}      | {len(phase):,} nodes  "
                    f"score {vals.min():.3f}–{vals.max():.3f}"
                )

        feature_cols = [c for c in all_features if c in score_df.columns]
        if feature_cols:
            col_means = {
                col: [
                    score_df[score_df["node_id"].isin(phase)][col].mean()
                    if phase else float("nan")
                    for phase in phases
                ]
                for col in feature_cols
            }
            use_sci = {
                col: any(0 < abs(v) < 0.01 for v in col_means[col] if v == v)
                for col in feature_cols
            }
            print(f"\n  Average features per phase:")
            header = f"  {'Feature':<30}" + "".join(f"  {'Phase '+str(i+1):>12}" for i in range(len(phases)))
            print(header)
            print("  " + "-" * (30 + 14 * len(phases)))
            for col in feature_cols:
                row = f"  {col:<30}"
                for mean in col_means[col]:
                    if mean != mean:
                        row += f"  {'nan':>12}"
                    elif use_sci[col]:
                        row += f"  {mean:>12.4e}"
                    else:
                        row += f"  {mean:>12.4f}"
                print(row)
            print()

        print(f"\n  Phase split   | {elapsed()} total{_ts()}")
        self._node_composite_scores = (
            score_df[["node_id", "pc1"]].copy()
            if "pc1" in score_df.columns
            else score_df[["node_id", f"norm_{all_features[0]}"]].rename(
                columns={f"norm_{all_features[0]}": "pc1"}
            )
        )
        drop_cols = [c for c in score_df.columns if c.startswith("rank_") or c.startswith("norm_")]
        self._node_score_df = score_df.drop(columns=drop_cols).copy()
        return phases

    def _enforce_interphase_edge_budget(
        self,
        phases: list[set],
        max_interphase_edges: int,
        score_df: pd.DataFrame,
        score_col: str = "pc1",
        max_iterations: int = 50,
    ) -> list[set]:
        edges_pd = self.edges_df[["source_id", "target_id"]].to_pandas()

        adj = {}
        for row in edges_pd.itertuples(index=False):
            adj.setdefault(row.source_id, []).append(row.target_id)
            adj.setdefault(row.target_id, []).append(row.source_id)

        node_to_phase = {}
        for i, phase in enumerate(phases):
            for node in phase:
                node_to_phase[node] = i

        score_lookup = (
            dict(zip(score_df["node_id"], score_df[score_col]))
            if score_col in score_df.columns
            else {}
        )

        def count_interphase_edges(phase_index):
            count = 0
            for node in phases[phase_index]:
                for nb in adj.get(node, []):
                    if node_to_phase.get(nb) != phase_index:
                        count += 1
            return count

        def node_interphase_contribution(node, phase_index):
            return sum(
                1 for nb in adj.get(node, []) if node_to_phase.get(nb) != phase_index
            )

        def node_interphase_contribution_if_moved(node, target_phase):
            return sum(
                1 for nb in adj.get(node, []) if node_to_phase.get(nb) != target_phase
            )

        n_phases = len(phases)
        print(f"  Budget        | enforcing max_interphase_edges={max_interphase_edges}")

        for iteration in range(max_iterations):
            interphase_counts = [count_interphase_edges(i) for i in range(n_phases)]
            self._vprint(
                f"[Budget] Iteration {iteration + 1}: inter-phase edges per phase = {interphase_counts}"
            )

            over_budget = [
                (i, c)
                for i, c in enumerate(interphase_counts)
                if c > max_interphase_edges
            ]
            if not over_budget:
                print(f"  Budget        | all phases within budget ({iteration + 1} iterations)")
                break

            moved_nodes = set()
            total_moves = 0

            over_budget.sort(key=lambda x: -x[1])
            for phase_idx, _ in over_budget:
                candidates = []
                for node in list(phases[phase_idx]):
                    if node in moved_nodes:
                        continue
                    current = node_interphase_contribution(node, phase_idx)
                    best_gain = 0
                    best_target = None
                    for target in range(n_phases):
                        if target == phase_idx:
                            continue
                        if abs(target - phase_idx) > 1:
                            continue
                        new = node_interphase_contribution_if_moved(node, target)
                        gain = current - new
                        if gain > best_gain:
                            best_gain = gain
                            best_target = target
                    if best_gain > 0 and best_target is not None:
                        candidates.append((best_gain, node, best_target))

                candidates.sort(key=lambda x: -x[0])
                for gain, node, target in candidates:
                    if node in moved_nodes:
                        continue
                    phases[phase_idx].discard(node)
                    phases[target].add(node)
                    node_to_phase[node] = target
                    moved_nodes.add(node)
                    total_moves += 1

            self._vprint(f"[Budget] Iteration {iteration + 1}: moved {total_moves} nodes")

            if total_moves == 0:
                print(f"  Budget        | no improving moves, stopped at iteration {iteration + 1}")
                break
        else:
            final_counts = [count_interphase_edges(i) for i in range(n_phases)]
            print(
                f"  WARNING       | budget hit max_iterations={max_iterations}, "
                f"final counts={final_counts}"
            )

        return phases

    def _phase_split(self, phase_count):
        if self.spec.priority_mode.startswith("degree_centrality"):
            return self._degree_centrality_phase_split(phase_count)
        elif self.spec.priority_mode == "pagerank":
            return self._pagerank_phase_split(phase_count)
        elif self.spec.priority_mode == "eigenvector_centrality":
            return self._eigenvector_centrality_phase_split(phase_count)
        elif self.spec.priority_mode in ("pca",) or self.spec.priority_mode.startswith("pca:"):
            chosen = None
            if self.spec.priority_mode.startswith("pca:"):
                chosen = self.spec.priority_mode.split(":", 1)[1].split(",")
            return self._pca_phase_split_overlapped(
                phase_count,
                metrics=self._pca_metrics or chosen,
                domain_df=self._nodes_pd if self._domain_cols else None,
                domain_cols=self._domain_cols,
                domain_weights=self._domain_weights,
            )
        else:
            return self._random_phase_split(phase_count)

    def _pca_phase_split_overlapped(
        self,
        phase_count,
        metrics=None,
        domain_df=None,
        domain_cols=None,
        domain_weights=None,
    ):
        import threading

        # Default: compute the real PCA split before anything renders, so phase 1
        # is genuinely PCA-ordered. The overlap path below trades that away for a
        # faster first paint and must be requested explicitly.
        if not self.spec.overlap_prelim_split or self.spec.phase_mode == "parallel":
            phases = self._pca_priority_phase_split(
                phase_count,
                metrics=metrics,
                domain_df=domain_df,
                domain_cols=domain_cols,
                domain_weights=domain_weights,
            )
            self._phases = phases
            return phases

        # Fast degree-ranked split so FA2 phase 1 can start immediately.
        # PCA produces the real split for phases 2+.
        print("  WARNING       | overlap_prelim_split: phase 1 uses a DEGREE-rank "
              "split, not PCA.")
        print("                | first-render numbers from this run are not the "
              "PCA method's.")
        fast_phases = self._degree_rank_split_fast(phase_count)
        self._pca_phases_ready = threading.Event()
        self._phase1_done = threading.Event()
        self._pca_phases_result = None

        def _run_pca():
            # Defer to phase 1 FA2 so the two do not contend for the GPU (running
            # them concurrently measured 2.4x slower for phase 1). Bounded so a
            # failed phase 1 cannot strand this thread.
            self._phase1_done.wait(timeout=300)
            cp.cuda.Device(0).use()
            result = self._pca_priority_phase_split(
                phase_count,
                metrics=metrics,
                domain_df=domain_df,
                domain_cols=domain_cols,
                domain_weights=domain_weights,
            )
            self._pca_phases_result = result
            self._pca_phases_ready.set()

        t = threading.Thread(target=_run_pca, daemon=True)
        t.start()
        self._pca_thread = t

        # Return the fast split immediately so phase 1 starts now.
        print("  Phase split   | degree-rank split ready, PCA deferred to phases 2+")
        return fast_phases

    def _build_adjacency(self) -> dict:
        edges_pd = self.edges_df[["source_id", "target_id"]].to_pandas()
        src = edges_pd["source_id"].values
        dst = edges_pd["target_id"].values
        # Build both directions at once, then group
        both_src = np.concatenate([src, dst])
        both_dst = np.concatenate([dst, src])
        df = pd.DataFrame({"s": both_src, "d": both_dst})
        grouped = df.groupby("s")["d"].apply(list)
        adjacency = grouped.to_dict()
        # Ensure all nodes (including isolates) are present
        for node in self.nodes_df["node_id"].to_pandas():
            if node not in adjacency:
                adjacency[int(node)] = []
        return adjacency

    def _make_vertex_mass(
        self, node_ids_sorted, score_lookup: dict | None
    ) -> cudf.DataFrame | None:
        """node_ids_sorted may be a sorted cupy array or a Python sequence.
        The score lookup is done on-device via searchsorted."""
        if score_lookup is None:
            return None

        nids = (node_ids_sorted if isinstance(node_ids_sorted, cp.ndarray)
                else cp.array(node_ids_sorted, dtype=cp.int64))

        cached = self.__dict__.get("_score_lookup_gpu")
        if cached is None or cached[0] is not score_lookup:
            keys = np.fromiter(score_lookup.keys(), dtype=np.int64, count=len(score_lookup))
            vals = np.fromiter(score_lookup.values(), dtype=np.float32, count=len(score_lookup))
            sorter = np.argsort(keys)
            cached = (score_lookup, cp.asarray(keys[sorter]), cp.asarray(vals[sorter]))
            self._score_lookup_gpu = cached
        _, keys_sorted, vals_sorted = cached

        idx = cp.clip(cp.searchsorted(keys_sorted, nids), 0, keys_sorted.size - 1)
        raw = cp.where(keys_sorted[idx] == nids, vals_sorted[idx], cp.float32(0.5))

        priority = cp.float32(1.0) - raw
        min_mass = cp.float32(self.spec.mass_min)
        max_mass = cp.float32(self.spec.mass_max)
        mass = (min_mass + priority * (max_mass - min_mass)).astype(cp.float32)

        return cudf.DataFrame(
            {"vertex": cp.arange(int(nids.size), dtype=cp.int64), "mass": mass}
        )

    @staticmethod
    def _append_metrics_to_json(result: dict, path: str):
        p = Path(path)
        with open(p, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.seek(0)
                content = f.read()
                existing = json.loads(content) if content.strip() else []
                existing.append(result)
                f.seek(0)
                f.truncate()
                json.dump(existing, f, indent=2)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def save_metrics(self, result: dict, output_path: str):
        self._append_metrics_to_json(result, output_path)
        print(f"  Saved to {output_path}")

