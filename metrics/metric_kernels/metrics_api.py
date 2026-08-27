from __future__ import annotations

import ctypes
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_LIB_PATH = Path(__file__).parent / "libmetrics.so"

_c_i32p = ctypes.POINTER(ctypes.c_int32)
_c_i64p = ctypes.POINTER(ctypes.c_int64)
_c_f32p = ctypes.POINTER(ctypes.c_float)
_c_f64p = ctypes.POINTER(ctypes.c_double)
_c_u32p = ctypes.POINTER(ctypes.c_uint32)
_c_u64p = ctypes.POINTER(ctypes.c_uint64)
_c_void = ctypes.c_void_p

def _load_lib():
    if not _LIB_PATH.exists():
        raise RuntimeError(
            f"{_LIB_PATH.name} not found. Run ./build.sh in {_LIB_PATH.parent}"
        )
    lib = ctypes.CDLL(str(_LIB_PATH))

    for suf in ("f32", "f64"):
        getattr(lib, f"launch_edge_length_stats_{suf}").argtypes = [
            _c_void, _c_void, _c_void, _c_void,
            ctypes.c_int64, _c_void, _c_void, _c_void,
        ]
        getattr(lib, f"launch_angular_resolution_{suf}").argtypes = [
            _c_void, _c_void, _c_void, _c_void,
            ctypes.c_int64, _c_void, _c_void, _c_void,
        ]
        getattr(lib, f"launch_crossing_angle_{suf}").argtypes = [
            _c_void, _c_void, _c_void, _c_void, _c_void, _c_void,
            ctypes.c_int64, ctypes.c_double,
            _c_void, _c_void, _c_void, _c_void,
        ]
        getattr(lib, f"launch_stress_{suf}").argtypes = [
            _c_void, _c_void, _c_void, _c_void, _c_void,
            ctypes.c_int64, ctypes.c_double, _c_void, _c_void, _c_void,
        ]
        getattr(lib, f"launch_node_occlusion_{suf}").argtypes = [
            _c_void, _c_void, _c_void, _c_void, ctypes.c_int64,
            _c_void, _c_void,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int32, ctypes.c_int32, _c_void, _c_void,
        ]
        getattr(lib, f"launch_neighborhood_preservation_{suf}").argtypes = [
            _c_void, _c_void, _c_void, _c_void, _c_void,
            ctypes.c_int64, ctypes.c_int32, _c_void, _c_void,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int64,
            _c_void, _c_void, _c_void,
        ]
        getattr(lib, f"launch_grid_count_{suf}").argtypes = [
            _c_void, _c_void, ctypes.c_int64,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int32, ctypes.c_int32, _c_void, _c_void, _c_void,
        ]

    lib.launch_grid_scatter.argtypes = [
        _c_void, ctypes.c_int64, _c_void, _c_void, _c_void, _c_void,
    ]
    lib.last_cuda_error.restype = ctypes.c_char_p
    return lib

@dataclass
class Topology:

    n_nodes: int
    edge_src: np.ndarray
    edge_dst: np.ndarray
    adj_offsets: np.ndarray
    adj_data: np.ndarray
    adj_list: list = field(repr=False, default=None)

    @classmethod
    def build(cls, node_ids, edge_src_ids, edge_dst_ids):
        node_ids = np.asarray(node_ids)
        n = len(node_ids)

        order = np.argsort(node_ids, kind="stable")
        sorted_ids = node_ids[order]

        def to_local(a):
            a = np.asarray(a)
            pos = np.searchsorted(sorted_ids, a)
            pos = np.clip(pos, 0, n - 1)
            ok = sorted_ids[pos] == a
            return order[pos], ok

        s_loc, s_ok = to_local(edge_src_ids)
        d_loc, d_ok = to_local(edge_dst_ids)
        keep = s_ok & d_ok

        es = s_loc[keep].astype(np.int32)
        ed = d_loc[keep].astype(np.int32)

        u = np.concatenate([es, ed])
        v = np.concatenate([ed, es])
        srt = np.argsort(u, kind="stable")
        adj_data = v[srt].astype(np.int32)
        counts = np.bincount(u, minlength=n)
        adj_offsets = np.zeros(n + 1, dtype=np.int64)
        adj_offsets[1:] = np.cumsum(counts)

        adj_list = [[] for _ in range(n)]
        for a, b in zip(es.tolist(), ed.tolist()):
            adj_list[a].append(b)
            adj_list[b].append(a)

        return cls(n, es, ed, adj_offsets, adj_data, adj_list)

class Reference:

    def __init__(self, topo: Topology):
        self.topo = topo

    def edge_length_uniformity(self, pos):
        t = self.topo
        if len(t.edge_src) == 0:
            return dict(score=1.0, mean_edge_length=0.0, std_edge_length=0.0,
                        coefficient_of_variation=0.0)
        lengths = np.linalg.norm(pos[t.edge_dst] - pos[t.edge_src], axis=1)
        mean_len = float(np.mean(lengths))
        std_len = float(np.std(lengths))
        cv = std_len / mean_len if mean_len > 0 else 0.0
        return dict(
            score=float(np.exp(-cv)),
            mean_edge_length=mean_len,
            std_edge_length=std_len,
            coefficient_of_variation=cv,
        )

    def angular_resolution(self, pos):
        t = self.topo
        N = t.n_nodes
        neighbors = [[] for _ in range(N)]
        for s, d in zip(t.edge_src.tolist(), t.edge_dst.tolist()):
            if 0 <= s < N and 0 <= d < N:
                neighbors[s].append(d)
                neighbors[d].append(s)

        node_scores = []
        for node_idx in range(N):
            nbrs = neighbors[node_idx]
            if len(nbrs) < 2:
                continue
            origin = pos[node_idx]
            angles = []
            for nbr in nbrs:
                diff = pos[nbr] - origin
                if np.linalg.norm(diff) >= 1e-10:
                    angles.append(math.atan2(diff[1], diff[0]))
            if len(angles) < 2:
                continue
            angles.sort()
            diffs = [angles[(k + 1) % len(angles)] - angles[k]
                     for k in range(len(angles))]

            diffs[-1] = (2 * math.pi + angles[0]) - angles[-1]
            min_angle = min(abs(d) for d in diffs)

            ideal = 2 * math.pi / len(nbrs)
            node_scores.append(min(1.0, min_angle / ideal))

        return dict(
            score=float(np.mean(node_scores)) if node_scores else 1.0,
            nodes_evaluated=len(node_scores),
        )

    def crossing_angle(self, pos, i_idx, j_idx, ideal_angle=70.0):
        t = self.topo
        edges_arr = np.stack([t.edge_src, t.edge_dst], axis=1).astype(np.int64)

        s1 = edges_arr[i_idx, 0]; t1 = edges_arr[i_idx, 1]
        s2 = edges_arr[j_idx, 0]; t2 = edges_arr[j_idx, 1]

        keep = (s1 != s2) & (s1 != t2) & (t1 != s2) & (t1 != t2)
        if not keep.any():
            return dict(score=1.0, crossings_found=0, score_count=0)
        s1, t1, s2, t2 = s1[keep], t1[keep], s2[keep], t2[keep]

        p1 = pos[s1]; p2 = pos[t1]; p3 = pos[s2]; p4 = pos[t2]
        d1 = p2 - p1
        d2 = p4 - p3

        cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        ok = np.abs(cross) >= 1e-10
        if not ok.any():
            return dict(score=1.0, crossings_found=0, score_count=0)

        safe = np.where(ok, cross, 1.0)
        dx = p3[:, 0] - p1[:, 0]
        dy = p3[:, 1] - p1[:, 1]
        tt = (dx * d2[:, 1] - dy * d2[:, 0]) / safe
        uu = (dx * d1[:, 1] - dy * d1[:, 0]) / safe

        eps = 1e-6
        hit = ok & (tt > eps) & (tt < 1 - eps) & (uu > eps) & (uu < 1 - eps)
        n_cross = int(hit.sum())
        if n_cross == 0:
            return dict(score=1.0, crossings_found=0, score_count=0)

        a = d1[hit]; b = d2[hit]
        na = np.linalg.norm(a, axis=1)
        nb = np.linalg.norm(b, axis=1)
        good = (na >= 1e-10) & (nb >= 1e-10)
        if not good.any():
            return dict(score=1.0, crossings_found=n_cross, score_count=0)
        a, b, na, nb = a[good], b[good], na[good], nb[good]

        cos_a = np.clip(np.abs((a * b).sum(axis=1)) / (na * nb), 0.0, 1.0)
        ang = np.degrees(np.arccos(cos_a))
        ang = np.minimum(ang, 180.0 - ang)
        scores = np.maximum(0.0, 1.0 - np.abs(ang - ideal_angle) / ideal_angle)

        return dict(
            score=float(scores.mean()),
            crossings_found=n_cross,
            score_count=int(scores.size),
        )

    def stress(self, pos, pairs, layout_scale):
        src, dst, g = pairs
        if len(src) == 0:
            return dict(score=1.0, normalised_stress=0.0, pairs_evaluated=0)

        d_layout = np.linalg.norm(pos[dst] - pos[src], axis=1) / layout_scale
        contrib = (d_layout - g) ** 2 / (g ** 2)
        stress_sum = float(contrib.sum())
        n = int(len(src))
        normalised = stress_sum / n
        return dict(
            score=1.0 / (1.0 + normalised),
            normalised_stress=normalised,
            pairs_evaluated=n,
        )

    def layout_scale(self, pos):
        t = self.topo
        if len(t.edge_src) == 0:
            return None
        return float(np.mean(np.linalg.norm(pos[t.edge_dst] - pos[t.edge_src], axis=1)))

    def node_occlusion(self, pos, sample_idx, radii):
        from scipy.spatial import cKDTree
        tree = cKDTree(pos)
        qr = 4.0 * radii[sample_idx]
        counts = tree.query_ball_point(pos[sample_idx], r=qr, return_length=True)
        occ = int((counts > 1).sum())
        return dict(
            score=1.0 - occ / len(sample_idx),
            occluded_nodes=occ,
            total_nodes=int(len(sample_idx)),
        )

    def kth_distance_ties(self, pos, sample_idx, k=10):
        from scipy.spatial import cKDTree
        N = self.topo.n_nodes
        want = min(k + 2, N)
        tree = cKDTree(pos)
        d, _ = tree.query(pos[sample_idx], k=want)
        d = np.atleast_2d(d)
        if d.shape[1] < k + 2:
            return 0
        return int((np.abs(d[:, k] - d[:, k + 1]) <= 1e-12).sum())

    def neighborhood_preservation(self, pos, sample_idx, k=10):
        from scipy.spatial import cKDTree
        t = self.topo
        adj = t.adj_list
        N = t.n_nodes
        tree = cKDTree(pos)
        k_spatial = min(k + 1, N)

        def bfs_k_neighbors(src, k):
            visited = {src}
            queue = deque([(src, 0)])
            result = []
            while queue and len(result) < k:
                u, depth = queue.popleft()
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        result.append(v)
                        if len(result) < k:
                            queue.append((v, depth + 1))
            return set(result[:k])

        scores = []
        for idx in sample_idx.tolist():
            topo_nbrs = bfs_k_neighbors(idx, k)
            if not topo_nbrs:
                continue
            _, sp = tree.query(pos[idx], k=k_spatial)
            spatial_nbrs = set(int(i) for i in np.atleast_1d(sp) if int(i) != idx)
            topo_k = set(list(topo_nbrs)[:k])
            spatial_k = set(list(spatial_nbrs)[:k])
            inter = len(topo_k & spatial_k)
            uni = len(topo_k | spatial_k)
            scores.append(inter / uni if uni > 0 else 0.0)

        return dict(
            score=float(np.mean(scores)) if scores else 0.0,
            nodes_evaluated=len(scores),
        )

def build_stress_pairs(topo: Topology, sample_nodes=1000, max_hops=5,
                       max_destinations=1000, seed=42):
    adj = topo.adj_list
    N = topo.n_nodes
    rng = np.random.default_rng(seed)
    sample_size = min(sample_nodes, N)
    sources = rng.choice(N, size=sample_size, replace=False).tolist()

    src_out, dst_out, g_out = [], [], []

    for src in sources:
        dist = {src: 0}
        queue = deque([(src, 0)])
        while queue:
            u, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for v in adj[u]:
                if v not in dist:
                    dist[v] = depth + 1
                    queue.append((v, dist[v]))

        destinations = [(d, gd) for d, gd in dist.items() if d != src and gd > 0]
        if len(destinations) > max_destinations:
            pick = rng.choice(len(destinations), size=max_destinations, replace=False)
            destinations = [destinations[i] for i in pick]

        for dst, gd in destinations:
            if dst <= src:
                continue
            src_out.append(src)
            dst_out.append(dst)
            g_out.append(gd)

    return (
        np.asarray(src_out, dtype=np.int32),
        np.asarray(dst_out, dtype=np.int32),
        np.asarray(g_out, dtype=np.float32),
    )

def build_topo_neighbors(topo: Topology, sample_idx, k=10):
    adj = topo.adj_list
    n = len(sample_idx)
    out = np.full((n, k), -1, dtype=np.int32)
    counts = np.zeros(n, dtype=np.int32)

    for row, idx in enumerate(sample_idx.tolist()):
        visited = {idx}
        queue = deque([(idx, 0)])
        result = []
        while queue and len(result) < k:
            u, depth = queue.popleft()
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    result.append(v)
                    if len(result) < k:
                        queue.append((v, depth + 1))
        res = result[:k]
        out[row, :len(res)] = res
        counts[row] = len(res)

    return out, counts

def crossing_sample(n_edges, sample_size, seed=42):
    total_pairs = n_edges * (n_edges - 1) // 2
    if sample_size >= total_pairs:
        i_idx, j_idx = np.triu_indices(n_edges, k=1)
        return i_idx.astype(np.int64), j_idx.astype(np.int64), True
    r = np.random.default_rng(seed)
    i_idx = r.integers(0, n_edges, size=sample_size)
    j_idx = r.integers(0, n_edges, size=sample_size)
    m = i_idx != j_idx
    return i_idx[m].astype(np.int64), j_idx[m].astype(np.int64), False

class CudaMetrics:

    def __init__(self, topo: Topology, dtype=np.float64):
        import cupy as cp
        self.cp = cp
        self.lib = _load_lib()
        self.topo = topo
        self.dtype = np.dtype(dtype)
        self.suf = "f32" if self.dtype == np.float32 else "f64"

        self.d_edge_src = cp.asarray(topo.edge_src)
        self.d_edge_dst = cp.asarray(topo.edge_dst)
        self.d_adj_off = cp.asarray(topo.adj_offsets)
        self.d_adj_data = cp.asarray(topo.adj_data)

        self._grid = None

    @staticmethod
    def _ptr(arr):
        return ctypes.c_void_p(arr.data.ptr)

    def _fn(self, base):
        return getattr(self.lib, f"launch_{base}_{self.suf}")

    def _check(self):
        self.cp.cuda.Stream.null.synchronize()
        err = self.lib.last_cuda_error()
        if err:
            raise RuntimeError(f"CUDA error: {err.decode()}")

    def upload_positions(self, pos):
        cp = self.cp
        pos = np.ascontiguousarray(pos, dtype=self.dtype)
        self.d_x = cp.asarray(pos[:, 0])
        self.d_y = cp.asarray(pos[:, 1])
        return self

    def _zeros_acc(self, n=1, kind="f8"):
        return self.cp.zeros(n, dtype=kind)

    def edge_length_uniformity(self):
        cp = self.cp
        osum = self._zeros_acc()
        osq = self._zeros_acc()
        self._fn("edge_length_stats")(
            self._ptr(self.d_x), self._ptr(self.d_y),
            self._ptr(self.d_edge_src), self._ptr(self.d_edge_dst),
            ctypes.c_int64(len(self.topo.edge_src)),
            self._ptr(osum), self._ptr(osq), None,
        )
        self._check()

        E = len(self.topo.edge_src)
        if E == 0:
            return dict(score=1.0, mean_edge_length=0.0, std_edge_length=0.0,
                        coefficient_of_variation=0.0)
        s = float(osum[0]); sq = float(osq[0])
        mean_len = s / E

        var = max(0.0, sq / E - mean_len * mean_len)
        std_len = math.sqrt(var)
        cv = std_len / mean_len if mean_len > 0 else 0.0
        return dict(
            score=float(np.exp(-cv)),
            mean_edge_length=mean_len,
            std_edge_length=std_len,
            coefficient_of_variation=cv,
        )

    def layout_scale(self):
        return self.edge_length_uniformity()["mean_edge_length"]

    def angular_resolution(self):
        osum = self._zeros_acc()
        ocnt = self._zeros_acc(kind="u8")
        self._fn("angular_resolution")(
            self._ptr(self.d_x), self._ptr(self.d_y),
            self._ptr(self.d_adj_off), self._ptr(self.d_adj_data),
            ctypes.c_int64(self.topo.n_nodes),
            self._ptr(osum), self._ptr(ocnt), None,
        )
        self._check()
        n = int(ocnt[0])
        return dict(
            score=float(osum[0]) / n if n else 1.0,
            nodes_evaluated=n,
        )

    def upload_crossing_sample(self, i_idx, j_idx):
        cp = self.cp
        self.d_i_idx = cp.asarray(np.ascontiguousarray(i_idx, dtype=np.int64))
        self.d_j_idx = cp.asarray(np.ascontiguousarray(j_idx, dtype=np.int64))
        self.n_pairs_cross = len(i_idx)
        return self

    def crossing_angle(self, ideal_angle=70.0):
        osum = self._zeros_acc()
        oscnt = self._zeros_acc(kind="u8")
        occnt = self._zeros_acc(kind="u8")
        self._fn("crossing_angle")(
            self._ptr(self.d_x), self._ptr(self.d_y),
            self._ptr(self.d_edge_src), self._ptr(self.d_edge_dst),
            self._ptr(self.d_i_idx), self._ptr(self.d_j_idx),
            ctypes.c_int64(self.n_pairs_cross),
            ctypes.c_double(ideal_angle),
            self._ptr(osum), self._ptr(oscnt), self._ptr(occnt), None,
        )
        self._check()
        sc = int(oscnt[0])
        return dict(
            score=float(osum[0]) / sc if sc else 1.0,
            crossings_found=int(occnt[0]),
            score_count=sc,
        )

    def upload_stress_pairs(self, pairs):
        cp = self.cp
        src, dst, g = pairs
        self.d_p_src = cp.asarray(np.ascontiguousarray(src, dtype=np.int32))
        self.d_p_dst = cp.asarray(np.ascontiguousarray(dst, dtype=np.int32))
        self.d_p_g = cp.asarray(np.ascontiguousarray(g, dtype=np.float32))
        self.n_pairs_stress = len(src)
        return self

    def stress(self, layout_scale):
        osum = self._zeros_acc()
        ocnt = self._zeros_acc(kind="u8")
        self._fn("stress")(
            self._ptr(self.d_x), self._ptr(self.d_y),
            self._ptr(self.d_p_src), self._ptr(self.d_p_dst), self._ptr(self.d_p_g),
            ctypes.c_int64(self.n_pairs_stress),
            ctypes.c_double(layout_scale),
            self._ptr(osum), self._ptr(ocnt), None,
        )
        self._check()
        n = int(ocnt[0])
        if n == 0:
            return dict(score=1.0, normalised_stress=0.0, pairs_evaluated=0)
        normalised = float(osum[0]) / n
        return dict(
            score=1.0 / (1.0 + normalised),
            normalised_stress=normalised,
            pairs_evaluated=n,
        )

    def build_grid(self, cell_size):
        cp = self.cp
        n = self.topo.n_nodes

        min_x = float(self.d_x.min()); max_x = float(self.d_x.max())
        min_y = float(self.d_y.min()); max_y = float(self.d_y.max())

        gw = max(1, int(math.floor((max_x - min_x) / cell_size)) + 1)
        gh = max(1, int(math.floor((max_y - min_y) / cell_size)) + 1)

        while gw * gh > 40_000_000:
            cell_size *= 2.0
            gw = max(1, int(math.floor((max_x - min_x) / cell_size)) + 1)
            gh = max(1, int(math.floor((max_y - min_y) / cell_size)) + 1)

        n_cells = gw * gh
        cell_of_node = cp.zeros(n, dtype=cp.int32)
        cell_counts = cp.zeros(n_cells, dtype=cp.uint32)

        self._fn("grid_count")(
            self._ptr(self.d_x), self._ptr(self.d_y), ctypes.c_int64(n),
            ctypes.c_double(min_x), ctypes.c_double(min_y),
            ctypes.c_double(cell_size),
            ctypes.c_int32(gw), ctypes.c_int32(gh),
            self._ptr(cell_of_node), self._ptr(cell_counts), None,
        )
        self._check()

        cell_offsets = cp.zeros(n_cells + 1, dtype=cp.int64)
        cell_offsets[1:] = cp.cumsum(cell_counts.astype(cp.int64))
        cursor = cp.zeros(n_cells, dtype=cp.uint32)
        cell_items = cp.zeros(n, dtype=cp.int32)

        self.lib.launch_grid_scatter(
            self._ptr(cell_of_node), ctypes.c_int64(n),
            self._ptr(cell_offsets), self._ptr(cursor),
            self._ptr(cell_items), None,
        )
        self._check()

        self._grid = dict(
            offsets=cell_offsets, items=cell_items,
            min_x=min_x, min_y=min_y, cell=cell_size, w=gw, h=gh,
        )
        return self

    def upload_occlusion_sample(self, sample_idx, radii):
        cp = self.cp
        self.d_occ_idx = cp.asarray(np.ascontiguousarray(sample_idx, dtype=np.int32))
        self.d_radii = cp.asarray(np.ascontiguousarray(radii, dtype=self.dtype))
        self.n_occ = len(sample_idx)
        self._occ_max_qr = 4.0 * float(np.max(radii[sample_idx]))
        return self

    def node_occlusion(self):
        g = self._grid
        if g is None:
            raise RuntimeError("call build_grid() first")

        if g["cell"] < self._occ_max_qr - 1e-9:
            raise ValueError(
                f"grid cell_size={g['cell']:.4g} is smaller than the largest "
                f"occlusion query radius {self._occ_max_qr:.4g}; the 3x3 scan "
                f"would miss hits. Rebuild with "
                f"build_grid(cell_size={self._occ_max_qr:.4g})."
            )
        oocc = self._zeros_acc(kind="u8")
        self._fn("node_occlusion")(
            self._ptr(self.d_x), self._ptr(self.d_y), self._ptr(self.d_radii),
            self._ptr(self.d_occ_idx), ctypes.c_int64(self.n_occ),
            self._ptr(g["offsets"]), self._ptr(g["items"]),
            ctypes.c_double(g["min_x"]), ctypes.c_double(g["min_y"]),
            ctypes.c_double(g["cell"]),
            ctypes.c_int32(g["w"]), ctypes.c_int32(g["h"]),
            self._ptr(oocc), None,
        )
        self._check()
        occ = int(oocc[0])
        return dict(
            score=1.0 - occ / self.n_occ,
            occluded_nodes=occ,
            total_nodes=self.n_occ,
        )

    def upload_np_sample(self, sample_idx, topo_nbrs, topo_counts, k):
        cp = self.cp
        self.d_np_idx = cp.asarray(np.ascontiguousarray(sample_idx, dtype=np.int32))
        self.d_np_nbrs = cp.asarray(np.ascontiguousarray(topo_nbrs, dtype=np.int32).ravel())
        self.d_np_counts = cp.asarray(np.ascontiguousarray(topo_counts, dtype=np.int32))
        self.n_np = len(sample_idx)
        self.np_k = int(k)
        return self

    def neighborhood_preservation(self):
        g = self._grid
        if g is None:
            raise RuntimeError("call build_grid() first")
        osum = self._zeros_acc()
        ocnt = self._zeros_acc(kind="u8")
        self._fn("neighborhood_preservation")(
            self._ptr(self.d_x), self._ptr(self.d_y),
            self._ptr(self.d_np_idx), self._ptr(self.d_np_nbrs),
            self._ptr(self.d_np_counts),
            ctypes.c_int64(self.n_np), ctypes.c_int32(self.np_k),
            self._ptr(g["offsets"]), self._ptr(g["items"]),
            ctypes.c_double(g["min_x"]), ctypes.c_double(g["min_y"]),
            ctypes.c_double(g["cell"]),
            ctypes.c_int32(g["w"]), ctypes.c_int32(g["h"]),
            ctypes.c_int64(self.topo.n_nodes),
            self._ptr(osum), self._ptr(ocnt), None,
        )
        self._check()
        n = int(ocnt[0])
        return dict(
            score=float(osum[0]) / n if n else 0.0,
            nodes_evaluated=n,
        )
