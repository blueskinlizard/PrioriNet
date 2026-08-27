
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "metrics" / "metric_kernels"))
from metrics_api import (
    CudaMetrics,
    Topology,
    build_stress_pairs,
    build_topo_neighbors,
    crossing_sample,
)

ALL_METRICS = [
    "stress",
    "angular_resolution",
    "edge_crossing_angle",
    "node_occlusion",
    "neighborhood_preservation",
    "edge_length_uniformity",
]

def _load_graph(node_path: str, edge_path: str, max_nodes: int | None = None):
    import pandas as pd

    nodes = pd.read_csv(node_path)
    edges = pd.read_csv(edge_path)

    nc = {c.lower(): c for c in nodes.columns}
    ec = {c.lower(): c for c in edges.columns}

    def _pick(table, preds, what, path):
        for pred in preds:
            for k, c in table.items():
                if pred(k):
                    return c
        raise ValueError(
            f"could not identify the {what} column in {path}. "
            f"Columns present: {sorted(table.values())}"
        )

    nid_col = _pick(nc, [
        lambda k: k in ("node_id", "id", "bus", "node"),
        lambda k: "node" in k and "id" in k,
        lambda k: "node" in k or k.endswith("_id"),
    ], "node id", node_path)

    src_col = _pick(ec, [
        lambda k: k in ("source_id", "src", "source", "from_bus", "from", "u"),
        lambda k: k.startswith("from"),
        lambda k: "src" in k or "source" in k,
    ], "edge source", edge_path)

    dst_col = _pick(ec, [
        lambda k: k in ("target_id", "dst", "target", "to_bus", "to", "v"),
        lambda k: k.startswith("to"),
        lambda k: "dst" in k or "target" in k,
    ], "edge target", edge_path)

    node_ids = nodes[nid_col].values.astype(np.int64)
    if max_nodes and len(node_ids) > max_nodes:
        rng = np.random.default_rng(0)
        keep = rng.choice(len(node_ids), size=max_nodes, replace=False)
        node_ids = node_ids[keep]
    keep_set = set(node_ids.tolist())

    esrc = edges[src_col].values.astype(np.int64)
    edst = edges[dst_col].values.astype(np.int64)

    keep_arr = np.sort(node_ids)
    mask = np.isin(esrc, keep_arr) & np.isin(edst, keep_arr)
    esrc, edst = esrc[mask], edst[mask]

    keep_e = esrc != edst
    esrc, edst = esrc[keep_e], edst[keep_e]

    xcol = next((c for k, c in nc.items() if k == "x"), None)
    ycol = next((c for k, c in nc.items() if k == "y"), None)
    if xcol and ycol:
        id_to_row = {int(nid): i for i, nid in enumerate(nodes[nid_col].values)}
        rows = [id_to_row[int(n)] for n in node_ids if int(n) in id_to_row]
        pos = nodes.iloc[rows][[xcol, ycol]].values.astype(np.float64)
    else:
        rng = np.random.default_rng(1)
        pos = rng.standard_normal((len(node_ids), 2)) * 100.0

    return node_ids, esrc, edst, pos

def _synth_graph(n: int, layout: str, seed: int = 0):
    rng = np.random.default_rng(seed)
    if layout == "random":
        pos = rng.standard_normal((n, 2)) * 100.0
    elif layout == "grid":
        side = int(math.ceil(math.sqrt(n)))
        gx, gy = np.meshgrid(np.arange(side), np.arange(side))
        pos = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)[:n]
    else:
        raise ValueError(f"unknown layout {layout!r}")

    degree = 4
    srcs, dsts = [], []
    for i in range(n):
        nbrs = rng.choice(n, size=min(degree, n - 1), replace=False)
        nbrs = nbrs[nbrs != i]
        for nb in nbrs:
            srcs.append(i); dsts.append(nb)
    node_ids = np.arange(n, dtype=np.int64)
    return node_ids, np.array(srcs, dtype=np.int64), np.array(dsts, dtype=np.int64), pos

class MetricState:

    STRESS_SAMPLE = 1000
    STRESS_MAX_HOPS = 10
    STRESS_MAX_DEST = 1000
    CROSSING_SAMPLE = 10_000
    CROSSING_IDEAL = 70.0
    OCC_SAMPLE = 2000
    NP_SAMPLE = 1000
    NP_K = 10
    NODE_RADIUS_FRAC = 0.01

    def __init__(self, topo: Topology, pos: np.ndarray, metric: str,
                 dtype=np.float64, seed: int = 42):
        self.metric = metric
        self.topo = topo
        self.dtype = np.dtype(dtype)
        self.seed = seed

        self.gpu = CudaMetrics(topo, dtype=dtype)
        self.gpu.upload_positions(pos)

        rng = np.random.default_rng(seed)
        n = topo.n_nodes
        n_edges = len(topo.edge_src)

        if metric == "stress":
            pairs = build_stress_pairs(
                topo, self.STRESS_SAMPLE, self.STRESS_MAX_HOPS,
                self.STRESS_MAX_DEST, seed,
            )
            self.gpu.upload_stress_pairs(pairs)

        elif metric == "edge_crossing_angle":
            n_pairs = min(self.CROSSING_SAMPLE, n_edges * (n_edges - 1) // 2)
            i_idx, j_idx, _ = crossing_sample(n_edges, n_pairs, seed)
            self.gpu.upload_crossing_sample(i_idx, j_idx)

        elif metric == "node_occlusion":
            n_occ = min(self.OCC_SAMPLE, n)
            occ_idx = (rng.choice(n, size=n_occ, replace=False).astype(np.int32)
                       if n_occ < n else np.arange(n, dtype=np.int32))
            self._occ_idx = occ_idx

            scale = float(np.std(pos)) * 2.0
            self.occ_radius = scale * self.NODE_RADIUS_FRAC
            radii = np.full(n, self.occ_radius, dtype=self.dtype)
            self.gpu.upload_occlusion_sample(occ_idx, radii)

        elif metric == "neighborhood_preservation":
            n_np = min(self.NP_SAMPLE, n)
            np_idx = (rng.choice(n, size=n_np, replace=False).astype(np.int32)
                      if n_np < n else np.arange(n, dtype=np.int32))
            topo_nbrs, topo_counts = build_topo_neighbors(topo, np_idx, k=self.NP_K)
            self.gpu.upload_np_sample(np_idx, topo_nbrs, topo_counts, self.NP_K)
            self.n_np_sample = len(np_idx)

        if metric in ("node_occlusion", "neighborhood_preservation"):
            self._cell_size = self._good_cell_size(pos, metric)
            self.gpu.build_grid(self._cell_size)

    def _good_cell_size(self, pos: np.ndarray, metric: str) -> float:
        if metric == "node_occlusion":

            return 4.0 * self.occ_radius
        else:

            n = len(pos)
            area = (np.ptp(pos[:, 0]) + 1e-9) * (np.ptp(pos[:, 1]) + 1e-9)
            cell = math.sqrt(area / n * 20.0)
            return max(cell, 1e-6)

    MIN_COVERAGE = 0.02

    def evaluate(self, pos: np.ndarray) -> float:
        self.gpu.upload_positions(pos)

        if self.metric == "node_occlusion":

            self.gpu.build_grid(self._cell_size)
        elif self.metric == "neighborhood_preservation":
            new_cell = self._good_cell_size(pos, self.metric)
            if abs(new_cell - self._cell_size) / (self._cell_size + 1e-12) > 0.2:
                self._cell_size = new_cell
            self.gpu.build_grid(self._cell_size)

        if self.metric == "stress":
            scale = self.gpu.layout_scale()
            if not scale or scale <= 0.0:
                return 0.0
            r = self.gpu.stress(scale)
            return r["score"] if r["pairs_evaluated"] > 0 else 0.0

        elif self.metric == "angular_resolution":
            r = self.gpu.angular_resolution()

            if r["nodes_evaluated"] < self.MIN_COVERAGE * self.topo.n_nodes:
                return 0.0
            return r["score"]

        elif self.metric == "edge_crossing_angle":
            r = self.gpu.crossing_angle(self.CROSSING_IDEAL)

            if r["score_count"] < self.MIN_COVERAGE * self.gpu.n_pairs_cross:
                return 0.0
            return r["score"]

        elif self.metric == "node_occlusion":
            return self.gpu.node_occlusion()["score"]

        elif self.metric == "neighborhood_preservation":
            r = self.gpu.neighborhood_preservation()
            if r["nodes_evaluated"] < self.MIN_COVERAGE * self.n_np_sample:
                return 0.0
            return r["score"]

        elif self.metric == "edge_length_uniformity":
            r = self.gpu.edge_length_uniformity()
            if r["mean_edge_length"] <= 0.0:
                return 0.0
            return r["score"]

        else:
            raise ValueError(f"unknown metric {self.metric!r}")

def _grad_stress(pos: np.ndarray, topo: Topology, pairs, layout_scale: float) -> np.ndarray:
    src, dst, gdist = pairs
    n = len(pos)
    xi = pos[src]
    xj = pos[dst]
    diff = xi - xj
    dist = np.linalg.norm(diff, axis=1, keepdims=True)
    dist = np.maximum(dist, 1e-10)
    ideal = layout_scale * gdist[:, None]
    w = 1.0 / np.maximum(gdist[:, None] ** 2, 1e-10)
    coeff = 2.0 * w * (dist - ideal) / dist
    grad_i = coeff * diff

    gx = np.bincount(src, weights=grad_i[:, 0], minlength=n) \
       - np.bincount(dst, weights=grad_i[:, 0], minlength=n)
    gy = np.bincount(src, weights=grad_i[:, 1], minlength=n) \
       - np.bincount(dst, weights=grad_i[:, 1], minlength=n)
    return np.stack([gx, gy], axis=1)

def _grad_edge_length_uniformity(pos: np.ndarray, topo: Topology) -> np.ndarray:
    src = topo.edge_src
    dst = topo.edge_dst
    if len(src) == 0:
        return np.zeros_like(pos)

    diff = pos[src] - pos[dst]
    lengths = np.linalg.norm(diff, axis=1)
    lengths_safe = np.maximum(lengths, 1e-10)
    E = len(lengths)
    mean_l = lengths.mean()
    std_l = lengths.std()

    if mean_l < 1e-10 or std_l < 1e-10:
        return np.zeros_like(pos)

    d_cv_dl = (lengths - mean_l) / (E * std_l * mean_l) - std_l / (E * mean_l ** 2)

    unit = diff / lengths_safe[:, None]
    coeff = d_cv_dl / lengths_safe

    coeff_vec = d_cv_dl[:, None] * unit
    n = len(pos)
    gx = np.bincount(src, weights=coeff_vec[:, 0], minlength=n) \
       - np.bincount(dst, weights=coeff_vec[:, 0], minlength=n)
    gy = np.bincount(src, weights=coeff_vec[:, 1], minlength=n) \
       - np.bincount(dst, weights=coeff_vec[:, 1], minlength=n)
    return np.stack([gx, gy], axis=1)

def _grad_angular_resolution(pos: np.ndarray, topo: Topology,
                             push_all: bool = True) -> np.ndarray:
    n = len(pos)
    off = np.asarray(topo.adj_offsets)
    adj = np.asarray(topo.adj_data).astype(np.int64)
    grad = np.zeros_like(pos)

    deg = np.diff(off)
    if len(adj) == 0:
        return grad

    owner = np.repeat(np.arange(n, dtype=np.int64), deg)
    d = pos[adj] - pos[owner]
    r2 = (d * d).sum(axis=1)
    good = r2 >= 1e-20
    if good.sum() < 2:
        return grad

    ang = np.arctan2(d[:, 1], d[:, 0])

    key_ang = np.where(good, ang, 1e3)
    order = np.lexsort((key_ang, owner))
    o_owner = owner[order]
    o_ang = ang[order]
    o_adj = adj[order]
    o_d = d[order]
    o_r2 = r2[order]
    o_good = good[order]

    blk_start = np.zeros(n, dtype=np.int64)
    np.cumsum(deg[:-1], out=blk_start[1:])
    usable = np.bincount(owner[good], minlength=n)

    pos_in_blk = np.arange(len(o_owner), dtype=np.int64) - blk_start[o_owner]

    m = usable[o_owner]
    valid = o_good & (m >= 2)
    is_last = valid & (pos_in_blk == m - 1)
    nxt = np.where(is_last, blk_start[o_owner], np.arange(len(o_owner)) + 1)
    pair_ok = valid & (pos_in_blk < m)

    a_i = np.nonzero(pair_ok)[0]
    if len(a_i) == 0:
        return grad
    b_i = nxt[a_i]

    gap = o_ang[b_i] - o_ang[a_i]
    gap = np.where(is_last[a_i], (2.0 * math.pi + o_ang[b_i]) - o_ang[a_i], gap)
    gap = np.abs(gap)

    ideal = 2.0 * math.pi / np.maximum(deg[o_owner[a_i]], 1).astype(np.float64)

    if push_all:
        short = gap < ideal
    else:

        short = np.zeros(len(a_i), dtype=bool)
        ordq = np.lexsort((gap, o_owner[a_i]))
        first = np.ones(len(a_i), dtype=bool)
        oa = o_owner[a_i][ordq]
        first[1:] = oa[1:] != oa[:-1]
        short[ordq[first]] = True
        short &= gap < ideal

    if not np.any(short):
        return grad

    a_s, b_s = a_i[short], b_i[short]

    w = (ideal[short] - gap[short]) / ideal[short]

    ga = np.stack([-o_d[a_s, 1], o_d[a_s, 0]], axis=1) / o_r2[a_s, None]
    gb = np.stack([-o_d[b_s, 1], o_d[b_s, 0]], axis=1) / o_r2[b_s, None]
    ja, jb = o_adj[a_s], o_adj[b_s]
    own = o_owner[a_s]

    contrib_b = w[:, None] * gb
    contrib_a = -w[:, None] * ga
    contrib_o = w[:, None] * (ga - gb)

    for idx, c in ((jb, contrib_b), (ja, contrib_a), (own, contrib_o)):
        grad[:, 0] += np.bincount(idx, weights=c[:, 0], minlength=n)
        grad[:, 1] += np.bincount(idx, weights=c[:, 1], minlength=n)
    return grad

def _hinge_node_occlusion(pos: np.ndarray, radius: float) -> tuple[np.ndarray, int]:
    from scipy.spatial import cKDTree
    R = 4.0 * radius
    tree = cKDTree(pos)
    vp = tree.query_pairs(R, output_type="ndarray")
    if len(vp) == 0:
        return np.zeros_like(pos), 0

    p0, p1 = vp[:, 0], vp[:, 1]
    diff = pos[p0] - pos[p1]
    dist = np.linalg.norm(diff, axis=1, keepdims=True)
    dist = np.maximum(dist, 1e-12)

    mag = 2.0 * (R - dist)
    force = mag * diff / dist

    n = len(pos)
    gx = np.bincount(p0, weights=force[:, 0], minlength=n) \
       - np.bincount(p1, weights=force[:, 0], minlength=n)
    gy = np.bincount(p0, weights=force[:, 1], minlength=n) \
       - np.bincount(p1, weights=force[:, 1], minlength=n)
    return np.stack([gx, gy], axis=1), len(vp)

def _hinge_neighborhood_preservation(pos: np.ndarray, sample_idx: np.ndarray,
                                     topo_nbrs: np.ndarray,
                                     topo_counts: np.ndarray, k: int,
                                     margin_frac: float = 0.25
                                     ) -> tuple[np.ndarray, int]:
    from scipy.spatial import cKDTree
    n = len(pos)
    tree = cKDTree(pos)
    k_q = min(k + 1, n)
    dists, idxs = tree.query(pos[sample_idx], k=k_q)
    dists = np.atleast_2d(dists)
    idxs = np.atleast_2d(idxs)

    n_s = len(sample_idx)
    grad = np.zeros_like(pos)
    n_viol = 0

    for row in range(n_s):
        i = int(sample_idx[row])
        cnt = min(int(topo_counts[row]), k)
        if cnt == 0:
            continue
        topo_set = set(int(x) for x in topo_nbrs[row, :cnt] if x >= 0)
        if not topo_set:
            continue
        sp = [int(x) for x in idxs[row] if int(x) != i][:k]
        sp_set = set(sp)

        missing = topo_set - sp_set
        intruders = sp_set - topo_set
        if not missing:
            continue
        n_viol += len(missing)

        d_k = max(float(dists[row, -1]), 1e-12)

        for j in missing:
            d = pos[j] - pos[i]
            r = max(float(np.linalg.norm(d)), 1e-12)
            excess = (r - d_k) / d_k
            if excess <= -margin_frac:
                continue
            w = (excess + margin_frac)
            u = d / r
            grad[i] += w * u
            grad[j] -= w * u

        for j in intruders:
            d = pos[j] - pos[i]
            r = max(float(np.linalg.norm(d)), 1e-12)
            slackness = (d_k - r) / d_k
            if slackness <= 0.0:
                continue
            w = slackness
            u = d / r
            grad[i] -= w * u
            grad[j] += w * u

    return grad, n_viol

def _grad_crossing_angle(pos: np.ndarray, topo: Topology, i_idx: np.ndarray,
                         j_idx: np.ndarray, ideal_angle: float
                         ) -> tuple[np.ndarray, int]:
    n = len(pos)
    es, ed = topo.edge_src, topo.edge_dst
    s1, t1 = es[i_idx].astype(np.int64), ed[i_idx].astype(np.int64)
    s2, t2 = es[j_idx].astype(np.int64), ed[j_idx].astype(np.int64)

    distinct = (s1 != s2) & (s1 != t2) & (t1 != s2) & (t1 != t2)
    if not np.any(distinct):
        return np.zeros_like(pos), 0
    s1, t1, s2, t2 = s1[distinct], t1[distinct], s2[distinct], t2[distinct]

    p1, p2 = pos[s1], pos[t1]
    p3, p4 = pos[s2], pos[t2]
    u = p2 - p1
    v = p4 - p3

    crossz = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    ok = np.abs(crossz) >= 1e-10
    if not np.any(ok):
        return np.zeros_like(pos), 0

    w = p3 - p1
    tt = np.full(len(u), -1.0)
    uu = np.full(len(u), -1.0)
    cz = crossz[ok]
    tt[ok] = (w[ok, 0] * v[ok, 1] - w[ok, 1] * v[ok, 0]) / cz
    uu[ok] = (w[ok, 0] * u[ok, 1] - w[ok, 1] * u[ok, 0]) / cz
    E = 1e-6
    hit = ok & (tt > E) & (tt < 1 - E) & (uu > E) & (uu < 1 - E)
    if not np.any(hit):
        return np.zeros_like(pos), 0

    s1, t1, s2, t2 = s1[hit], t1[hit], s2[hit], t2[hit]
    u, v = u[hit], v[hit]
    nu = np.linalg.norm(u, axis=1)
    nv = np.linalg.norm(v, axis=1)
    good = (nu >= 1e-10) & (nv >= 1e-10)
    if not np.any(good):
        return np.zeros_like(pos), 0
    s1, t1, s2, t2 = s1[good], t1[good], s2[good], t2[good]
    u, v, nu, nv = u[good], v[good], nu[good], nv[good]

    dot = (u * v).sum(axis=1)
    sgn = np.sign(dot)
    sgn[sgn == 0] = 1.0
    c = np.clip(np.abs(dot) / (nu * nv), 0.0, 1.0)
    theta = np.degrees(np.arccos(c))
    folded = theta > 90.0
    ang = np.where(folded, 180.0 - theta, theta)

    resid = ang - ideal_angle
    active = (1.0 - np.abs(resid) / ideal_angle) > 0.0
    active &= np.abs(resid) > 1e-12
    if not np.any(active):
        return np.zeros_like(pos), int(len(ang))

    dscore_dang = -np.sign(resid) / ideal_angle
    dang_dtheta = np.where(folded, -1.0, 1.0)

    denom = np.sqrt(np.maximum(1.0 - c * c, 1e-12))
    dtheta_dc = -(180.0 / math.pi) / denom
    k_ = (dscore_dang * dang_dtheta * dtheta_dc)

    inv = 1.0 / (nu * nv)
    dc_du = (sgn * inv)[:, None] * v - (np.abs(dot) / (nu ** 3 * nv))[:, None] * u
    dc_dv = (sgn * inv)[:, None] * u - (np.abs(dot) / (nu * nv ** 3))[:, None] * v

    gu = (k_[:, None] * dc_du)[active]
    gv = (k_[:, None] * dc_dv)[active]
    a1, b1 = s1[active], t1[active]
    a2, b2 = s2[active], t2[active]

    grad = np.zeros_like(pos)
    for idx, contrib in ((b1, gu), (a1, -gu), (b2, gv), (a2, -gv)):
        grad[:, 0] += np.bincount(idx, weights=contrib[:, 0], minlength=n)
        grad[:, 1] += np.bincount(idx, weights=contrib[:, 1], minlength=n)
    return grad, int(len(ang))

def spectral_layout(topo: Topology, scale: float = 1.0) -> np.ndarray:
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh

    n = topo.n_nodes
    if n < 3 or len(topo.edge_src) == 0:
        rng = np.random.default_rng(0)
        return rng.standard_normal((n, 2)) * scale

    A = sp.coo_matrix(
        (np.ones(len(topo.edge_src)), (topo.edge_src, topo.edge_dst)),
        shape=(n, n),
    )
    A = ((A + A.T) > 0).astype(float)
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = (sp.diags(deg) - A).tocsc()
    try:
        _, vecs = eigsh(L, k=3, sigma=-1e-6, which="LM")
        emb = np.ascontiguousarray(vecs[:, 1:3], dtype=np.float64)
    except Exception:
        rng = np.random.default_rng(0)
        return rng.standard_normal((n, 2)) * scale

    span = max(float(np.ptp(emb)), 1e-12)
    return emb * (scale / span)

def landmark_mds_layout(topo: Topology, n_pivots: int = 200,
                        seed: int = 0) -> np.ndarray:
    import scipy.sparse as sp
    from scipy.sparse.csgraph import shortest_path

    n = topo.n_nodes
    if n < 4 or len(topo.edge_src) == 0:
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, 2))

    A = sp.coo_matrix(
        (np.ones(len(topo.edge_src)), (topo.edge_src, topo.edge_dst)),
        shape=(n, n),
    )
    A = ((A + A.T) > 0).astype(float).tocsr()

    rng = np.random.default_rng(seed)
    deg = np.asarray(A.sum(axis=1)).ravel()

    cand = np.argsort(deg)[::-1][: max(n_pivots * 8, n_pivots)]
    piv = rng.choice(cand, size=min(n_pivots, len(cand)), replace=False)

    Dp = np.asarray(shortest_path(A, method="D", unweighted=True, indices=piv))
    finite = np.isfinite(Dp)
    if not finite.any():
        return rng.standard_normal((n, 2))

    Dp = np.where(finite, Dp, Dp[finite].max())

    k = len(piv)
    Dpp = Dp[:, piv]
    J = np.eye(k) - np.ones((k, k)) / k
    B = -0.5 * J @ (Dpp ** 2) @ J
    w, V = np.linalg.eigh(B)
    top = np.argsort(w)[::-1][:2]
    lam = np.maximum(w[top], 1e-12)

    mean_sq = (Dpp ** 2).mean(axis=1)
    X = -0.5 * ((Dp ** 2 - mean_sq[:, None]).T @ (V[:, top] / np.sqrt(lam)))
    return np.ascontiguousarray(X, dtype=np.float64)

def _grad_finite_diff(pos: np.ndarray, state: "MetricState", eps: float) -> np.ndarray:
    rng = np.random.default_rng(int(time.perf_counter() * 1e9) & 0xFFFFFFFF)
    direction = rng.standard_normal(pos.shape)
    direction /= (np.linalg.norm(direction) + 1e-10)

    score_fwd = state.evaluate(pos + eps * direction)
    score_bwd = state.evaluate(pos - eps * direction)
    deriv = (score_fwd - score_bwd) / (2.0 * eps)

    return deriv * direction

def greedy_optimize(pos, topo, metric, warm_start: bool = False,
                    verbose: bool = True, **kw) -> dict:
    starts = [("given", np.asarray(pos, dtype=np.float64))]
    if warm_start:
        diag = math.hypot(np.ptp(pos[:, 0]), np.ptp(pos[:, 1]))
        starts.append(("spectral", spectral_layout(topo, scale=max(diag, 1.0))))

        if metric in ("stress", "neighborhood_preservation",
                      "edge_length_uniformity"):
            starts.append(("landmark_mds", landmark_mds_layout(topo, seed=0)))

    best = None
    for name, p0 in starts:
        if verbose and len(starts) > 1:
            print(f"  --- start: {name}")
        r = _ascend(p0.copy(), topo, metric, verbose=verbose, **kw)
        r["start"] = name
        if best is None or r["final_score"] > best["final_score"]:
            best = r
    if verbose and len(starts) > 1:
        print(f"  best start: {best['start']} "
              f"(final {best['final_score']:.6f})")
    return best

def _ascend(
    pos: np.ndarray,
    topo: Topology,
    metric: str,
    n_iters: int = 500,
    lr: float | None = None,
    lr_decay: float = 1.0,
    lr_min: float = 1e-9,
    dtype=np.float64,
    seed: int = 42,
    log_every: int = 50,
    verbose: bool = True,
    clip_grad: float = 5.0,
    ls_shrink: float = 0.5,
    ls_grow: float = 1.3,
    ls_tries: int = 6,
    per_node_scale: bool | None = None,
) -> dict:
    pos = np.array(pos, dtype=np.float64)
    n = len(pos)

    if lr is None:
        diag = math.hypot(np.ptp(pos[:, 0]), np.ptp(pos[:, 1]))
        lr = diag * 0.01

    if per_node_scale is None:

        per_node_scale = metric in ("angular_resolution", "edge_crossing_angle")

    state = MetricState(topo, pos, metric, dtype=dtype, seed=seed)
    current_score = state.evaluate(pos)
    initial_score = current_score

    pairs = None
    topo_nbrs = topo_counts = np_sample = None
    occ_radius = None
    cross_i = cross_j = None

    if metric == "stress":
        from metrics_api import build_stress_pairs

        pairs_raw = build_stress_pairs(topo,
            min(MetricState.STRESS_SAMPLE, n), MetricState.STRESS_MAX_HOPS,
            max_destinations=20, seed=seed)
        pairs = (pairs_raw[0].astype(np.int64),
                 pairs_raw[1].astype(np.int64),
                 pairs_raw[2].astype(np.float64))

    elif metric == "neighborhood_preservation":
        np_sample = state.gpu.d_np_idx.get().astype(np.int64)
        topo_nbrs = state.gpu.d_np_nbrs.get().reshape(len(np_sample), -1)
        topo_counts = state.gpu.d_np_counts.get()

    elif metric == "node_occlusion":
        occ_radius = state.occ_radius

    elif metric == "edge_crossing_angle":
        cross_i = state.gpu.d_i_idx.get()
        cross_j = state.gpu.d_j_idx.get()

    history = []
    t0 = time.perf_counter()
    current_lr = lr
    n_backtracks = 0
    stalls = 0
    extra = ""

    if verbose:
        print(f"[grad:{metric}] n={n} edges={len(topo.edge_src)} "
              f"iters={n_iters} lr={lr:.3g}")
        print(f"  iter=0  score={current_score:.6f}  lr={current_lr:.4g}")

    for it in range(1, n_iters + 1):

        violations = None
        if metric == "stress":
            layout_scale = state.gpu.layout_scale()
            grad = -_grad_stress(pos, topo, pairs, layout_scale)

        elif metric == "edge_length_uniformity":
            grad = -_grad_edge_length_uniformity(pos, topo)

        elif metric == "angular_resolution":
            grad = _grad_angular_resolution(pos, topo)

        elif metric == "edge_crossing_angle":
            grad, _ = _grad_crossing_angle(
                pos, topo, cross_i, cross_j, MetricState.CROSSING_IDEAL)

        elif metric == "node_occlusion":
            grad, violations = _hinge_node_occlusion(pos, occ_radius)

        elif metric == "neighborhood_preservation":
            grad, violations = _hinge_neighborhood_preservation(
                pos, np_sample, topo_nbrs, topo_counts, MetricState.NP_K)

        else:
            raise ValueError(f"unknown metric {metric!r}")

        if violations == 0:
            if verbose and stalls == 0:
                print(f"  iter={it:4d}  no violations left -- at ceiling "
                      f"(score={current_score:.6f})")
            stalls += 1
            if stalls >= 3:
                break
            continue

        norms = np.linalg.norm(grad, axis=1, keepdims=True)
        active = norms > 0
        if not np.any(active):
            stalls += 1
            if stalls >= 8:
                break
            continue

        if per_node_scale:

            grad = grad / np.maximum(norms, 1e-12)
        else:
            ref = np.percentile(norms[active], 95)
            grad = np.clip(grad / max(ref, 1e-12), -clip_grad, clip_grad)

        improved = False
        step = current_lr

        tries = ls_tries if violations is None else max(ls_tries, 30)
        for _ in range(tries):
            cand = pos + step * grad
            cand_score = state.evaluate(cand)
            if cand_score > current_score:
                pos = cand
                current_score = cand_score
                current_lr = step * ls_grow
                improved = True
                stalls = 0
                break
            step *= ls_shrink
            n_backtracks += 1

        if not improved:
            step = current_lr * ls_grow
            for _ in range(ls_tries):
                cand = pos + step * grad
                cand_score = state.evaluate(cand)
                if cand_score > current_score:
                    pos = cand
                    current_score = cand_score
                    current_lr = step
                    improved = True
                    stalls = 0
                    break
                step *= (1.0 / ls_shrink)
                n_backtracks += 1

        if not improved and violations is not None and violations > 0:

            act = np.linalg.norm(grad, axis=1) > 0
            n_act = int(act.sum())
            if n_act:
                esc_rng = np.random.default_rng(seed + it)
                span = max(math.hypot(np.ptp(pos[:, 0]), np.ptp(pos[:, 1])), 1e-9)
                for mult in (0.02, 0.05, 0.15, 0.4, 1.0):
                    cand = pos.copy()
                    cand[act] += esc_rng.normal(
                        scale=span * mult, size=(n_act, 2))
                    cand_score = state.evaluate(cand)
                    if cand_score > current_score:
                        pos = cand
                        current_score = cand_score
                        improved = True
                        stalls = 0
                        break
                    n_backtracks += 1

        if not improved:

            stalls += 1

            patience = 8 if violations is None else 25
            if stalls >= patience:
                if verbose:
                    v_txt = "" if violations is None else f" ({violations} viol left)"
                    print(f"  iter={it:4d}  converged (no improving step)"
                          f"{v_txt} score={current_score:.6f}")
                break

        current_lr = max(min(current_lr * lr_decay, lr * 100.0), lr_min)

        if it % log_every == 0:
            elapsed = time.perf_counter() - t0
            improvement = current_score - initial_score
            rec = {
                "iter": it,
                "score": current_score,
                "lr": current_lr,
                "improvement": improvement,
                "elapsed_s": elapsed,
            }
            if violations is not None:
                rec["violations"] = int(violations)
                extra = f"  viol={violations}"
            history.append(rec)
            if verbose:
                print(f"  iter={it:4d}  score={current_score:.6f}  "
                      f"Δ={improvement:+.6f}  lr={current_lr:.4g}{extra}  "
                      f"t={elapsed:.1f}s")

    total_time = time.perf_counter() - t0
    if verbose:
        print(f"  done. score {initial_score:.6f} → {current_score:.6f}  "
              f"(Δ={current_score-initial_score:+.6f})  "
              f"backtracks={n_backtracks}  total={total_time:.1f}s")

    return {
        "metric": metric,
        "n_nodes": n,
        "n_edges": len(topo.edge_src),
        "n_iters": n_iters,
        "initial_score": initial_score,
        "final_score": current_score,
        "backtracks": n_backtracks,
        "total_time_s": total_time,
        "history": history,
        "final_pos": pos,
    }

def _pos_to_arrow_bytes(pos: np.ndarray, node_ids: np.ndarray) -> bytes:
    import pyarrow as pa
    import io as _io
    table = pa.table({
        "node_id": pa.array(node_ids.astype(np.int64), type=pa.int64()),
        "x":       pa.array(pos[:, 0].astype(np.float64), type=pa.float64()),
        "y":       pa.array(pos[:, 1].astype(np.float64), type=pa.float64()),
        "mass":    pa.array(np.full(len(pos), 17.0), type=pa.float64()),
    })
    sink = _io.BytesIO()
    with pa.ipc.new_stream(sink, table.schema) as w:
        w.write_table(table)
    return sink.getvalue()

def _edges_to_arrow_bytes(topo) -> bytes:
    import pyarrow as pa
    import io as _io
    table = pa.table({
        "source_id": pa.array(topo.edge_src.astype(np.int64), type=pa.int64()),
        "target_id": pa.array(topo.edge_dst.astype(np.int64), type=pa.int64()),
    })
    sink = _io.BytesIO()
    with pa.ipc.new_stream(sink, table.schema) as w:
        w.write_table(table)
    return sink.getvalue()

async def _serve_and_capture(
    layout_bytes: bytes,
    edges_bytes: bytes,
    out_dir: Path,
    label: str,
    ws_port: int = 8765,
    vite_port: int = 5173,
):
    import asyncio
    import subprocess as _sp
    from aiohttp import web

    BENCHMARK_DIR = Path(__file__).parent.parent / "benchmark"
    capture_script = BENCHMARK_DIR / "capture.mjs"

    app = web.Application()
    capture_done = asyncio.Event()
    app["capture_done"] = capture_done
    app["layout_bytes"] = layout_bytes
    app["edges_bytes"] = edges_bytes
    app["wall_start"] = time.time()

    async def ws_handler(request):
        from aiohttp import WSMsgType
        from aiohttp.client_exceptions import ClientConnectionResetError
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        try:
            await ws.send_json({
                "type": "metadata",
                "phase": 1,
                "phase_count": 1,
                "is_delta": True,
                "backend_layout_time": 0,
                "node_count": 0,
                "edge_count": 0,
                "edge_opacity": 0.15,
            })
            await ws.send_bytes(request.app["layout_bytes"])
            await ws.send_bytes(request.app["edges_bytes"])

            async for msg in ws:
                if msg.type in (WSMsgType.TEXT, WSMsgType.ERROR):
                    break
        except (ClientConnectionResetError, ConnectionResetError):
            pass
        finally:
            await ws.close()
        return ws

    async def done_handler(request):
        request.app["capture_done"].set()
        return web.Response(text="ok")

    app.router.add_get("/ws", ws_handler)
    app.router.add_post("/done", done_handler)

    runner = web.AppRunner(app)
    await runner.setup()

    site = web.TCPSite(runner, "127.0.0.1", ws_port, reuse_address=True)
    await site.start()

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_label = label.replace(" ", "_").replace("/", "-")
    capture_cmd = [
        "node", str(capture_script),
        str(out_dir.resolve()),
        "1",
        safe_label,
        str(vite_port),
    ]
    proc = await asyncio.create_subprocess_exec(
        *capture_cmd,
        cwd=str(BENCHMARK_DIR),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=90)
    if proc.returncode != 0:
        print(f"  capture failed: {stderr.decode().strip()}")
        screenshot_path = None
    else:
        screenshot_path = out_dir / f"{safe_label}.png"
        print(f"  screenshot saved: {screenshot_path}")

    await runner.cleanup()
    return screenshot_path

def visualize_layout(
    pos: np.ndarray,
    node_ids: np.ndarray,
    topo,
    out_dir: Path,
    label: str = "layout",
    ws_port: int = 8765,
    vite_port: int = 5173,
    vite_dir: Path | None = None,
):
    import subprocess as _sp

    BENCHMARK_DIR = vite_dir or (Path(__file__).parent.parent / "benchmark")

    _sp.run(["pkill", "-f", "vite"], capture_output=True)
    _sp.run(["pkill", "-f", "npm run dev"], capture_output=True)

    import socket as _socket
    _deadline = time.time() + 20.0
    while time.time() < _deadline:
        probe = _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM)
        probe.setsockopt(_socket.SOL_SOCKET, _socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", ws_port))
            probe.close()
            break
        except OSError:
            probe.close()
            time.sleep(0.5)
    else:
        print(f"  WARNING: ws port {ws_port} still busy after 20s")

    vite_env = {**__import__("os").environ,
                "VITE_PORT": str(vite_port),
                "VITE_WS_PORT": str(ws_port)}
    vite_proc = _sp.Popen(
        ["npm", "run", "dev"],
        cwd=str(BENCHMARK_DIR),
        stdout=_sp.PIPE, stderr=_sp.PIPE,
        env=vite_env,
    )

    deadline = time.time() + 30.0
    import socket
    while time.time() < deadline:
        try:
            with socket.create_connection(("localhost", vite_port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.3)
    else:
        print(f"  WARNING: vite not listening on :{vite_port} after 30s")

    print(f"  vite ready on :{vite_port}")

    layout_bytes = _pos_to_arrow_bytes(pos, node_ids)
    edges_bytes = _edges_to_arrow_bytes(topo)

    import asyncio
    screenshot = asyncio.run(_serve_and_capture(
        layout_bytes, edges_bytes, out_dir, label, ws_port, vite_port,
    ))

    vite_proc.terminate()
    return screenshot

def _save_results(result: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    metric = result["metric"]

    pos = result.pop("final_pos")
    np.savetxt(out_dir / f"{metric}_positions.csv", pos,
               delimiter=",", header="x,y", comments="")

    summary = {k: v for k, v in result.items() if k != "history"}
    summary["history_len"] = len(result["history"])
    with open(out_dir / f"{metric}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    with open(out_dir / f"{metric}_history.json", "w") as f:
        json.dump(result["history"], f, indent=2)

    print(f"  saved to {out_dir}/")

def main():
    ap = argparse.ArgumentParser(description="Greedy graph layout optimizer")
    ap.add_argument("--metric", default="stress",
                    choices=ALL_METRICS + ["all"],
                    help="metric to maximize (default: stress)")

    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--node_path", help="CSV with node_id[,x,y]")
    src.add_argument("--synthetic", choices=["random", "grid"],
                     help="generate a synthetic graph")

    ap.add_argument("--edge_path", help="CSV with source_id,target_id (required with --node_path)")
    ap.add_argument("--n", type=int, default=1000,
                    help="nodes for synthetic graph (default: 1000)")
    ap.add_argument("--max_nodes", type=int, default=None,
                    help="subsample real graph to at most N nodes")

    ap.add_argument("--iters", type=int, default=500,
                    help="gradient ascent iterations per metric (default: 500)")
    ap.add_argument("--lr", type=float, default=None,
                    help="initial learning rate (default: 0.5%% of diagonal)")
    ap.add_argument("--lr_decay", type=float, default=0.999,
                    help="multiplicative lr decay per iter (default: 0.999)")
    ap.add_argument("--lr_min", type=float, default=1e-6,
                    help="minimum learning rate (default: 1e-6)")
    ap.add_argument("--clip_grad", type=float, default=5.0,
                    help="per-element gradient clip (default: 5.0)")
    ap.add_argument("--warm_start", action="store_true",
                    help="begin from a spectral layout when it already scores "
                         "better than the given one. Angle-based metrics are "
                         "strongly non-convex and stall in a local optimum from "
                         "a scrambled start; from a sensible start they reach "
                         "the true optimum.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    ap.add_argument("--log_every", type=int, default=50,
                    help="log progress every N iterations (default: 200)")
    ap.add_argument("--out", default="results/greedy",
                    help="output directory (default: results/greedy)")
    ap.add_argument("--screenshot", action="store_true",
                    help="after optimization, render + screenshot each layout via vite/DeckGL")
    ap.add_argument("--vite_port", type=int, default=5173)
    ap.add_argument("--ws_port", type=int, default=8765)
    ap.add_argument("--quiet", action="store_true")

    args = ap.parse_args()

    if args.synthetic:
        node_ids, esrc, edst, pos = _synth_graph(args.n, args.synthetic, args.seed)
        print(f"synthetic {args.synthetic}: {len(node_ids)} nodes, {len(esrc)} edges")
    else:
        if not args.edge_path:
            ap.error("--edge_path required with --node_path")
        node_ids, esrc, edst, pos = _load_graph(
            args.node_path, args.edge_path, args.max_nodes)
        print(f"loaded: {len(node_ids)} nodes, {len(esrc)} edges")

    topo = Topology.build(node_ids, esrc, edst)
    dtype = np.float32 if args.dtype == "float32" else np.float64
    out_dir = Path(args.out)

    metrics = ALL_METRICS if args.metric == "all" else [args.metric]

    if args.screenshot:
        print(f"\n{'='*60}")
        print("Capturing baseline (initial layout)...")
        visualize_layout(
            pos=pos,
            node_ids=node_ids,
            topo=topo,
            out_dir=out_dir / "screenshots",
            label="baseline",
            ws_port=args.ws_port,
            vite_port=args.vite_port,
        )

    for metric in metrics:
        print(f"\n{'='*60}")
        result = greedy_optimize(
            pos=pos.copy(),
            topo=topo,
            metric=metric,
            n_iters=args.iters,
            lr=args.lr,
            lr_decay=args.lr_decay,
            lr_min=args.lr_min,
            clip_grad=args.clip_grad,
            warm_start=args.warm_start,
            dtype=dtype,
            seed=args.seed,
            log_every=args.log_every,
            verbose=not args.quiet,
        )
        final_pos = result["final_pos"].copy()
        _save_results(result, out_dir / metric)

        if args.screenshot:
            print(f"  Capturing screenshot for {metric}...")
            visualize_layout(
                pos=final_pos,
                node_ids=node_ids,
                topo=topo,
                out_dir=out_dir / "screenshots",
                label=metric,
                ws_port=args.ws_port,
                vite_port=args.vite_port,
            )

if __name__ == "__main__":
    main()
