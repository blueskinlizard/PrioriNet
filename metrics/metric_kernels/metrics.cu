
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

#define CROSS_EPS   1e-10
#define PARAM_EPS   1e-6
#define NORM_EPS    1e-10

#define TPB 256

__device__ __forceinline__ double warp_reduce_sum(double v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ long long warp_reduce_sum_ll(long long v) {
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffff, v, off);
    return v;
}

__device__ void block_reduce_add(double val, double* out) {
    __shared__ double warp_tot[TPB / 32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) warp_tot[warp] = val;
    __syncthreads();

    if (threadIdx.x == 0) {
        double t = 0.0;
        for (int i = 0; i < TPB / 32; ++i) t += warp_tot[i];
        atomicAdd(out, t);
    }
}

__device__ void block_reduce_add_ll(long long val, unsigned long long* out) {
    __shared__ long long warp_tot[TPB / 32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    val = warp_reduce_sum_ll(val);
    if (lane == 0) warp_tot[warp] = val;
    __syncthreads();

    if (threadIdx.x == 0) {
        long long t = 0;
        for (int i = 0; i < TPB / 32; ++i) t += warp_tot[i];
        atomicAdd(out, (unsigned long long)t);
    }
}

template <typename scalar_t>
__global__ void edge_length_stats_kernel(
    const scalar_t* __restrict__ pos_x,
    const scalar_t* __restrict__ pos_y,
    const int32_t*  __restrict__ edge_src,
    const int32_t*  __restrict__ edge_dst,
    int64_t n_edges,
    double* __restrict__ out_sum,
    double* __restrict__ out_sum_sq)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    double len = 0.0;
    if (i < n_edges) {
        int32_t s = edge_src[i];
        int32_t d = edge_dst[i];
        double dx = (double)pos_x[d] - (double)pos_x[s];
        double dy = (double)pos_y[d] - (double)pos_y[s];
        len = sqrt(dx * dx + dy * dy);
    }

    block_reduce_add(len, out_sum);
    block_reduce_add(len * len, out_sum_sq);
}

#define MAX_REG_DEGREE 32

template <typename scalar_t>
__global__ void angular_resolution_kernel(
    const scalar_t* __restrict__ pos_x,
    const scalar_t* __restrict__ pos_y,
    const int64_t*  __restrict__ adj_offsets,
    const int32_t*  __restrict__ adj_data,
    int64_t n_nodes,
    double*             __restrict__ out_score_sum,
    unsigned long long* __restrict__ out_count)
{
    int64_t node = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    double  score   = 0.0;
    long long counts = 0;

    if (node < n_nodes) {
        int64_t beg = adj_offsets[node];
        int64_t end = adj_offsets[node + 1];
        int deg = (int)(end - beg);

        if (deg >= 2) {
            double ox = (double)pos_x[node];
            double oy = (double)pos_y[node];

            if (deg <= MAX_REG_DEGREE) {
                double ang[MAX_REG_DEGREE];
                int m = 0;
                for (int64_t e = beg; e < end; ++e) {
                    int32_t nbr = adj_data[e];
                    double dx = (double)pos_x[nbr] - ox;
                    double dy = (double)pos_y[nbr] - oy;
                    if (sqrt(dx * dx + dy * dy) >= NORM_EPS)
                        ang[m++] = atan2(dy, dx);
                }

                if (m >= 2) {

                    for (int i = 1; i < m; ++i) {
                        double key = ang[i];
                        int j = i - 1;
                        while (j >= 0 && ang[j] > key) { ang[j + 1] = ang[j]; --j; }
                        ang[j + 1] = key;
                    }

                    double min_gap = CUDART_INF;
                    for (int k = 0; k + 1 < m; ++k) {
                        double d = fabs(ang[k + 1] - ang[k]);
                        if (d < min_gap) min_gap = d;
                    }
                    double wrap = fabs((2.0 * CUDART_PI + ang[0]) - ang[m - 1]);
                    if (wrap < min_gap) min_gap = wrap;

                    double ideal = 2.0 * CUDART_PI / (double)deg;
                    double s = min_gap / ideal;
                    score  = (s < 1.0) ? s : 1.0;
                    counts = 1;
                }
            } else {

                int m = 0;
                double gmin =  CUDART_INF, gmax = -CUDART_INF;
                for (int64_t e = beg; e < end; ++e) {
                    int32_t nbr = adj_data[e];
                    double dx = (double)pos_x[nbr] - ox;
                    double dy = (double)pos_y[nbr] - oy;
                    if (sqrt(dx * dx + dy * dy) >= NORM_EPS) {
                        double a = atan2(dy, dx);
                        if (a < gmin) gmin = a;
                        if (a > gmax) gmax = a;
                        ++m;
                    }
                }

                if (m >= 2) {
                    double min_gap = CUDART_INF;
                    for (int64_t e = beg; e < end; ++e) {
                        int32_t nbr = adj_data[e];
                        double dx = (double)pos_x[nbr] - ox;
                        double dy = (double)pos_y[nbr] - oy;
                        if (sqrt(dx * dx + dy * dy) < NORM_EPS) continue;
                        double a = atan2(dy, dx);
                        if (a == gmax) continue;

                        double succ = CUDART_INF;
                        for (int64_t f = beg; f < end; ++f) {
                            int32_t nb2 = adj_data[f];
                            double ex = (double)pos_x[nb2] - ox;
                            double ey = (double)pos_y[nb2] - oy;
                            if (sqrt(ex * ex + ey * ey) < NORM_EPS) continue;
                            double b = atan2(ey, ex);
                            if (b > a && b < succ) succ = b;
                        }
                        if (succ < CUDART_INF) {
                            double d = fabs(succ - a);
                            if (d < min_gap) min_gap = d;
                        }
                    }
                    double wrap = fabs((2.0 * CUDART_PI + gmin) - gmax);
                    if (wrap < min_gap) min_gap = wrap;

                    double ideal = 2.0 * CUDART_PI / (double)deg;
                    double s = min_gap / ideal;
                    score  = (s < 1.0) ? s : 1.0;
                    counts = 1;
                }
            }
        }
    }

    block_reduce_add(score, out_score_sum);
    block_reduce_add_ll(counts, out_count);
}

template <typename scalar_t>
__global__ void crossing_angle_kernel(
    const scalar_t* __restrict__ pos_x,
    const scalar_t* __restrict__ pos_y,
    const int32_t*  __restrict__ edge_src,
    const int32_t*  __restrict__ edge_dst,
    const int64_t*  __restrict__ i_idx,
    const int64_t*  __restrict__ j_idx,
    int64_t n_pairs,
    double  ideal_angle,
    double*             __restrict__ out_score_sum,
    unsigned long long* __restrict__ out_score_count,
    unsigned long long* __restrict__ out_cross_count)
{
    int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    double    score_c = 0.0;
    long long score_n = 0;
    long long cross_n = 0;

    if (k < n_pairs) {
        int64_t ei = i_idx[k];
        int64_t ej = j_idx[k];

        int32_t s1 = edge_src[ei], t1 = edge_dst[ei];
        int32_t s2 = edge_src[ej], t2 = edge_dst[ej];

        bool distinct = (s1 != s2) && (s1 != t2) && (t1 != s2) && (t1 != t2);

        if (distinct) {
            double p1x = (double)pos_x[s1], p1y = (double)pos_y[s1];
            double p2x = (double)pos_x[t1], p2y = (double)pos_y[t1];
            double p3x = (double)pos_x[s2], p3y = (double)pos_y[s2];
            double p4x = (double)pos_x[t2], p4y = (double)pos_y[t2];

            double d1x = p2x - p1x, d1y = p2y - p1y;
            double d2x = p4x - p3x, d2y = p4y - p3y;

            double cross = d1x * d2y - d1y * d2x;

            if (fabs(cross) >= CROSS_EPS) {
                double dx = p3x - p1x;
                double dy = p3y - p1y;
                double t  = (dx * d2y - dy * d2x) / cross;
                double u  = (dx * d1y - dy * d1x) / cross;

                if (t > PARAM_EPS && t < 1.0 - PARAM_EPS &&
                    u > PARAM_EPS && u < 1.0 - PARAM_EPS) {
                    cross_n = 1;

                    double na = sqrt(d1x * d1x + d1y * d1y);
                    double nb = sqrt(d2x * d2x + d2y * d2y);

                    if (na >= NORM_EPS && nb >= NORM_EPS) {
                        double dot   = d1x * d2x + d1y * d2y;
                        double cos_a = fabs(dot) / (na * nb);
                        cos_a = fmin(fmax(cos_a, 0.0), 1.0);

                        double ang = acos(cos_a) * (180.0 / CUDART_PI);
                        ang = fmin(ang, 180.0 - ang);

                        double s = 1.0 - fabs(ang - ideal_angle) / ideal_angle;
                        score_c = fmax(0.0, s);
                        score_n = 1;
                    }
                }
            }
        }
    }

    block_reduce_add(score_c, out_score_sum);
    block_reduce_add_ll(score_n, out_score_count);
    block_reduce_add_ll(cross_n, out_cross_count);
}

template <typename scalar_t>
__global__ void stress_kernel(
    const scalar_t* __restrict__ pos_x,
    const scalar_t* __restrict__ pos_y,
    const int32_t*  __restrict__ pair_src,
    const int32_t*  __restrict__ pair_dst,
    const float*    __restrict__ pair_gdist,
    int64_t n_pairs,
    double  layout_scale,
    double*             __restrict__ out_stress_sum,
    unsigned long long* __restrict__ out_count)
{
    int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    double    contrib = 0.0;
    long long counts  = 0;

    if (k < n_pairs) {
        int32_t s = pair_src[k];
        int32_t d = pair_dst[k];
        double  g = (double)pair_gdist[k];

        if (g > 0.0) {
            double dx = (double)pos_x[d] - (double)pos_x[s];
            double dy = (double)pos_y[d] - (double)pos_y[s];
            double d_layout = sqrt(dx * dx + dy * dy) / layout_scale;

            double diff = d_layout - g;
            contrib = (diff * diff) / (g * g);
            counts  = 1;
        }
    }

    block_reduce_add(contrib, out_stress_sum);
    block_reduce_add_ll(counts, out_count);
}

template <typename scalar_t>
__global__ void node_occlusion_kernel(
    const scalar_t* __restrict__ pos_x,
    const scalar_t* __restrict__ pos_y,
    const scalar_t* __restrict__ radii,
    const int32_t*  __restrict__ sample_idx,
    int64_t n_samples,
    const int64_t*  __restrict__ cell_offsets,
    const int32_t*  __restrict__ cell_items,
    double  grid_min_x,
    double  grid_min_y,
    double  cell_size,
    int32_t grid_w,
    int32_t grid_h,
    unsigned long long* __restrict__ out_occluded)
{
    int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    long long occ = 0;

    if (k < n_samples) {
        int32_t i = sample_idx[k];
        double  qx = (double)pos_x[i];
        double  qy = (double)pos_y[i];
        double  qr = 4.0 * (double)radii[i];
        double  qr2 = qr * qr;

        int cx = (int)floor((qx - grid_min_x) / cell_size);
        int cy = (int)floor((qy - grid_min_y) / cell_size);

        bool found = false;
        for (int oy = -1; oy <= 1 && !found; ++oy) {
            int ny = cy + oy;
            if (ny < 0 || ny >= grid_h) continue;
            for (int ox = -1; ox <= 1 && !found; ++ox) {
                int nx = cx + ox;
                if (nx < 0 || nx >= grid_w) continue;

                int64_t cell = (int64_t)ny * grid_w + nx;
                int64_t beg  = cell_offsets[cell];
                int64_t end  = cell_offsets[cell + 1];

                for (int64_t p = beg; p < end; ++p) {
                    int32_t j = cell_items[p];
                    if (j == i) continue;
                    double dx = (double)pos_x[j] - qx;
                    double dy = (double)pos_y[j] - qy;

                    if (dx * dx + dy * dy <= qr2) { found = true; break; }
                }
            }
        }
        occ = found ? 1 : 0;
    }

    block_reduce_add_ll(occ, out_occluded);
}

#define MAX_K 32

template <typename scalar_t>
__global__ void neighborhood_preservation_kernel(
    const scalar_t* __restrict__ pos_x,
    const scalar_t* __restrict__ pos_y,
    const int32_t*  __restrict__ sample_idx,
    const int32_t*  __restrict__ topo_nbrs,
    const int32_t*  __restrict__ topo_counts,
    int64_t n_samples,
    int32_t k,
    const int64_t*  __restrict__ cell_offsets,
    const int32_t*  __restrict__ cell_items,
    double  grid_min_x,
    double  grid_min_y,
    double  cell_size,
    int32_t grid_w,
    int32_t grid_h,
    int64_t n_nodes,
    double*             __restrict__ out_score_sum,
    unsigned long long* __restrict__ out_count)
{
    int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;

    double    sc = 0.0;
    long long cn = 0;

    if (t < n_samples) {
        int32_t n_topo = topo_counts[t];

        if (n_topo > 0) {
            int32_t i = sample_idx[t];
            double  qx = (double)pos_x[i];
            double  qy = (double)pos_y[i];

            int want = k + 1;
            if (want > MAX_K + 1) want = MAX_K + 1;
            if ((int64_t)want > n_nodes) want = (int)n_nodes;

            double  best_d[MAX_K + 1];
            int32_t best_i[MAX_K + 1];
            int     n_best = 0;

            int cx = (int)floor((qx - grid_min_x) / cell_size);
            int cy = (int)floor((qy - grid_min_y) / cell_size);

            int max_ring = grid_w > grid_h ? grid_w : grid_h;
            for (int ring = 0; ring <= max_ring; ++ring) {
                if (n_best >= want && ring >= 1) {
                    double covered = (double)(ring - 1) * cell_size;
                    if (covered > 0.0 && best_d[n_best - 1] <= covered * covered) break;
                }

                int lo = -ring, hi = ring;
                for (int oy = lo; oy <= hi; ++oy) {
                    int ny = cy + oy;
                    if (ny < 0 || ny >= grid_h) continue;
                    for (int ox = lo; ox <= hi; ++ox) {

                        if (ring > 0 &&
                            ox != lo && ox != hi && oy != lo && oy != hi) continue;
                        int nx = cx + ox;
                        if (nx < 0 || nx >= grid_w) continue;

                        int64_t cell = (int64_t)ny * grid_w + nx;
                        int64_t beg  = cell_offsets[cell];
                        int64_t end  = cell_offsets[cell + 1];

                        for (int64_t p = beg; p < end; ++p) {
                            int32_t j = cell_items[p];
                            double ddx = (double)pos_x[j] - qx;
                            double ddy = (double)pos_y[j] - qy;
                            double d2  = ddx * ddx + ddy * ddy;

                            if (n_best == want && d2 >= best_d[n_best - 1]) continue;

                            int ins = (n_best < want) ? n_best : want - 1;
                            while (ins > 0 && best_d[ins - 1] > d2) {
                                best_d[ins] = best_d[ins - 1];
                                best_i[ins] = best_i[ins - 1];
                                --ins;
                            }
                            best_d[ins] = d2;
                            best_i[ins] = j;
                            if (n_best < want) ++n_best;
                        }
                    }
                }
            }

            int32_t spatial[MAX_K];
            int n_sp = 0;
            for (int a = 0; a < n_best && n_sp < k; ++a)
                if (best_i[a] != i) spatial[n_sp++] = best_i[a];

            int n_to = n_topo < k ? n_topo : k;

            int inter = 0;
            for (int a = 0; a < n_to; ++a) {
                int32_t nb = topo_nbrs[t * (int64_t)k + a];
                if (nb < 0) continue;
                for (int b = 0; b < n_sp; ++b)
                    if (spatial[b] == nb) { ++inter; break; }
            }
            int uni = n_to + n_sp - inter;

            sc = (uni > 0) ? (double)inter / (double)uni : 0.0;
            cn = 1;
        }
    }

    block_reduce_add(sc, out_score_sum);
    block_reduce_add_ll(cn, out_count);
}

template <typename scalar_t>
__global__ void grid_count_kernel(
    const scalar_t* __restrict__ pos_x,
    const scalar_t* __restrict__ pos_y,
    int64_t n_nodes,
    double  grid_min_x,
    double  grid_min_y,
    double  cell_size,
    int32_t grid_w,
    int32_t grid_h,
    int32_t* __restrict__ cell_of_node,
    unsigned int* __restrict__ cell_counts)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;

    int cx = (int)floor(((double)pos_x[i] - grid_min_x) / cell_size);
    int cy = (int)floor(((double)pos_y[i] - grid_min_y) / cell_size);
    cx = min(max(cx, 0), grid_w - 1);
    cy = min(max(cy, 0), grid_h - 1);

    int32_t cell = cy * grid_w + cx;
    cell_of_node[i] = cell;
    atomicAdd(&cell_counts[cell], 1u);
}

__global__ void grid_scatter_kernel(
    const int32_t* __restrict__ cell_of_node,
    int64_t n_nodes,
    const int64_t* __restrict__ cell_offsets,
    unsigned int*  __restrict__ cursor,
    int32_t*       __restrict__ cell_items)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;

    int32_t cell = cell_of_node[i];
    unsigned int slot = atomicAdd(&cursor[cell], 1u);
    cell_items[cell_offsets[cell] + slot] = (int32_t)i;
}

#define GRID_FOR(n) (int)(((n) + TPB - 1) / TPB)

#define DEFINE_LAUNCHERS(SUF, T)                                                \
extern "C" void launch_edge_length_stats_##SUF(                                 \
    const T* px, const T* py, const int32_t* es, const int32_t* ed,             \
    int64_t ne, double* osum, double* osq, cudaStream_t stream)                 \
{                                                                               \
    edge_length_stats_kernel<T><<<GRID_FOR(ne), TPB, 0, stream>>>(              \
        px, py, es, ed, ne, osum, osq);                                         \
}                                                                               \
                                                                                \
extern "C" void launch_angular_resolution_##SUF(                                \
    const T* px, const T* py, const int64_t* ao, const int32_t* ad,             \
    int64_t nn, double* osum, unsigned long long* ocnt, cudaStream_t stream)    \
{                                                                               \
    angular_resolution_kernel<T><<<GRID_FOR(nn), TPB, 0, stream>>>(             \
        px, py, ao, ad, nn, osum, ocnt);                                        \
}                                                                               \
                                                                                \
extern "C" void launch_crossing_angle_##SUF(                                    \
    const T* px, const T* py, const int32_t* es, const int32_t* ed,             \
    const int64_t* ii, const int64_t* ji, int64_t np, double ideal,             \
    double* osum, unsigned long long* oscnt, unsigned long long* occnt,         \
    cudaStream_t stream)                                                        \
{                                                                               \
    crossing_angle_kernel<T><<<GRID_FOR(np), TPB, 0, stream>>>(                 \
        px, py, es, ed, ii, ji, np, ideal, osum, oscnt, occnt);                 \
}                                                                               \
                                                                                \
extern "C" void launch_stress_##SUF(                                            \
    const T* px, const T* py, const int32_t* ps, const int32_t* pd,             \
    const float* pg, int64_t np, double scale,                                  \
    double* osum, unsigned long long* ocnt, cudaStream_t stream)                \
{                                                                               \
    stress_kernel<T><<<GRID_FOR(np), TPB, 0, stream>>>(                         \
        px, py, ps, pd, pg, np, scale, osum, ocnt);                             \
}                                                                               \
                                                                                \
extern "C" void launch_node_occlusion_##SUF(                                    \
    const T* px, const T* py, const T* rad, const int32_t* si, int64_t ns,      \
    const int64_t* co, const int32_t* ci,                                       \
    double gx, double gy, double cs, int32_t gw, int32_t gh,                     \
    unsigned long long* oocc, cudaStream_t stream)                              \
{                                                                               \
    node_occlusion_kernel<T><<<GRID_FOR(ns), TPB, 0, stream>>>(                 \
        px, py, rad, si, ns, co, ci, gx, gy, cs, gw, gh, oocc);                 \
}                                                                               \
                                                                                \
extern "C" void launch_neighborhood_preservation_##SUF(                         \
    const T* px, const T* py, const int32_t* si, const int32_t* tn,             \
    const int32_t* tc, int64_t ns, int32_t k,                                   \
    const int64_t* co, const int32_t* ci,                                       \
    double gx, double gy, double cs, int32_t gw, int32_t gh, int64_t nn,        \
    double* osum, unsigned long long* ocnt, cudaStream_t stream)                \
{                                                                               \
    neighborhood_preservation_kernel<T><<<GRID_FOR(ns), TPB, 0, stream>>>(      \
        px, py, si, tn, tc, ns, k, co, ci, gx, gy, cs, gw, gh, nn,              \
        osum, ocnt);                                                            \
}                                                                               \
                                                                                \
extern "C" void launch_grid_count_##SUF(                                        \
    const T* px, const T* py, int64_t nn,                                       \
    double gx, double gy, double cs, int32_t gw, int32_t gh,                    \
    int32_t* con, unsigned int* cc, cudaStream_t stream)                        \
{                                                                               \
    grid_count_kernel<T><<<GRID_FOR(nn), TPB, 0, stream>>>(                     \
        px, py, nn, gx, gy, cs, gw, gh, con, cc);                               \
}

DEFINE_LAUNCHERS(f32, float)
DEFINE_LAUNCHERS(f64, double)

extern "C" void launch_grid_scatter(
    const int32_t* con, int64_t nn, const int64_t* co,
    unsigned int* cur, int32_t* ci, cudaStream_t stream)
{
    grid_scatter_kernel<<<GRID_FOR(nn), TPB, 0, stream>>>(con, nn, co, cur, ci);
}

extern "C" const char* last_cuda_error() {
    cudaError_t e = cudaGetLastError();
    return (e == cudaSuccess) ? nullptr : cudaGetErrorString(e);
}
