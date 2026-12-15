#include "cumesh.h"
#include "../dtypes.cuh"
#include "../shared.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include <math_constants.h>

#ifdef _OPENMP
#include <omp.h>
#endif

// libstdc++ parallel mode: gives us `__gnu_parallel::nth_element`, an
// OpenMP-backed quickselect that parallelizes the per-pivot partition
// step. We only use it for the K-1 root partitions in process_root_node()
// (which runs OUTSIDE any omp parallel region, so the nested-parallelism
// hazard doesn't apply). The subtree nth_element calls in fill_node()
// stay on std:: because they execute inside an omp task and parallel mode
// would oversubscribe. Guarded so the file still builds with non-libstdc++
// front-ends (e.g. clang's libc++).
#if defined(_OPENMP) && defined(__GLIBCXX__)
#include <parallel/algorithm>
#define CUMESH_HAVE_GNU_PARALLEL 1
#else
#define CUMESH_HAVE_GNU_PARALLEL 0
#endif

#if defined(__CUDACC__)
#define CUMESH_HD_FORCEINLINE __host__ __device__ __forceinline__
#else
#define CUMESH_HD_FORCEINLINE inline
#endif


namespace cumesh {

namespace {

// Maximum supported branching factor. The K-segment bounds buffer is sized
// MAX_BF+1 so it fits in a stack-allocated array everywhere it's used.
constexpr int MAX_BF = 8;

struct HostFaceBB {
    float3 bb_min;
    float3 bb_max;
};

enum class SplitMode { Variance, Extent, X, Y, Z };

static inline SplitMode parse_split_mode(const std::string& s) {
    if (s == "variance") return SplitMode::Variance;
    if (s == "extent")   return SplitMode::Extent;
    if (s == "x")        return SplitMode::X;
    if (s == "y")        return SplitMode::Y;
    if (s == "z")        return SplitMode::Z;
    TORCH_CHECK(false,
                "build_bvh split_axis must be one of 'variance', 'extent', 'x', 'y', 'z'");
}

static inline float3 make_host_float3(float x, float y, float z) {
    return make_float3(x, y, z);
}

static inline float3 host_min3(const float3& a, const float3& b) {
    return make_float3(
        std::min(a.x, b.x),
        std::min(a.y, b.y),
        std::min(a.z, b.z));
}

static inline float3 host_max3(const float3& a, const float3& b) {
    return make_float3(
        std::max(a.x, b.x),
        std::max(a.y, b.y),
        std::max(a.z, b.z));
}

// float3 is CUDA's POD { float x, y, z; } with no padding, so an index 0/1/2
// into &v.x reproduces v.x / v.y / v.z and lets the compiler emit a plain
// scaled load instead of a chain of ternaries.
static inline float host_axis(const float3& v, int axis) {
    return (&v.x)[axis];
}

static inline int round_stack_size(int required) {
    if (required <= 16) return 16;
    if (required <= 32) return 32;
    if (required <= 64) return 64;
    if (required <= 128) return 128;
    if (required <= 256) return 256;
    return required;
}

// Root-node statistics produced by the prepass loop in build_bvh().
// The prepass already streams over h_faces / h_vertices to fill face_bbs[]
// and centroids[]; piggy-backing the global AABB + per-axis variance/extent
// reduction onto that same pass eliminates the standalone scan inside
// process_root_node(), which was DRAM-bandwidth bound (~27 MB) and didn't
// scale with thread count.
struct RootPrecomputed {
    float3 bb_min;
    float3 bb_max;
    int axis_full;
};

// Pick the split axis for [begin, end) given a separate centroid array.
// Used for stage-≥1 splits where the segment is a strict subset of the
// node range; the whole-node case is handled in fill_node by fusing the
// axis statistics into the AABB scan. In "variance" mode we use a
// single-pass formula (Σx, Σx²; var = E[x²] - E[x]²) with double accumulators
// to avoid the catastrophic cancellation that pure single-precision suffers
// on large counts.
static inline int choose_split_axis(
    const int* __restrict__ prims,
    const float3* __restrict__ centroids,
    int begin,
    int end,
    SplitMode mode
) {
    if (mode == SplitMode::X) return 0;
    if (mode == SplitMode::Y) return 1;
    if (mode == SplitMode::Z) return 2;

    const int count = end - begin;
    if (count <= 1) return 0;

    if (mode == SplitMode::Variance) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        double sx2 = 0.0, sy2 = 0.0, sz2 = 0.0;
        for (int i = begin; i < end; ++i) {
            const float3 c = centroids[prims[i]];
            sx  += c.x;            sy  += c.y;            sz  += c.z;
            sx2 += double(c.x) * c.x;
            sy2 += double(c.y) * c.y;
            sz2 += double(c.z) * c.z;
        }
        const double inv = 1.0 / double(count);
        const double mx = sx * inv, my = sy * inv, mz = sz * inv;
        const double vx = sx2 * inv - mx * mx;
        const double vy = sy2 * inv - my * my;
        const double vz = sz2 * inv - mz * mz;
        return (vx >= vy && vx >= vz) ? 0 : (vy >= vz ? 1 : 2);
    }

    // Extent mode
    float3 cmin = make_host_float3(
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity());
    float3 cmax = make_host_float3(
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity());
    for (int i = begin; i < end; ++i) {
        const float3 c = centroids[prims[i]];
        cmin = host_min3(cmin, c);
        cmax = host_max3(cmax, c);
    }
    const float ex = cmax.x - cmin.x;
    const float ey = cmax.y - cmin.y;
    const float ez = cmax.z - cmin.z;
    return (ex >= ey && ex >= ez) ? 0 : (ey >= ez ? 1 : 2);
}

struct HostBuildContext {
    // Raw uninitialized node buffer. We deliberately allocate via
    // `new BvhNode[N]` (no parentheses) so a POD `BvhNode` is left
    // *uninitialized*: physical pages are only faulted in on first write,
    // which keeps the up-front cost proportional to the actual node count
    // rather than to the conservative capacity. std::vector::assign / resize
    // would value-initialize all elements and is a major cost at 750k+ F.
    std::unique_ptr<BvhNode[]> node_buf;
    int node_capacity = 0;
    std::atomic<int> next_node{1};  // 0 is the root, claimed by the driver.
    std::vector<int> prims;
    const HostFaceBB* face_bbs = nullptr;
    const float3* centroids = nullptr;
    BvhOptions options;
    SplitMode split_mode = SplitMode::Variance;
    // Subtrees with fewer than this many faces are built inline; larger ones
    // become real OpenMP tasks. Tuned per build at the driver.
    int task_cutoff = 1024;
    // Filled in by the driver after all tasks complete (single-threaded scan).
    BvhStats stats;
};

static void fill_node(HostBuildContext& ctx, int node_idx, int begin, int end, int depth) {
    const int count = end - begin;
    BvhNode& node = ctx.node_buf[node_idx];
    const SplitMode mode = ctx.split_mode;

    // Fused single-pass scan over prims[begin..end):
    //   * node AABB from face_bbs (always required)
    //   * per-axis Σ centroid and Σ centroid² for SplitMode::Variance
    //   * per-axis min/max centroid for SplitMode::Extent
    // X/Y/Z modes use a fixed axis and skip the centroid stats entirely.
    // Tier 3: this folds what used to be a second whole-range scan inside
    // choose_split_axis() at stage 0 into the AABB pass, saving one ~9 MB
    // pass over centroids[] at the root. We deliberately keep the separate
    // centroids[] array (Tier 2 was reverted) because the nth_element
    // comparator is the hottest loop in the build and a 12 B centroid load
    // is ~2x cheaper than reconstructing the midpoint from face_bbs.
    const HostFaceBB* __restrict__ face_bbs = ctx.face_bbs;
    const float3*    __restrict__ centroids = ctx.centroids;
    const int*       __restrict__ prims_ptr = ctx.prims.data();
    float3 bb_min = make_host_float3(
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::infinity());
    float3 bb_max = make_host_float3(
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity());
    double sx = 0.0, sy = 0.0, sz = 0.0;
    double sx2 = 0.0, sy2 = 0.0, sz2 = 0.0;
    float cmin_x =  std::numeric_limits<float>::infinity();
    float cmin_y =  std::numeric_limits<float>::infinity();
    float cmin_z =  std::numeric_limits<float>::infinity();
    float cmax_x = -std::numeric_limits<float>::infinity();
    float cmax_y = -std::numeric_limits<float>::infinity();
    float cmax_z = -std::numeric_limits<float>::infinity();
    const bool need_var    = (mode == SplitMode::Variance);
    const bool need_extent = (mode == SplitMode::Extent);
    for (int i = begin; i < end; ++i) {
        const int prim = prims_ptr[i];
        const HostFaceBB& fb = face_bbs[prim];
        bb_min = host_min3(bb_min, fb.bb_min);
        bb_max = host_max3(bb_max, fb.bb_max);
        if (need_var) {
            const float3 c = centroids[prim];
            sx  += c.x;             sy  += c.y;             sz  += c.z;
            sx2 += double(c.x) * c.x;
            sy2 += double(c.y) * c.y;
            sz2 += double(c.z) * c.z;
        } else if (need_extent) {
            const float3 c = centroids[prim];
            cmin_x = std::min(cmin_x, c.x); cmax_x = std::max(cmax_x, c.x);
            cmin_y = std::min(cmin_y, c.y); cmax_y = std::max(cmax_y, c.y);
            cmin_z = std::min(cmin_z, c.z); cmax_z = std::max(cmax_z, c.z);
        }
    }
    const float eps = std::max(0.0f, ctx.options.spatial_eps);
    node.bb_min = make_host_float3(bb_min.x - eps, bb_min.y - eps, bb_min.z - eps);
    node.bb_max = make_host_float3(bb_max.x + eps, bb_max.y + eps, bb_max.z + eps);
    // Stash depth in the unused `reserved` field for the post-build stats
    // walk; the GPU query kernel never reads it.
    node.reserved = depth;

    const bool hit_depth_limit = ctx.options.max_depth > 0 && depth >= ctx.options.max_depth;
    if (count <= ctx.options.leaf_size || hit_depth_limit || count <= 1) {
        node.start = begin;
        node.count = count;
        node.is_leaf = 1;
        return;
    }

    // Pick the *whole-range* split axis from the fused stats. This is the
    // axis the K-split's stage-0 will use; later stages bisect each child
    // sub-range and recompute their own axis via choose_split_axis().
    int axis_full;
    if (mode == SplitMode::X) {
        axis_full = 0;
    } else if (mode == SplitMode::Y) {
        axis_full = 1;
    } else if (mode == SplitMode::Z) {
        axis_full = 2;
    } else if (mode == SplitMode::Variance) {
        const double inv = 1.0 / double(count);
        const double mx = sx * inv, my = sy * inv, mz = sz * inv;
        const double vx = sx2 * inv - mx * mx;
        const double vy = sy2 * inv - my * my;
        const double vz = sz2 * inv - mz * mz;
        axis_full = (vx >= vy && vx >= vz) ? 0 : (vy >= vz ? 1 : 2);
    } else {
        const float ex = cmax_x - cmin_x;
        const float ey = cmax_y - cmin_y;
        const float ez = cmax_z - cmin_z;
        axis_full = (ex >= ey && ex >= ez) ? 0 : (ey >= ez ? 1 : 2);
    }

    // build_bvh() enforces branching_factor to be a power of 2 so the range
    // can be split into K equal segments via log2(K) stages of midpoint
    // std::nth_element (O(N) per stage) instead of one std::sort (O(N log N)).
    //
    // To match cubvh's tree quality, the split axis is chosen *per sub-segment
    // per stage* (rather than once for the whole node). This yields better
    // axis-aligned partitions when the children span different aspect ratios.
    const int K = ctx.options.branching_factor;

    // bounds[0..K] holds segment boundaries inside ctx.prims; we start with
    // [begin, end) as one segment and bisect each existing segment at its
    // midpoint per stage. MAX_BF caps the supported branching factor.
    int bounds[MAX_BF + 1];
    bounds[0] = begin;
    bounds[K] = end;
    int num_segs = 1;
    int stride = K;
    bool first_stage = true;
    while (stride > 1) {
        const int half = stride / 2;
        for (int seg = 0; seg < num_segs; ++seg) {
            const int b = bounds[seg * stride];
            const int e = bounds[(seg + 1) * stride];
            const int n = e - b;
            const int m = b + n / 2;
            if (m > b && m < e) {
                const int axis = first_stage
                    ? axis_full
                    : choose_split_axis(prims_ptr, centroids, b, e, mode);
                std::nth_element(
                    ctx.prims.begin() + b,
                    ctx.prims.begin() + m,
                    ctx.prims.begin() + e,
                    [&](int lhs, int rhs) {
                        const float ka = host_axis(centroids[lhs], axis);
                        const float kb = host_axis(centroids[rhs], axis);
                        if (ka == kb) return lhs < rhs;
                        return ka < kb;
                    });
            }
            bounds[seg * stride + half] = m;
        }
        num_segs *= 2;
        stride = half;
        first_stage = false;
    }

    // Allocate K contiguous child node slots atomically. The pre-allocated
    // `ctx.node_buf` buffer must be large enough; build_bvh() picks an upper
    // bound and we hard-fail rather than reallocate (which would be racy).
    const int first_child = ctx.next_node.fetch_add(K, std::memory_order_relaxed);
    TORCH_CHECK(first_child + K <= ctx.node_capacity,
                "build_bvh: node buffer overflow (next_node=",
                first_child + K, ", capacity=", ctx.node_capacity,
                "); increase the upper bound or check pathological tree shape");
    node.start = first_child;
    node.count = K;
    node.is_leaf = 0;

    // Spawn a real task for every child whose range is large enough to
    // amortize OpenMP task overhead; smaller ranges execute inline (the
    // `if(...)` clause makes the task be run immediately by the encountering
    // thread). All siblings are independent because each writes disjoint
    // node slots and operates on a disjoint `prims[begin, end)` range.
    const int cutoff = ctx.task_cutoff;
    for (int c = 0; c < K; ++c) {
        const int cidx = first_child + c;
        const int cb = bounds[c];
        const int ce = bounds[c + 1];
        const bool spawn = (ce - cb) >= cutoff;
        #pragma omp task if(spawn) firstprivate(cidx, cb, ce) shared(ctx) default(shared)
        fill_node(ctx, cidx, cb, ce, depth + 1);
    }
}

// Build the BVH root node directly on the driver thread, OUTSIDE any
// `omp parallel` region. The root AABB + per-axis statistics are passed
// in already reduced (computed by the prepass loop in build_bvh()) so the
// previously standalone DRAM-bandwidth-bound scan over face_bbs/centroids
// is gone. What remains is purely compute: K-1 serial std::nth_element
// partitions, which dominate this function's cost (~6 ms at F=750k).
//
// Postcondition on success: node 0 is filled. If the root is a non-leaf,
// it has claimed K contiguous child slots (next_node = 1+K) and
// out_child_bounds[0..K] holds the K sub-ranges inside ctx.prims. If the
// root is a leaf, *out_is_leaf is set to true and no children are claimed.
static void process_root_node(
    HostBuildContext& ctx,
    int F,
    const RootPrecomputed& pre,
    int (&out_child_bounds)[MAX_BF + 1],
    bool* out_is_leaf
) {
    *out_is_leaf = false;
    BvhNode& root = ctx.node_buf[0];
    const SplitMode mode = ctx.split_mode;
    const float3* __restrict__ centroids = ctx.centroids;
    const int*    __restrict__ prims_ptr = ctx.prims.data();

    const float eps = std::max(0.0f, ctx.options.spatial_eps);
    root.bb_min = make_host_float3(pre.bb_min.x - eps, pre.bb_min.y - eps, pre.bb_min.z - eps);
    root.bb_max = make_host_float3(pre.bb_max.x + eps, pre.bb_max.y + eps, pre.bb_max.z + eps);
    root.reserved = 0;

    const bool hit_depth_limit = ctx.options.max_depth > 0 && 0 >= ctx.options.max_depth;
    if (F <= ctx.options.leaf_size || hit_depth_limit || F <= 1) {
        root.start = 0;
        root.count = F;
        root.is_leaf = 1;
        *out_is_leaf = true;
        return;
    }

    const int axis_full = pre.axis_full;

    // K-stage bisection identical in structure to fill_node, but executed
    // on the driver thread (outside any omp parallel region). The K-1
    // partitions are issued sequentially, each as one __gnu_parallel::
    // nth_element call that uses the *full* thread pool. We tried
    // parallelizing stage 1 across an outer `omp parallel num_threads(num_segs)`
    // team (each outer thread running a nested gnu_parallel at
    // total_threads/num_segs inner width, with omp_set_max_active_levels(2)
    // and per-thread omp_set_num_threads() for the inner team size) and it
    // was a net loss at F=750k, T=16:
    //   * stage-1 partition was already bandwidth-bound at 8T+, so
    //     halving the inner thread count didn't double the speedup.
    //   * Opening any `omp parallel` region inside process_root_node()
    //     polluted thread/cache state for the K-subtree dispatcher that
    //     follows, regressing the subtree phase by ~3-4 ms. Even with
    //     the inner branch fully serialized (std::nth_element instead of
    //     gnu_parallel), just having the outer parallel region cost
    //     the subtree phase the same ~3-4 ms.
    // Net total time went from 34 ms (this code) to 40-41 ms across all
    // tested nested configurations. Keep the simple sequential loop.
    const int K = ctx.options.branching_factor;
    out_child_bounds[0] = 0;
    out_child_bounds[K] = F;
    int num_segs = 1;
    int stride = K;
    bool first_stage = true;
    while (stride > 1) {
        const int half = stride / 2;
        for (int seg = 0; seg < num_segs; ++seg) {
            const int b = out_child_bounds[seg * stride];
            const int e = out_child_bounds[(seg + 1) * stride];
            const int n = e - b;
            const int m = b + n / 2;
            if (m > b && m < e) {
                const int axis = first_stage
                    ? axis_full
                    : choose_split_axis(prims_ptr, centroids, b, e, mode);
                // Parallel quickselect: the partition step inside
                // nth_element is data-parallel and the comparator is
                // cheap (two indirect float loads + compare). At F=750k,
                // this saves ~3-4 ms over std::nth_element at 16T.
                // Safe here because process_root_node() is called from
                // the driver thread, NOT inside any omp parallel region.
#if CUMESH_HAVE_GNU_PARALLEL
                __gnu_parallel::nth_element(
#else
                std::nth_element(
#endif
                    ctx.prims.begin() + b,
                    ctx.prims.begin() + m,
                    ctx.prims.begin() + e,
                    [&](int lhs, int rhs) {
                        const float ka = host_axis(centroids[lhs], axis);
                        const float kb = host_axis(centroids[rhs], axis);
                        if (ka == kb) return lhs < rhs;
                        return ka < kb;
                    });
            }
            out_child_bounds[seg * stride + half] = m;
        }
        num_segs *= 2;
        stride = half;
        first_stage = false;
    }

    const int first_child = ctx.next_node.fetch_add(K, std::memory_order_relaxed);
    TORCH_CHECK(first_child + K <= ctx.node_capacity,
                "build_bvh: node buffer overflow at root (next_node=",
                first_child + K, ", capacity=", ctx.node_capacity, ")");
    root.start = first_child;
    root.count = K;
    root.is_leaf = 0;
}

CUMESH_HD_FORCEINLINE float3 add3(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

CUMESH_HD_FORCEINLINE float3 sub3(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

CUMESH_HD_FORCEINLINE float3 mul3(const float3& a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

CUMESH_HD_FORCEINLINE float dot3(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

CUMESH_HD_FORCEINLINE float3 cross3(const float3& a, const float3& b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

CUMESH_HD_FORCEINLINE float dist_sq3(const float3& a, const float3& b) {
    const float3 d = sub3(a, b);
    return dot3(d, d);
}

CUMESH_HD_FORCEINLINE float clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

CUMESH_HD_FORCEINLINE float aabb_dist_sq(const BvhNode& node, const float3& p) {
    const float dx = fmaxf(fmaxf(node.bb_min.x - p.x, p.x - node.bb_max.x), 0.0f);
    const float dy = fmaxf(fmaxf(node.bb_min.y - p.y, p.y - node.bb_max.y), 0.0f);
    const float dz = fmaxf(fmaxf(node.bb_min.z - p.z, p.z - node.bb_max.z), 0.0f);
    return dx * dx + dy * dy + dz * dz;
}

struct ClosestResult {
    float3 point;
    float3 bary;
    float dist_sq;
    int hit_type;
    int local_index;
};

CUMESH_HD_FORCEINLINE float3 barycentric_on_triangle(
    const float3& p,
    const float3& a,
    const float3& b,
    const float3& c
) {
    const float3 v0 = sub3(b, a);
    const float3 v1 = sub3(c, a);
    const float3 v2 = sub3(p, a);
    const float d00 = dot3(v0, v0);
    const float d01 = dot3(v0, v1);
    const float d11 = dot3(v1, v1);
    const float d20 = dot3(v2, v0);
    const float d21 = dot3(v2, v1);
    const float denom = d00 * d11 - d01 * d01;
    if (fabsf(denom) < 1e-30f) {
        return make_float3(1.0f, 0.0f, 0.0f);
    }
    const float v = (d11 * d20 - d01 * d21) / denom;
    const float w = (d00 * d21 - d01 * d20) / denom;
    const float u = 1.0f - v - w;
    return make_float3(u, v, w);
}

CUMESH_HD_FORCEINLINE ClosestResult closest_on_segment(
    const float3& p,
    const float3& a,
    const float3& b,
    int local_edge,
    int local_v0,
    int local_v1,
    float hit_eps
) {
    const float3 ab = sub3(b, a);
    const float denom = dot3(ab, ab);
    float t = 0.0f;
    if (denom > 1e-30f) {
        t = clamp01(dot3(sub3(p, a), ab) / denom);
    }
    ClosestResult out;
    out.point = add3(a, mul3(ab, t));
    out.dist_sq = dist_sq3(p, out.point);
    if (t <= hit_eps) {
        out.hit_type = BVH_HIT_VERTEX;
        out.local_index = local_v0;
    } else if (t >= 1.0f - hit_eps) {
        out.hit_type = BVH_HIT_VERTEX;
        out.local_index = local_v1;
    } else {
        out.hit_type = BVH_HIT_EDGE;
        out.local_index = local_edge;
    }
    out.bary = make_float3(0.0f, 0.0f, 0.0f);
    if (local_v0 == 0) out.bary.x = 1.0f - t;
    if (local_v0 == 1) out.bary.y = 1.0f - t;
    if (local_v0 == 2) out.bary.z = 1.0f - t;
    if (local_v1 == 0) out.bary.x = t;
    if (local_v1 == 1) out.bary.y = t;
    if (local_v1 == 2) out.bary.z = t;
    return out;
}

CUMESH_HD_FORCEINLINE ClosestResult closest_on_triangle(
    const float3& p,
    const float3& a,
    const float3& b,
    const float3& c,
    float hit_eps
) {
    const float3 ab = sub3(b, a);
    const float3 ac = sub3(c, a);
    const float3 ap = sub3(p, a);
    const float d1 = dot3(ab, ap);
    const float d2 = dot3(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) {
        return {a, make_float3(1.0f, 0.0f, 0.0f), dist_sq3(p, a), BVH_HIT_VERTEX, 0};
    }

    const float3 bp = sub3(p, b);
    const float d3 = dot3(ab, bp);
    const float d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) {
        return {b, make_float3(0.0f, 1.0f, 0.0f), dist_sq3(p, b), BVH_HIT_VERTEX, 1};
    }

    const float3 cp = sub3(p, c);
    const float d5 = dot3(ab, cp);
    const float d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) {
        return {c, make_float3(0.0f, 0.0f, 1.0f), dist_sq3(p, c), BVH_HIT_VERTEX, 2};
    }

    // Past the 3 vertex Voronoi regions: closest point is on an edge or
    // the interior. Ericson's edge dispatch (`vc = d1*d4 - d3*d2` etc.)
    // is a product-of-dot-products and loses precision on sliver
    // triangles for both edge and face sub-cases. Use IQ plane projection
    // unconditionally:
    //   n = cross(ab, ac); q = p - n * (dot(ap,n)/dot(n,n));
    // Bary is recovered via scalar triple products with the same n; both
    // numerator and denominator scale with |n|, so bary stays bounded
    // even for slivers (no 1/area amplification).
    // Self-classify face vs. edge via bary signs: if all >= 0 the closest
    // point is q on the face; otherwise the closest point lies on one of
    // the three edges and we take the min of `closest_on_segment` calls.
    const float3 n = cross3(ab, ac);
    const float nn = dot3(n, n);
    ClosestResult out;
    if (nn > 1e-30f) {
        const float inv_nn = 1.0f / nn;
        const float pn = dot3(ap, n);
        const float3 q = sub3(p, mul3(n, pn * inv_nn));
        const float3 qa = sub3(q, a);
        const float bv = dot3(cross3(qa, ac), n) * inv_nn;
        const float bw = dot3(cross3(ab, qa), n) * inv_nn;
        const float bu = 1.0f - bv - bw;
        if (bu >= 0.0f && bv >= 0.0f && bw >= 0.0f) {
            out.point = q;
            out.bary = make_float3(bu, bv, bw);
            out.dist_sq = (pn * pn) * inv_nn;
            out.hit_type = BVH_HIT_FACE;
            out.local_index = 0;
        } else {
            ClosestResult e0 = closest_on_segment(p, a, b, 0, 0, 1, hit_eps);
            ClosestResult e1 = closest_on_segment(p, b, c, 1, 1, 2, hit_eps);
            ClosestResult e2 = closest_on_segment(p, c, a, 2, 2, 0, hit_eps);
            out = e0;
            if (e1.dist_sq < out.dist_sq) out = e1;
            if (e2.dist_sq < out.dist_sq) out = e2;
            return out;
        }
    } else {
        // Fully degenerate triangle: fall back to min edge distance.
        ClosestResult e0 = closest_on_segment(p, a, b, 0, 0, 1, hit_eps);
        ClosestResult e1 = closest_on_segment(p, b, c, 1, 1, 2, hit_eps);
        ClosestResult e2 = closest_on_segment(p, c, a, 2, 2, 0, hit_eps);
        out = e0;
        if (e1.dist_sq < out.dist_sq) out = e1;
        if (e2.dist_sq < out.dist_sq) out = e2;
        return out;
    }

    const float max_bary = fmaxf(out.bary.x, fmaxf(out.bary.y, out.bary.z));
    if (max_bary >= 1.0f - hit_eps) {
        out.hit_type = BVH_HIT_VERTEX;
        out.local_index = (out.bary.x >= out.bary.y && out.bary.x >= out.bary.z) ? 0 :
                          (out.bary.y >= out.bary.z ? 1 : 2);
    } else if (out.bary.z <= hit_eps) {
        out.hit_type = BVH_HIT_EDGE;
        out.local_index = 0;
    } else if (out.bary.x <= hit_eps) {
        out.hit_type = BVH_HIT_EDGE;
        out.local_index = 1;
    } else if (out.bary.y <= hit_eps) {
        out.hit_type = BVH_HIT_EDGE;
        out.local_index = 2;
    }
    return out;
}

CUMESH_HD_FORCEINLINE int local_edge_to_global(int3 face_edges, int local_edge) {
    return local_edge == 0 ? face_edges.x : (local_edge == 1 ? face_edges.y : face_edges.z);
}

CUMESH_HD_FORCEINLINE int local_vertex_to_global(int3 face, int local_vertex) {
    return local_vertex == 0 ? face.x : (local_vertex == 1 ? face.y : face.z);
}

CUMESH_HD_FORCEINLINE bool candidate_is_better(
    float cand_dist_sq,
    int cand_hit_index,
    float best_dist_sq,
    int best_hit_index,
    float tie_eps_sq
) {
    if (cand_dist_sq < best_dist_sq - tie_eps_sq) return true;
    if (fabsf(cand_dist_sq - best_dist_sq) <= tie_eps_sq && cand_hit_index < best_hit_index) return true;
    return false;
}

// Squared distance from `p` to segment (a, b). Guards zero-length edges
// (degenerate a == b) by clamping the parameter to t=0.
CUMESH_HD_FORCEINLINE float segment_dist_sq(
    const float3& p,
    const float3& a,
    const float3& b
) {
    const float3 ab = sub3(b, a);
    const float3 ap = sub3(p, a);
    const float denom = dot3(ab, ab);
    float t = 0.0f;
    if (denom > 0.0f) {
        t = clamp01(dot3(ap, ab) / denom);
    }
    const float3 d = sub3(ap, mul3(ab, t));
    return dot3(d, d);
}

CUMESH_HD_FORCEINLINE float3 closest_point_on_segment(
    const float3& p,
    const float3& a,
    const float3& b
) {
    const float3 ab = sub3(b, a);
    const float denom = dot3(ab, ab);
    const float t = denom > 0.0f
        ? clamp01(dot3(sub3(p, a), ab) / denom)
        : 0.0f;
    return add3(a, mul3(ab, t));
}

CUMESH_HD_FORCEINLINE void consider_primitive_point(
    const float3& query,
    const float3& candidate,
    int candidate_id,
    float tie_eps_sq,
    float& best_dist_sq,
    float3& best_point,
    int& best_id
) {
    const float candidate_dist_sq = dist_sq3(query, candidate);
    if (best_id < 0 || candidate_is_better(
            candidate_dist_sq, candidate_id,
            best_dist_sq, best_id, tie_eps_sq)) {
        best_dist_sq = candidate_dist_sq;
        best_point = candidate;
        best_id = candidate_id;
    }
}

// Squared point-to-triangle distance. Pass-1 hot loop in the BVH
// closest-point kernel — drops the barycentric and hit-type bookkeeping
// that `closest_on_triangle` does. Only the 3 vertex Voronoi regions are
// early-returned via Ericson's stable d_i dot tests; all other cases
// (edges and interior) go through IQ plane projection with an inside
// self-test. The edge dispatch (`vc/vb/va = product of dots`) was
// dropped because it loses precision on slivers identically to the face
// branch, while adding ~3 branches and not eliminating the IQ work in
// the non-vertex path.
CUMESH_HD_FORCEINLINE float tri_dist_sq_fast(
    const float3& p,
    const float3& a,
    const float3& b,
    const float3& c
) {
    const float3 ab = sub3(b, a);
    const float3 ac = sub3(c, a);
    const float3 ap = sub3(p, a);
    const float d1 = dot3(ab, ap);
    const float d2 = dot3(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dist_sq3(p, a);

    const float3 bp = sub3(p, b);
    const float d3 = dot3(ab, bp);
    const float d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dist_sq3(p, b);

    const float3 cp = sub3(p, c);
    const float d5 = dot3(ab, cp);
    const float d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dist_sq3(p, c);

    // Non-vertex region: IQ plane projection with bary self-test.
    const float3 n = cross3(ab, ac);
    const float nn = dot3(n, n);
    if (nn > 1e-30f) {
        const float inv_nn = 1.0f / nn;
        const float pn = dot3(ap, n);
        const float3 q = sub3(p, mul3(n, pn * inv_nn));
        const float3 qa = sub3(q, a);
        const float bv = dot3(cross3(qa, ac), n) * inv_nn;
        const float bw = dot3(cross3(ab, qa), n) * inv_nn;
        const float bu = 1.0f - bv - bw;
        if (bu >= 0.0f && bv >= 0.0f && bw >= 0.0f) {
            return (pn * pn) * inv_nn;
        }
    }
    return fminf(fminf(segment_dist_sq(p, a, b),
                       segment_dist_sq(p, b, c)),
                 segment_dist_sq(p, c, a));
}

// ---------------------------------------------------------------------------
// L1 (Manhattan) closest-point primitives.
// ---------------------------------------------------------------------------
// The L1 closest point on a triangle is NOT the L2 closest point: |·|_1 is
// piecewise-linear, so the minimum of |p - x|_1 over a triangle T is
// always attained at a "corner" of the partition of T by the 3
// axis-aligned planes through p (planes x = p_x, y = p_y, z = p_z).
// The complete candidate set has at most 15 points:
//   1. the 3 triangle vertices,
//   2. for each triangle edge, the up to 3 points where the edge crosses
//      one of the axis planes (edge break-points),
//   3. for each pair of axis planes, the unique point on the triangle
//      plane satisfying both planes (interior axis-pair intersections),
//      filtered to those that fall inside the triangle.
// We enumerate all candidates and take the minimum L1 distance. AABB-L1
// pruning uses the standard "sum of axis clamp distances" formula, which
// is a tight L1 lower bound on |p - x|_1 for any x in the AABB.

CUMESH_HD_FORCEINLINE float l1_norm3(const float3& v) {
    return fabsf(v.x) + fabsf(v.y) + fabsf(v.z);
}

CUMESH_HD_FORCEINLINE float aabb_dist_l1(const BvhNode& node, const float3& p) {
    const float dx = fmaxf(fmaxf(node.bb_min.x - p.x, p.x - node.bb_max.x), 0.0f);
    const float dy = fmaxf(fmaxf(node.bb_min.y - p.y, p.y - node.bb_max.y), 0.0f);
    const float dz = fmaxf(fmaxf(node.bb_min.z - p.z, p.z - node.bb_max.z), 0.0f);
    return dx + dy + dz;
}

// Pass-1 hot loop for L1 BVH leaf traversal: returns just the L1 distance.
CUMESH_HD_FORCEINLINE float tri_dist_l1_fast(
    const float3& p,
    const float3& a,
    const float3& b,
    const float3& c
) {
    // 1. Vertex candidates.
    float best = l1_norm3(sub3(p, a));
    best = fminf(best, l1_norm3(sub3(p, b)));
    best = fminf(best, l1_norm3(sub3(p, c)));

    // 2. Edge break-points: per edge u->v, the L1 distance is convex
    //    piecewise-linear in t with break-points at t_k = (p_k - u_k) /
    //    (v_k - u_k) for each axis k where the edge is not perpendicular
    //    to that axis. Endpoints (t = 0, 1) are covered by case 1.
    #pragma unroll
    for (int e = 0; e < 3; ++e) {
        float3 u, v;
        if      (e == 0) { u = a; v = b; }
        else if (e == 1) { u = b; v = c; }
        else             { u = c; v = a; }
        const float ds[3] = {v.x - u.x, v.y - u.y, v.z - u.z};
        const float us[3] = {u.x, u.y, u.z};
        const float ps[3] = {p.x, p.y, p.z};
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (fabsf(ds[k]) < 1e-30f) continue;
            const float t = (ps[k] - us[k]) / ds[k];
            if (t <= 0.0f || t >= 1.0f) continue;
            const float3 x = make_float3(
                us[0] + t * ds[0],
                us[1] + t * ds[1],
                us[2] + t * ds[2]);
            best = fminf(best, l1_norm3(sub3(p, x)));
        }
    }

    // 3. Face-interior axis-pair intersections: for each pair of axis
    //    planes (x_i = p_i, x_j = p_j), the unique point on the triangle
    //    plane satisfying both. Inside-triangle filter via barycentrics.
    const float3 ab = sub3(b, a);
    const float3 ac = sub3(c, a);
    const float3 n  = cross3(ab, ac);
    if (dot3(n, n) > 1e-30f) {
        const float ns[3] = {n.x, n.y, n.z};
        const float as_[3] = {a.x, a.y, a.z};
        const float ps[3] = {p.x, p.y, p.z};
        const float dan = ns[0]*as_[0] + ns[1]*as_[1] + ns[2]*as_[2];
        const float d00 = dot3(ab, ab);
        const float d01 = dot3(ab, ac);
        const float d11 = dot3(ac, ac);
        const float denom = d00 * d11 - d01 * d01;
        if (denom > 1e-30f) {
            const float inv_denom = 1.0f / denom;
            #pragma unroll
            for (int kfix = 0; kfix < 3; ++kfix) {
                if (fabsf(ns[kfix]) < 1e-30f) continue;
                const int i = (kfix + 1) % 3;
                const int j = (kfix + 2) % 3;
                const float x_kfix = (dan - ns[i] * ps[i] - ns[j] * ps[j]) / ns[kfix];
                float xs[3];
                xs[i] = ps[i];
                xs[j] = ps[j];
                xs[kfix] = x_kfix;
                const float3 x = make_float3(xs[0], xs[1], xs[2]);
                const float3 v2 = sub3(x, a);
                const float d20 = dot3(v2, ab);
                const float d21 = dot3(v2, ac);
                const float bv = (d11 * d20 - d01 * d21) * inv_denom;
                const float bw = (d00 * d21 - d01 * d20) * inv_denom;
                const float bu = 1.0f - bv - bw;
                if (bu < 0.0f || bv < 0.0f || bw < 0.0f) continue;
                best = fminf(best, l1_norm3(sub3(p, x)));
            }
        }
    }
    return best;
}

// Full pass-2 L1 closest-point: returns winning point, barycentrics, and
// hit_type/local_index (face/edge/vertex). The dist_sq field semantically
// holds the linear L1 distance, not a squared value, in L1 mode; the
// kernel writes it out directly without sqrtf.

CUMESH_HD_FORCEINLINE void consider_l1_candidate(
    ClosestResult& best,
    const float3& p,
    const float3& x,
    float bu, float bv, float bw,
    int hit_type, int local_index
) {
    const float d = l1_norm3(sub3(p, x));
    if (d < best.dist_sq) {
        best.dist_sq = d;
        best.point = x;
        best.bary = make_float3(bu, bv, bw);
        best.hit_type = hit_type;
        best.local_index = local_index;
    }
}

CUMESH_HD_FORCEINLINE ClosestResult closest_on_triangle_l1(
    const float3& p,
    const float3& a,
    const float3& b,
    const float3& c,
    float hit_eps
) {
    ClosestResult best;
    best.dist_sq = FLT_MAX;
    best.point = a;
    best.bary = make_float3(1.0f, 0.0f, 0.0f);
    best.hit_type = BVH_HIT_VERTEX;
    best.local_index = 0;

    // 1. Vertex candidates.
    consider_l1_candidate(best, p, a, 1.0f, 0.0f, 0.0f, BVH_HIT_VERTEX, 0);
    consider_l1_candidate(best, p, b, 0.0f, 1.0f, 0.0f, BVH_HIT_VERTEX, 1);
    consider_l1_candidate(best, p, c, 0.0f, 0.0f, 1.0f, BVH_HIT_VERTEX, 2);

    // 2. Edge break-points. Bary on each edge:
    //    edge 0 (a->b): (1-t, t, 0)
    //    edge 1 (b->c): (0, 1-t, t)
    //    edge 2 (c->a): (t, 0, 1-t)
    #pragma unroll
    for (int e = 0; e < 3; ++e) {
        float3 u, v;
        if      (e == 0) { u = a; v = b; }
        else if (e == 1) { u = b; v = c; }
        else             { u = c; v = a; }
        const float ds[3] = {v.x - u.x, v.y - u.y, v.z - u.z};
        const float us[3] = {u.x, u.y, u.z};
        const float ps[3] = {p.x, p.y, p.z};
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (fabsf(ds[k]) < 1e-30f) continue;
            const float t = (ps[k] - us[k]) / ds[k];
            if (t <= 0.0f || t >= 1.0f) continue;
            const float3 x = make_float3(
                us[0] + t * ds[0],
                us[1] + t * ds[1],
                us[2] + t * ds[2]);
            float bu, bv, bw;
            if      (e == 0) { bu = 1.0f - t; bv = t;        bw = 0.0f; }
            else if (e == 1) { bu = 0.0f;     bv = 1.0f - t; bw = t;    }
            else             { bu = t;        bv = 0.0f;     bw = 1.0f - t; }
            consider_l1_candidate(best, p, x, bu, bv, bw, BVH_HIT_EDGE, e);
        }
    }

    // 3. Face-interior axis-pair candidates.
    const float3 ab = sub3(b, a);
    const float3 ac = sub3(c, a);
    const float3 n  = cross3(ab, ac);
    if (dot3(n, n) > 1e-30f) {
        const float ns[3]  = {n.x, n.y, n.z};
        const float as_[3] = {a.x, a.y, a.z};
        const float ps[3]  = {p.x, p.y, p.z};
        const float dan = ns[0]*as_[0] + ns[1]*as_[1] + ns[2]*as_[2];
        const float d00 = dot3(ab, ab);
        const float d01 = dot3(ab, ac);
        const float d11 = dot3(ac, ac);
        const float denom = d00 * d11 - d01 * d01;
        if (denom > 1e-30f) {
            const float inv_denom = 1.0f / denom;
            #pragma unroll
            for (int kfix = 0; kfix < 3; ++kfix) {
                if (fabsf(ns[kfix]) < 1e-30f) continue;
                const int i = (kfix + 1) % 3;
                const int j = (kfix + 2) % 3;
                const float x_kfix = (dan - ns[i] * ps[i] - ns[j] * ps[j]) / ns[kfix];
                float xs[3];
                xs[i] = ps[i];
                xs[j] = ps[j];
                xs[kfix] = x_kfix;
                const float3 x = make_float3(xs[0], xs[1], xs[2]);
                const float3 v2 = sub3(x, a);
                const float d20 = dot3(v2, ab);
                const float d21 = dot3(v2, ac);
                const float bv = (d11 * d20 - d01 * d21) * inv_denom;
                const float bw = (d00 * d21 - d01 * d20) * inv_denom;
                const float bu = 1.0f - bv - bw;
                if (bu < 0.0f || bv < 0.0f || bw < 0.0f) continue;
                consider_l1_candidate(best, p, x, bu, bv, bw, BVH_HIT_FACE, 0);
            }
        }
    }

    // hit_eps re-classification by barycentric proximity (matches L2).
    const float max_bary = fmaxf(best.bary.x, fmaxf(best.bary.y, best.bary.z));
    if (max_bary >= 1.0f - hit_eps) {
        best.hit_type = BVH_HIT_VERTEX;
        best.local_index = (best.bary.x >= best.bary.y && best.bary.x >= best.bary.z) ? 0 :
                           (best.bary.y >= best.bary.z ? 1 : 2);
    } else if (best.bary.z <= hit_eps) {
        best.hit_type = BVH_HIT_EDGE; best.local_index = 0;
    } else if (best.bary.x <= hit_eps) {
        best.hit_type = BVH_HIT_EDGE; best.local_index = 1;
    } else if (best.bary.y <= hit_eps) {
        best.hit_type = BVH_HIT_EDGE; best.local_index = 2;
    } else {
        best.hit_type = BVH_HIT_FACE; best.local_index = 0;
    }
    return best;
}

// ---------------------------------------------------------------------------
// L_inf (Chebyshev / max-axis) closest-point primitives.
// ---------------------------------------------------------------------------
// The L_inf distance level sets are axis-aligned cubes, so the L_inf-closest
// point on a triangle is the vertex of the convex piecewise-linear function
// f(q) = max(|p_x-q_x|, |p_y-q_y|, |p_z-q_z|) restricted to T. The complete
// candidate set is:
//   1. the 3 triangle vertices,
//   2. for each edge, breakpoints where (a) one |.| crosses zero
//      (3 candidates) or (b) two |.|'s tie (3 axis pairs * 2 signs = 6),
//      i.e. up to 9 interior candidates per edge,
//   3. one face-interior candidate: the L_inf-closest point of p on the
//      triangle plane, q = p + v with |v|_inf = |delta|/||n||_1 and
//      v_i = -sign(delta * n_i) * (|delta|/||n||_1), provided q lies inside
//      the triangle (else the face min is on an edge, already covered).
// AABB-L_inf pruning uses max over axes of the per-axis clamp distance.

CUMESH_HD_FORCEINLINE float linf_norm3(const float3& v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fabsf(v.z));
}

CUMESH_HD_FORCEINLINE float aabb_dist_linf(const BvhNode& node, const float3& p) {
    const float dx = fmaxf(fmaxf(node.bb_min.x - p.x, p.x - node.bb_max.x), 0.0f);
    const float dy = fmaxf(fmaxf(node.bb_min.y - p.y, p.y - node.bb_max.y), 0.0f);
    const float dz = fmaxf(fmaxf(node.bb_min.z - p.z, p.z - node.bb_max.z), 0.0f);
    return fmaxf(fmaxf(dx, dy), dz);
}

// Sign function with sign(0) = 0 (for the L_inf face projection where n_i = 0
// means the plane is axis-parallel along axis i and v_i = 0 is optimal).
CUMESH_HD_FORCEINLINE float sgn_zero(float x) {
    return (float)((x > 0.0f) - (x < 0.0f));
}

CUMESH_HD_FORCEINLINE float tri_dist_linf_fast(
    const float3& p,
    const float3& a,
    const float3& b,
    const float3& c
) {
    // 1. Vertex candidates.
    float best = linf_norm3(sub3(p, a));
    best = fminf(best, linf_norm3(sub3(p, b)));
    best = fminf(best, linf_norm3(sub3(p, c)));

    // 2. Per-edge breakpoints.
    #pragma unroll
    for (int e = 0; e < 3; ++e) {
        float3 u, v;
        if      (e == 0) { u = a; v = b; }
        else if (e == 1) { u = b; v = c; }
        else             { u = c; v = a; }
        const float es[3] = {v.x - u.x, v.y - u.y, v.z - u.z};
        const float us[3] = {u.x, u.y, u.z};
        const float ps[3] = {p.x, p.y, p.z};
        const float cs[3] = {ps[0] - us[0], ps[1] - us[1], ps[2] - us[2]};
        // 2a: |c_k - t*e_k| zero crossings.
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (fabsf(es[k]) < 1e-30f) continue;
            const float t = cs[k] / es[k];
            if (t <= 0.0f || t >= 1.0f) continue;
            const float3 x = make_float3(
                us[0] + t * es[0],
                us[1] + t * es[1],
                us[2] + t * es[2]);
            best = fminf(best, linf_norm3(sub3(p, x)));
        }
        // 2b: pairwise |c_i - t*e_i| = |c_j - t*e_j| crossings.
        #pragma unroll
        for (int pair = 0; pair < 3; ++pair) {
            const int i = pair;
            const int j = (pair + 1) % 3;
            // case +: equal sign  -> t = (c_j - c_i) / (e_j - e_i)
            const float denom_p = es[j] - es[i];
            if (fabsf(denom_p) > 1e-30f) {
                const float t = (cs[j] - cs[i]) / denom_p;
                if (t > 0.0f && t < 1.0f) {
                    const float3 x = make_float3(
                        us[0] + t * es[0],
                        us[1] + t * es[1],
                        us[2] + t * es[2]);
                    best = fminf(best, linf_norm3(sub3(p, x)));
                }
            }
            // case -: opposite sign -> t = (c_i + c_j) / (e_i + e_j)
            const float denom_m = es[i] + es[j];
            if (fabsf(denom_m) > 1e-30f) {
                const float t = (cs[i] + cs[j]) / denom_m;
                if (t > 0.0f && t < 1.0f) {
                    const float3 x = make_float3(
                        us[0] + t * es[0],
                        us[1] + t * es[1],
                        us[2] + t * es[2]);
                    best = fminf(best, linf_norm3(sub3(p, x)));
                }
            }
        }
    }

    // 3. Face-interior plane projection.
    const float3 ab = sub3(b, a);
    const float3 ac = sub3(c, a);
    const float3 n  = cross3(ab, ac);
    const float n_norm1 = fabsf(n.x) + fabsf(n.y) + fabsf(n.z);
    if (n_norm1 > 1e-30f) {
        // delta = n . (p - a). Plane distance under L_inf = |delta| / ||n||_1.
        const float delta = n.x * (p.x - a.x) + n.y * (p.y - a.y) + n.z * (p.z - a.z);
        const float d_plane = fabsf(delta) / n_norm1;
        const float s = sgn_zero(delta);
        const float3 v_off = make_float3(
            -s * sgn_zero(n.x) * d_plane,
            -s * sgn_zero(n.y) * d_plane,
            -s * sgn_zero(n.z) * d_plane);
        const float3 x = make_float3(p.x + v_off.x, p.y + v_off.y, p.z + v_off.z);
        // Inside-triangle filter via barycentrics.
        const float d00 = dot3(ab, ab);
        const float d01 = dot3(ab, ac);
        const float d11 = dot3(ac, ac);
        const float denom_b = d00 * d11 - d01 * d01;
        if (denom_b > 1e-30f) {
            const float3 v2 = sub3(x, a);
            const float d20 = dot3(v2, ab);
            const float d21 = dot3(v2, ac);
            const float bv = (d11 * d20 - d01 * d21) / denom_b;
            const float bw = (d00 * d21 - d01 * d20) / denom_b;
            const float bu = 1.0f - bv - bw;
            if (bu >= 0.0f && bv >= 0.0f && bw >= 0.0f) {
                best = fminf(best, linf_norm3(sub3(p, x)));
            }
        }
    }
    return best;
}

CUMESH_HD_FORCEINLINE void consider_linf_candidate(
    ClosestResult& best,
    const float3& p,
    const float3& x,
    float bu, float bv, float bw,
    int hit_type, int local_index
) {
    const float d = linf_norm3(sub3(p, x));
    if (d < best.dist_sq) {
        best.dist_sq = d;
        best.point = x;
        best.bary = make_float3(bu, bv, bw);
        best.hit_type = hit_type;
        best.local_index = local_index;
    }
}

CUMESH_HD_FORCEINLINE ClosestResult closest_on_triangle_linf(
    const float3& p,
    const float3& a,
    const float3& b,
    const float3& c,
    float hit_eps
) {
    ClosestResult best;
    best.dist_sq = FLT_MAX;
    best.point = a;
    best.bary = make_float3(1.0f, 0.0f, 0.0f);
    best.hit_type = BVH_HIT_VERTEX;
    best.local_index = 0;

    // 1. Vertex candidates.
    consider_linf_candidate(best, p, a, 1.0f, 0.0f, 0.0f, BVH_HIT_VERTEX, 0);
    consider_linf_candidate(best, p, b, 0.0f, 1.0f, 0.0f, BVH_HIT_VERTEX, 1);
    consider_linf_candidate(best, p, c, 0.0f, 0.0f, 1.0f, BVH_HIT_VERTEX, 2);

    // 2. Per-edge breakpoints. Each edge contributes up to 9 candidate t's:
    //    3 zero-crossings + 3 axis pairs * 2 sign cases. Allocate a small
    //    fixed buffer; -1 marks unused. We deliberately avoid a device
    //    lambda because Linux build does not pass --extended-lambda.
    #pragma unroll
    for (int e = 0; e < 3; ++e) {
        float3 u, v;
        if      (e == 0) { u = a; v = b; }
        else if (e == 1) { u = b; v = c; }
        else             { u = c; v = a; }
        const float es[3] = {v.x - u.x, v.y - u.y, v.z - u.z};
        const float us[3] = {u.x, u.y, u.z};
        const float ps[3] = {p.x, p.y, p.z};
        const float cs[3] = {ps[0] - us[0], ps[1] - us[1], ps[2] - us[2]};
        float ts[9];
        bool valid[9];
        #pragma unroll
        for (int q = 0; q < 9; ++q) { ts[q] = 0.0f; valid[q] = false; }
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (fabsf(es[k]) >= 1e-30f) {
                ts[k] = cs[k] / es[k];
                valid[k] = (ts[k] > 0.0f && ts[k] < 1.0f);
            }
        }
        #pragma unroll
        for (int pair = 0; pair < 3; ++pair) {
            const int i = pair;
            const int j = (pair + 1) % 3;
            const float denom_p = es[j] - es[i];
            if (fabsf(denom_p) > 1e-30f) {
                const float t = (cs[j] - cs[i]) / denom_p;
                ts[3 + 2 * pair] = t;
                valid[3 + 2 * pair] = (t > 0.0f && t < 1.0f);
            }
            const float denom_m = es[i] + es[j];
            if (fabsf(denom_m) > 1e-30f) {
                const float t = (cs[i] + cs[j]) / denom_m;
                ts[3 + 2 * pair + 1] = t;
                valid[3 + 2 * pair + 1] = (t > 0.0f && t < 1.0f);
            }
        }
        #pragma unroll
        for (int q = 0; q < 9; ++q) {
            if (!valid[q]) continue;
            const float t = ts[q];
            const float3 x = make_float3(
                us[0] + t * es[0],
                us[1] + t * es[1],
                us[2] + t * es[2]);
            float bu, bv, bw;
            if      (e == 0) { bu = 1.0f - t; bv = t;        bw = 0.0f; }
            else if (e == 1) { bu = 0.0f;     bv = 1.0f - t; bw = t;    }
            else             { bu = t;        bv = 0.0f;     bw = 1.0f - t; }
            consider_linf_candidate(best, p, x, bu, bv, bw, BVH_HIT_EDGE, e);
        }
    }

    // 3. Face-interior plane projection.
    const float3 ab = sub3(b, a);
    const float3 ac = sub3(c, a);
    const float3 n  = cross3(ab, ac);
    const float n_norm1 = fabsf(n.x) + fabsf(n.y) + fabsf(n.z);
    if (n_norm1 > 1e-30f) {
        const float delta = n.x * (p.x - a.x) + n.y * (p.y - a.y) + n.z * (p.z - a.z);
        const float d_plane = fabsf(delta) / n_norm1;
        const float s = sgn_zero(delta);
        const float3 x = make_float3(
            p.x - s * sgn_zero(n.x) * d_plane,
            p.y - s * sgn_zero(n.y) * d_plane,
            p.z - s * sgn_zero(n.z) * d_plane);
        const float d00 = dot3(ab, ab);
        const float d01 = dot3(ab, ac);
        const float d11 = dot3(ac, ac);
        const float denom_b = d00 * d11 - d01 * d01;
        if (denom_b > 1e-30f) {
            const float3 v2 = sub3(x, a);
            const float d20 = dot3(v2, ab);
            const float d21 = dot3(v2, ac);
            const float bv = (d11 * d20 - d01 * d21) / denom_b;
            const float bw = (d00 * d21 - d01 * d20) / denom_b;
            const float bu = 1.0f - bv - bw;
            if (bu >= 0.0f && bv >= 0.0f && bw >= 0.0f) {
                consider_linf_candidate(best, p, x, bu, bv, bw, BVH_HIT_FACE, 0);
            }
        }
    }

    // hit_eps re-classification by barycentric proximity (matches L2 / L1).
    const float max_bary = fmaxf(best.bary.x, fmaxf(best.bary.y, best.bary.z));
    if (max_bary >= 1.0f - hit_eps) {
        best.hit_type = BVH_HIT_VERTEX;
        best.local_index = (best.bary.x >= best.bary.y && best.bary.x >= best.bary.z) ? 0 :
                           (best.bary.y >= best.bary.z ? 1 : 2);
    } else if (best.bary.z <= hit_eps) {
        best.hit_type = BVH_HIT_EDGE; best.local_index = 0;
    } else if (best.bary.x <= hit_eps) {
        best.hit_type = BVH_HIT_EDGE; best.local_index = 1;
    } else if (best.bary.y <= hit_eps) {
        best.hit_type = BVH_HIT_EDGE; best.local_index = 2;
    } else {
        best.hit_type = BVH_HIT_FACE; best.local_index = 0;
    }
    return best;
}

// Pack the BVH primitives' three vertex coordinates contiguously, in
// bvh_face_ids order. The closest_points kernel then reads each leaf's
// triangle via three sequential float3 loads from `bvh_triangle_verts`
// instead of the random gather `faces[face_id] -> vertices[face.{x,y,z}]`.
// One thread per BVH prim; output stride is 3 * F float3s.
__global__ void pack_bvh_triangle_verts_kernel(
    int num_prims,
    const int* __restrict__ prim_face_ids,
    const int3* __restrict__ faces,
    const float3* __restrict__ vertices,
    float3* __restrict__ out_tri_verts
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_prims) return;
    const int fid = prim_face_ids[i];
    const int3 f = faces[fid];
    out_tri_verts[3 * i + 0] = vertices[f.x];
    out_tri_verts[3 * i + 1] = vertices[f.y];
    out_tri_verts[3 * i + 2] = vertices[f.z];
}

// NORM_KIND values used by the templated query kernel / launcher.
//   0 = L2 (Euclidean), kernel stores squared distance internally.
//   1 = L1 (Manhattan), kernel stores linear L1 distance internally.
//   2 = L_inf (Chebyshev / max-axis), kernel stores linear L_inf distance.
// The "linear" norms (L1, L_inf) skip the final sqrt and use the linear
// metric directly for AABB pruning + tie-eps comparisons.
template <int STACK_SIZE, int NORM_KIND>
__global__ void closest_points_kernel(
    const float3* __restrict__ query_points,
    int num_points,
    const float3* __restrict__ vertices,
    const int3* __restrict__ faces,
    const int3* __restrict__ face2edge,
    const BvhNode* __restrict__ nodes,
    const int* __restrict__ prim_face_ids,
    const float3* __restrict__ prim_tri_verts,
    float initial_max_dist_metric,
    float hit_eps,
    float* __restrict__ out_distances,
    float3* __restrict__ out_points,
    float3* __restrict__ out_bary,
    int* __restrict__ out_hit_type,
    int* __restrict__ out_hit_index,
    int* __restrict__ out_face_id
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_points) return;

    // best_dist_metric holds squared L2 distance in L2 mode and the linear
    // L1 / L_inf distance in those modes. AABB returns the matching metric
    // and is a tight lower bound under the same metric, so pruning works
    // regardless. tie_eps_metric matches: tie_eps^2 in L2 mode, tie_eps in
    // the two linear-metric modes.
    constexpr bool IS_L1   = (NORM_KIND == 1);
    constexpr bool IS_LINF = (NORM_KIND == 2);
    constexpr bool IS_LINEAR = IS_L1 || IS_LINF;
    const float p_init = initial_max_dist_metric > 0.0f ? initial_max_dist_metric : CUDART_INF_F;
    const float3 p = query_points[tid];
    float best_dist_metric = p_init;
    int best_prim_idx = -1;
    const float tie_eps_metric = IS_LINEAR ? hit_eps : hit_eps * hit_eps;

    int stack[STACK_SIZE];
    int stack_size = 0;
    int idx = 0;
    bool have_node = true;

    // While-while traversal (Aila & Laine 2009 style): the outer loop
    // dequeues from the explicit stack, the inner loop descends along the
    // closest surviving child WITHOUT a push/pop roundtrip. This saves one
    // stack push + one stack pop per internal-node visit along the closest
    // path. The traversal still pushes the other (farther) survivors onto
    // the stack so they are revisited later. Lanes within a warp may
    // diverge in inner-loop depth, but all lanes inside the inner loop are
    // executing the same internal-node code path (no leaf/internal split
    // inside the inner loop), so SIMT divergence is moderate.
    while (have_node) {
        const int node_idx = idx;
        const BvhNode node = nodes[node_idx];
        // No pop-time AABB self-check: the AABB was already tested against
        // `best_dist_metric` at push time. If `best_dist_metric` has shrunk
        // between push and pop the entry is "stale", but recomputing the
        // AABB here costs ~12 flops per visited internal node which dominates
        // traversal at small leaf sizes (ls=8). cubvh's main `closest_triangle`
        // makes the same trade-off. Stale entries are still pruned at
        // child-push time below, so they at worst cost one extra node visit
        // (no leaf triangle work).
        if (node.is_leaf != 0) {
            // Two-pass query strategy: the leaf loop runs ONLY the cheap
            // dist-only `tri_dist_*_fast` (Ericson Voronoi-region for L2 or
            // candidate enumeration for L1; no barycentric, no hit_type, no
            // face2edge / faces lookup). The winning primitive is re-evaluated
            // once after BVH traversal with the full `closest_on_triangle*`
            // routine to recover bary / hit_type / hit_index.
            for (int i = 0; i < node.count; ++i) {
                const int prim_idx = node.start + i;
                const float3 a = prim_tri_verts[3 * prim_idx + 0];
                const float3 b = prim_tri_verts[3 * prim_idx + 1];
                const float3 c = prim_tri_verts[3 * prim_idx + 2];
                float d;
                if      (IS_L1)   d = tri_dist_l1_fast(p, a, b, c);
                else if (IS_LINF) d = tri_dist_linf_fast(p, a, b, c);
                else              d = tri_dist_sq_fast(p, a, b, c);
                if (d < best_dist_metric - tie_eps_metric) {
                    best_dist_metric = d;
                    best_prim_idx = prim_idx;
                } else if (d <= best_dist_metric + tie_eps_metric &&
                           (best_prim_idx < 0 || prim_idx < best_prim_idx)) {
                    best_dist_metric = d;
                    best_prim_idx = prim_idx;
                }
            }
        } else {
            float child_dist[4];
            int child_idx[4];
            int child_count = node.count;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < child_count) {
                    child_idx[i] = node.start + i;
                    if      (IS_L1)   child_dist[i] = aabb_dist_l1(nodes[child_idx[i]], p);
                    else if (IS_LINF) child_dist[i] = aabb_dist_linf(nodes[child_idx[i]], p);
                    else              child_dist[i] = aabb_dist_sq(nodes[child_idx[i]], p);
                } else {
                    child_idx[i] = -1;
                    child_dist[i] = CUDART_INF_F;
                }
            }
            // Branchless 4-element sorting network (5 compare-swap, depth 3).
            // Unused slots hold CUDART_INF_F so they sort to the high end of
            // ascending order and are filtered by the push predicate below.
            // Replaces the previous nested-for bubble sort: same compare count
            // worst-case but no data-dependent branches, so all lanes in a warp
            // execute the same path.
            #define CAS_(i, j) do { \
                if (child_dist[j] < child_dist[i]) { \
                    const float _td = child_dist[i]; child_dist[i] = child_dist[j]; child_dist[j] = _td; \
                    const int _ti = child_idx[i]; child_idx[i] = child_idx[j]; child_idx[j] = _ti; \
                } \
            } while (0)
            CAS_(0, 2);
            CAS_(1, 3);
            CAS_(0, 1);
            CAS_(2, 3);
            CAS_(1, 2);
            #undef CAS_
            // Push positions [3..1] (farther survivors) onto the stack so
            // they are revisited after the closest-path descent unwinds.
            // Position 0 (closest survivor) is consumed inline by setting
            // `idx = child_idx[0]` and looping — NO push/pop roundtrip.
            #pragma unroll
            for (int i = 3; i >= 1; --i) {
                if (i < child_count && child_dist[i] <= best_dist_metric + tie_eps_metric) {
                    stack[stack_size++] = child_idx[i];
                }
            }
            if (child_count > 0 && child_dist[0] <= best_dist_metric + tie_eps_metric) {
                idx = child_idx[0];
                continue;  // inner descent, no stack op
            }
            // No surviving child: fall through to the stack-pop block below.
        }
        // Reached a leaf (processed above) or an internal with no survivors:
        // pop the next deferred node from the stack and resume.
        if (stack_size > 0) {
            idx = stack[--stack_size];
        } else {
            have_node = false;
        }
    }

    // Pass 2: re-evaluate the winning primitive with the full
    // `closest_on_triangle*` to recover the closest point, barycentrics, and
    // hit_type / hit_index (face / edge / vertex classification).
    if (best_prim_idx >= 0) {
        const float3 a = prim_tri_verts[3 * best_prim_idx + 0];
        const float3 b = prim_tri_verts[3 * best_prim_idx + 1];
        const float3 c = prim_tri_verts[3 * best_prim_idx + 2];
        ClosestResult res;
        if      (IS_L1)   res = closest_on_triangle_l1(p, a, b, c, hit_eps);
        else if (IS_LINF) res = closest_on_triangle_linf(p, a, b, c, hit_eps);
        else              res = closest_on_triangle(p, a, b, c, hit_eps);
        const int face_id = prim_face_ids[best_prim_idx];
        int hit_index = face_id;
        if (res.hit_type == BVH_HIT_EDGE) {
            hit_index = local_edge_to_global(face2edge[face_id], res.local_index);
        } else if (res.hit_type == BVH_HIT_VERTEX) {
            const int3 face = faces[face_id];
            hit_index = local_vertex_to_global(face, res.local_index);
        }
        // res.dist_sq holds squared L2 in L2 mode and the linear L1 / L_inf
        // distance in those modes.
        out_distances[tid] = IS_LINEAR ? res.dist_sq : sqrtf(res.dist_sq);
        out_points[tid] = res.point;
        out_bary[tid] = res.bary;
        out_hit_type[tid] = res.hit_type;
        out_hit_index[tid] = hit_index;
        out_face_id[tid] = face_id;
    } else {
        // No candidate touched (initial_max_distance pruned every triangle).
        out_distances[tid] = IS_LINEAR ? best_dist_metric : sqrtf(best_dist_metric);
        out_points[tid] = make_float3(0.0f, 0.0f, 0.0f);
        out_bary[tid] = make_float3(0.0f, 0.0f, 0.0f);
        out_hit_type[tid] = BVH_HIT_FACE;
        out_hit_index[tid] = -1;
        out_face_id[tid] = -1;
    }
}

template <int STACK_SIZE>
__global__ void closest_vertices_and_edges_kernel(
    const float3* __restrict__ query_points,
    int num_points,
    const int3* __restrict__ faces,
    const int3* __restrict__ face2edge,
    const BvhNode* __restrict__ nodes,
    const int* __restrict__ prim_face_ids,
    const float3* __restrict__ prim_tri_verts,
    float tie_eps,
    float* __restrict__ out_vertex_distances,
    float3* __restrict__ out_vertex_points,
    int* __restrict__ out_vertex_ids,
    float* __restrict__ out_edge_distances,
    float3* __restrict__ out_edge_points,
    int* __restrict__ out_edge_ids
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_points) return;

    const float3 query = query_points[tid];
    const float tie_eps_sq = tie_eps * tie_eps;
    float best_vertex_dist_sq = CUDART_INF_F;
    float best_edge_dist_sq = CUDART_INF_F;
    float3 best_vertex_point = make_float3(0.0f, 0.0f, 0.0f);
    float3 best_edge_point = make_float3(0.0f, 0.0f, 0.0f);
    int best_vertex_id = -1;
    int best_edge_id = -1;

    int stack[STACK_SIZE];
    int stack_size = 0;
    int idx = 0;
    bool have_node = true;
    while (have_node) {
        const BvhNode node = nodes[idx];
        if (node.is_leaf != 0) {
            for (int i = 0; i < node.count; ++i) {
                const int prim_idx = node.start + i;
                const int face_id = prim_face_ids[prim_idx];
                const int3 face = faces[face_id];
                const int3 face_edges = face2edge[face_id];
                const float3 a = prim_tri_verts[3 * prim_idx + 0];
                const float3 b = prim_tri_verts[3 * prim_idx + 1];
                const float3 c = prim_tri_verts[3 * prim_idx + 2];

                consider_primitive_point(query, a, face.x, tie_eps_sq,
                    best_vertex_dist_sq, best_vertex_point, best_vertex_id);
                consider_primitive_point(query, b, face.y, tie_eps_sq,
                    best_vertex_dist_sq, best_vertex_point, best_vertex_id);
                consider_primitive_point(query, c, face.z, tie_eps_sq,
                    best_vertex_dist_sq, best_vertex_point, best_vertex_id);
                consider_primitive_point(query, closest_point_on_segment(query, a, b),
                    face_edges.x, tie_eps_sq,
                    best_edge_dist_sq, best_edge_point, best_edge_id);
                consider_primitive_point(query, closest_point_on_segment(query, b, c),
                    face_edges.y, tie_eps_sq,
                    best_edge_dist_sq, best_edge_point, best_edge_id);
                consider_primitive_point(query, closest_point_on_segment(query, c, a),
                    face_edges.z, tie_eps_sq,
                    best_edge_dist_sq, best_edge_point, best_edge_id);
            }
        } else {
            float child_dist[4];
            int child_idx[4];
            const int child_count = node.count;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (i < child_count) {
                    child_idx[i] = node.start + i;
                    child_dist[i] = aabb_dist_sq(nodes[child_idx[i]], query);
                } else {
                    child_idx[i] = -1;
                    child_dist[i] = CUDART_INF_F;
                }
            }
            #define CAS_TOPOLOGY_(i, j) do { \
                if (child_dist[j] < child_dist[i]) { \
                    const float distance = child_dist[i]; child_dist[i] = child_dist[j]; child_dist[j] = distance; \
                    const int child = child_idx[i]; child_idx[i] = child_idx[j]; child_idx[j] = child; \
                } \
            } while (0)
            CAS_TOPOLOGY_(0, 2);
            CAS_TOPOLOGY_(1, 3);
            CAS_TOPOLOGY_(0, 1);
            CAS_TOPOLOGY_(2, 3);
            CAS_TOPOLOGY_(1, 2);
            #undef CAS_TOPOLOGY_

            const float prune_dist_sq = fmaxf(
                best_vertex_dist_sq, best_edge_dist_sq) + tie_eps_sq;
            #pragma unroll
            for (int i = 3; i >= 1; --i) {
                if (i < child_count && child_dist[i] <= prune_dist_sq) {
                    stack[stack_size++] = child_idx[i];
                }
            }
            if (child_count > 0 && child_dist[0] <= prune_dist_sq) {
                idx = child_idx[0];
                continue;
            }
        }
        if (stack_size > 0) {
            idx = stack[--stack_size];
        } else {
            have_node = false;
        }
    }

    out_vertex_distances[tid] = sqrtf(best_vertex_dist_sq);
    out_vertex_points[tid] = best_vertex_point;
    out_vertex_ids[tid] = best_vertex_id;
    out_edge_distances[tid] = sqrtf(best_edge_dist_sq);
    out_edge_points[tid] = best_edge_point;
    out_edge_ids[tid] = best_edge_id;
}

template <int STACK_SIZE>
static void launch_closest_vertices_and_edges(
    const torch::Tensor& points,
    const CuMesh& mesh,
    float tie_eps,
    torch::Tensor& vertex_distances,
    torch::Tensor& vertex_points,
    torch::Tensor& vertex_ids,
    torch::Tensor& edge_distances,
    torch::Tensor& edge_points,
    torch::Tensor& edge_ids
) {
    cudaStream_t stream = current_stream();
    const int count = static_cast<int>(points.size(0));
    closest_vertices_and_edges_kernel<STACK_SIZE><<<(count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        reinterpret_cast<const float3*>(points.data_ptr<float>()),
        count,
        mesh.faces.ptr,
        mesh.face2edge.ptr,
        mesh.bvh_nodes.ptr,
        mesh.bvh_face_ids.ptr,
        mesh.bvh_triangle_verts.ptr,
        tie_eps,
        vertex_distances.data_ptr<float>(),
        reinterpret_cast<float3*>(vertex_points.data_ptr<float>()),
        vertex_ids.data_ptr<int>(),
        edge_distances.data_ptr<float>(),
        reinterpret_cast<float3*>(edge_points.data_ptr<float>()),
        edge_ids.data_ptr<int>());
    CUDA_CHECK(cudaGetLastError());
}

template <int STACK_SIZE, int NORM_KIND>
static void launch_closest_points(
    const torch::Tensor& points,
    const CuMesh& mesh,
    float initial_max_distance,
    float hit_eps,
    torch::Tensor& distances,
    torch::Tensor& closest,
    torch::Tensor& bary,
    torch::Tensor& hit_type,
    torch::Tensor& hit_index,
    torch::Tensor& face_id
) {
    cudaStream_t stream = current_stream();
    const int N = static_cast<int>(points.size(0));
    // L2 expects squared upper bound; the linear-metric modes (L1, L_inf)
    // take the linear value directly.
    constexpr bool IS_LINEAR = (NORM_KIND == 1) || (NORM_KIND == 2);
    const float max_dist_metric = (initial_max_distance > 0.0f)
        ? (IS_LINEAR ? initial_max_distance : initial_max_distance * initial_max_distance)
        : 0.0f;
    closest_points_kernel<STACK_SIZE, NORM_KIND><<<(N + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        reinterpret_cast<const float3*>(points.data_ptr<float>()),
        N,
        mesh.vertices.ptr,
        mesh.faces.ptr,
        mesh.face2edge.ptr,
        mesh.bvh_nodes.ptr,
        mesh.bvh_face_ids.ptr,
        mesh.bvh_triangle_verts.ptr,
        max_dist_metric,
        hit_eps,
        distances.data_ptr<float>(),
        reinterpret_cast<float3*>(closest.data_ptr<float>()),
        reinterpret_cast<float3*>(bary.data_ptr<float>()),
        hit_type.data_ptr<int>(),
        hit_index.data_ptr<int>(),
        face_id.data_ptr<int>());
    CUDA_CHECK(cudaGetLastError());
}

static inline uint64_t cpu_edge_key(int a, int b) {
    const int lo = std::min(a, b);
    const int hi = std::max(a, b);
    return (static_cast<uint64_t>(static_cast<uint32_t>(lo)) << 32) |
           static_cast<uint32_t>(hi);
}

static void ensure_cpu_face2edge(CuMesh& mesh) {
    if (!mesh.face2edge.is_empty()) return;
    TORCH_CHECK(mesh.device().type() == c10::kCPU,
                "ensure_cpu_face2edge expects a CPU-resident mesh");

    const int F = static_cast<int>(mesh.faces.size);
    std::vector<uint64_t> unique_edges;
    unique_edges.reserve(static_cast<size_t>(F) * 3);
    for (int fid = 0; fid < F; ++fid) {
        const int3 f = mesh.faces.ptr[fid];
        unique_edges.push_back(cpu_edge_key(f.x, f.y));
        unique_edges.push_back(cpu_edge_key(f.y, f.z));
        unique_edges.push_back(cpu_edge_key(f.z, f.x));
    }
    std::sort(unique_edges.begin(), unique_edges.end());
    unique_edges.erase(std::unique(unique_edges.begin(), unique_edges.end()),
                       unique_edges.end());

    const c10::Device dev = mesh.device();
    mesh.edges.free();
    mesh.edges.init(unique_edges.size(), dev);
    mesh.edges.size = unique_edges.size();
    if (!unique_edges.empty()) {
        std::memcpy(mesh.edges.ptr, unique_edges.data(),
                    unique_edges.size() * sizeof(uint64_t));
    }

    std::unordered_map<uint64_t, int> edge_ids;
    edge_ids.reserve(unique_edges.size() * 2 + 1);
    for (size_t i = 0; i < unique_edges.size(); ++i) {
        edge_ids.emplace(unique_edges[i], static_cast<int>(i));
    }

    mesh.face2edge.free();
    mesh.face2edge.init(static_cast<size_t>(F), dev);
    mesh.face2edge.size = static_cast<size_t>(F);
    for (int fid = 0; fid < F; ++fid) {
        const int3 f = mesh.faces.ptr[fid];
        mesh.face2edge.ptr[fid] = make_int3(
            edge_ids.at(cpu_edge_key(f.x, f.y)),
            edge_ids.at(cpu_edge_key(f.y, f.z)),
            edge_ids.at(cpu_edge_key(f.z, f.x)));
    }
}

template <int NORM_KIND>
static void launch_closest_points_cpu(
    const torch::Tensor& points,
    const CuMesh& mesh,
    float initial_max_distance,
    float hit_eps,
    int requested_stack,
    torch::Tensor& distances,
    torch::Tensor& closest,
    torch::Tensor& bary,
    torch::Tensor& hit_type,
    torch::Tensor& hit_index,
    torch::Tensor& face_id
) {
    constexpr bool IS_L1   = (NORM_KIND == 1);
    constexpr bool IS_LINF = (NORM_KIND == 2);
    constexpr bool IS_LINEAR = IS_L1 || IS_LINF;
    const float max_dist_metric = (initial_max_distance > 0.0f)
        ? (IS_LINEAR ? initial_max_distance : initial_max_distance * initial_max_distance)
        : 0.0f;
    const float p_init = max_dist_metric > 0.0f
        ? max_dist_metric
        : std::numeric_limits<float>::infinity();
    const float tie_eps_metric = IS_LINEAR ? hit_eps : hit_eps * hit_eps;

    const int N = static_cast<int>(points.size(0));
    const float3* query_points = reinterpret_cast<const float3*>(points.data_ptr<float>());
    const BvhNode* nodes = mesh.bvh_nodes.ptr;
    const int* prim_face_ids = mesh.bvh_face_ids.ptr;
    const float3* prim_tri_verts = mesh.bvh_triangle_verts.ptr;
    const int3* faces = mesh.faces.ptr;
    const int3* face2edge = mesh.face2edge.ptr;
    float* out_distances = distances.data_ptr<float>();
    float3* out_points = reinterpret_cast<float3*>(closest.data_ptr<float>());
    float3* out_bary = reinterpret_cast<float3*>(bary.data_ptr<float>());
    int* out_hit_type = hit_type.data_ptr<int>();
    int* out_hit_index = hit_index.data_ptr<int>();
    int* out_face_id = face_id.data_ptr<int>();
    const int stack_capacity = std::max(1, requested_stack);

    #pragma omp parallel if(N >= 1024)
    {
        std::vector<int> stack;
        stack.reserve(static_cast<size_t>(stack_capacity));
        #pragma omp for schedule(static)
        for (int tid = 0; tid < N; ++tid) {
            const float3 p = query_points[tid];
            float best_dist_metric = p_init;
            int best_prim_idx = -1;
            stack.clear();

            int idx = 0;
            bool have_node = true;
            while (have_node) {
                const BvhNode node = nodes[idx];
                if (node.is_leaf != 0) {
                    for (int i = 0; i < node.count; ++i) {
                        const int prim_idx = node.start + i;
                        const float3 a = prim_tri_verts[3 * prim_idx + 0];
                        const float3 b = prim_tri_verts[3 * prim_idx + 1];
                        const float3 c = prim_tri_verts[3 * prim_idx + 2];
                        float d;
                        if      (IS_L1)   d = tri_dist_l1_fast(p, a, b, c);
                        else if (IS_LINF) d = tri_dist_linf_fast(p, a, b, c);
                        else              d = tri_dist_sq_fast(p, a, b, c);
                        if (d < best_dist_metric - tie_eps_metric) {
                            best_dist_metric = d;
                            best_prim_idx = prim_idx;
                        } else if (d <= best_dist_metric + tie_eps_metric &&
                                   (best_prim_idx < 0 || prim_idx < best_prim_idx)) {
                            best_dist_metric = d;
                            best_prim_idx = prim_idx;
                        }
                    }
                } else {
                    float child_dist[4];
                    int child_idx[4];
                    const int child_count = node.count;
                    for (int i = 0; i < 4; ++i) {
                        if (i < child_count) {
                            child_idx[i] = node.start + i;
                            if      (IS_L1)   child_dist[i] = aabb_dist_l1(nodes[child_idx[i]], p);
                            else if (IS_LINF) child_dist[i] = aabb_dist_linf(nodes[child_idx[i]], p);
                            else              child_dist[i] = aabb_dist_sq(nodes[child_idx[i]], p);
                        } else {
                            child_idx[i] = -1;
                            child_dist[i] = std::numeric_limits<float>::infinity();
                        }
                    }
                    #define CAS_CPU_(i, j) do { \
                        if (child_dist[j] < child_dist[i]) { \
                            const float _td = child_dist[i]; child_dist[i] = child_dist[j]; child_dist[j] = _td; \
                            const int _ti = child_idx[i]; child_idx[i] = child_idx[j]; child_idx[j] = _ti; \
                        } \
                    } while (0)
                    CAS_CPU_(0, 2);
                    CAS_CPU_(1, 3);
                    CAS_CPU_(0, 1);
                    CAS_CPU_(2, 3);
                    CAS_CPU_(1, 2);
                    #undef CAS_CPU_

                    for (int i = 3; i >= 1; --i) {
                        if (i < child_count && child_dist[i] <= best_dist_metric + tie_eps_metric) {
                            stack.push_back(child_idx[i]);
                        }
                    }
                    if (child_count > 0 && child_dist[0] <= best_dist_metric + tie_eps_metric) {
                        idx = child_idx[0];
                        continue;
                    }
                }

                if (!stack.empty()) {
                    idx = stack.back();
                    stack.pop_back();
                } else {
                    have_node = false;
                }
            }

            if (best_prim_idx >= 0) {
                const float3 a = prim_tri_verts[3 * best_prim_idx + 0];
                const float3 b = prim_tri_verts[3 * best_prim_idx + 1];
                const float3 c = prim_tri_verts[3 * best_prim_idx + 2];
                ClosestResult res;
                if      (IS_L1)   res = closest_on_triangle_l1(p, a, b, c, hit_eps);
                else if (IS_LINF) res = closest_on_triangle_linf(p, a, b, c, hit_eps);
                else              res = closest_on_triangle(p, a, b, c, hit_eps);
                const int fid = prim_face_ids[best_prim_idx];
                int topology_hit_index = fid;
                if (res.hit_type == BVH_HIT_EDGE) {
                    topology_hit_index = local_edge_to_global(face2edge[fid], res.local_index);
                } else if (res.hit_type == BVH_HIT_VERTEX) {
                    topology_hit_index = local_vertex_to_global(faces[fid], res.local_index);
                }
                out_distances[tid] = IS_LINEAR ? res.dist_sq : std::sqrt(res.dist_sq);
                out_points[tid] = res.point;
                out_bary[tid] = res.bary;
                out_hit_type[tid] = res.hit_type;
                out_hit_index[tid] = topology_hit_index;
                out_face_id[tid] = fid;
            } else {
                out_distances[tid] = IS_LINEAR ? best_dist_metric : std::sqrt(best_dist_metric);
                out_points[tid] = make_float3(0.0f, 0.0f, 0.0f);
                out_bary[tid] = make_float3(0.0f, 0.0f, 0.0f);
                out_hit_type[tid] = BVH_HIT_FACE;
                out_hit_index[tid] = -1;
                out_face_id[tid] = -1;
            }
        }
    }
}

static void launch_closest_vertices_and_edges_cpu(
    const torch::Tensor& points,
    const CuMesh& mesh,
    float tie_eps,
    int requested_stack,
    torch::Tensor& vertex_distances,
    torch::Tensor& vertex_points,
    torch::Tensor& vertex_ids,
    torch::Tensor& edge_distances,
    torch::Tensor& edge_points,
    torch::Tensor& edge_ids
) {
    const int count = static_cast<int>(points.size(0));
    const float3* query_points = reinterpret_cast<const float3*>(points.data_ptr<float>());
    const BvhNode* nodes = mesh.bvh_nodes.ptr;
    const int* prim_face_ids = mesh.bvh_face_ids.ptr;
    const float3* prim_tri_verts = mesh.bvh_triangle_verts.ptr;
    const int3* faces = mesh.faces.ptr;
    const int3* face2edge = mesh.face2edge.ptr;
    float* out_vertex_distances = vertex_distances.data_ptr<float>();
    float3* out_vertex_points = reinterpret_cast<float3*>(vertex_points.data_ptr<float>());
    int* out_vertex_ids = vertex_ids.data_ptr<int>();
    float* out_edge_distances = edge_distances.data_ptr<float>();
    float3* out_edge_points = reinterpret_cast<float3*>(edge_points.data_ptr<float>());
    int* out_edge_ids = edge_ids.data_ptr<int>();
    const float tie_eps_sq = tie_eps * tie_eps;

    #pragma omp parallel if(count >= 1024)
    {
        std::vector<int> stack;
        stack.reserve(static_cast<size_t>(std::max(1, requested_stack)));
        #pragma omp for schedule(static)
        for (int tid = 0; tid < count; ++tid) {
            const float3 query = query_points[tid];
            float best_vertex_dist_sq = std::numeric_limits<float>::infinity();
            float best_edge_dist_sq = std::numeric_limits<float>::infinity();
            float3 best_vertex_point = make_float3(0.0f, 0.0f, 0.0f);
            float3 best_edge_point = make_float3(0.0f, 0.0f, 0.0f);
            int best_vertex_id = -1;
            int best_edge_id = -1;
            stack.clear();

            int idx = 0;
            bool have_node = true;
            while (have_node) {
                const BvhNode node = nodes[idx];
                if (node.is_leaf != 0) {
                    for (int i = 0; i < node.count; ++i) {
                        const int prim_idx = node.start + i;
                        const int face_id = prim_face_ids[prim_idx];
                        const int3 face = faces[face_id];
                        const int3 face_edges = face2edge[face_id];
                        const float3 a = prim_tri_verts[3 * prim_idx + 0];
                        const float3 b = prim_tri_verts[3 * prim_idx + 1];
                        const float3 c = prim_tri_verts[3 * prim_idx + 2];
                        consider_primitive_point(query, a, face.x, tie_eps_sq,
                            best_vertex_dist_sq, best_vertex_point, best_vertex_id);
                        consider_primitive_point(query, b, face.y, tie_eps_sq,
                            best_vertex_dist_sq, best_vertex_point, best_vertex_id);
                        consider_primitive_point(query, c, face.z, tie_eps_sq,
                            best_vertex_dist_sq, best_vertex_point, best_vertex_id);
                        consider_primitive_point(query, closest_point_on_segment(query, a, b),
                            face_edges.x, tie_eps_sq,
                            best_edge_dist_sq, best_edge_point, best_edge_id);
                        consider_primitive_point(query, closest_point_on_segment(query, b, c),
                            face_edges.y, tie_eps_sq,
                            best_edge_dist_sq, best_edge_point, best_edge_id);
                        consider_primitive_point(query, closest_point_on_segment(query, c, a),
                            face_edges.z, tie_eps_sq,
                            best_edge_dist_sq, best_edge_point, best_edge_id);
                    }
                } else {
                    float child_dist[4];
                    int child_idx[4];
                    const int child_count = node.count;
                    for (int i = 0; i < 4; ++i) {
                        if (i < child_count) {
                            child_idx[i] = node.start + i;
                            child_dist[i] = aabb_dist_sq(nodes[child_idx[i]], query);
                        } else {
                            child_idx[i] = -1;
                            child_dist[i] = std::numeric_limits<float>::infinity();
                        }
                    }
                    #define CAS_TOPOLOGY_CPU_(i, j) do { \
                        if (child_dist[j] < child_dist[i]) { \
                            const float distance = child_dist[i]; child_dist[i] = child_dist[j]; child_dist[j] = distance; \
                            const int child = child_idx[i]; child_idx[i] = child_idx[j]; child_idx[j] = child; \
                        } \
                    } while (0)
                    CAS_TOPOLOGY_CPU_(0, 2);
                    CAS_TOPOLOGY_CPU_(1, 3);
                    CAS_TOPOLOGY_CPU_(0, 1);
                    CAS_TOPOLOGY_CPU_(2, 3);
                    CAS_TOPOLOGY_CPU_(1, 2);
                    #undef CAS_TOPOLOGY_CPU_
                    const float prune_dist_sq = std::max(
                        best_vertex_dist_sq, best_edge_dist_sq) + tie_eps_sq;
                    for (int i = 3; i >= 1; --i) {
                        if (i < child_count && child_dist[i] <= prune_dist_sq) {
                            stack.push_back(child_idx[i]);
                        }
                    }
                    if (child_count > 0 && child_dist[0] <= prune_dist_sq) {
                        idx = child_idx[0];
                        continue;
                    }
                }
                if (!stack.empty()) {
                    idx = stack.back();
                    stack.pop_back();
                } else {
                    have_node = false;
                }
            }
            out_vertex_distances[tid] = std::sqrt(best_vertex_dist_sq);
            out_vertex_points[tid] = best_vertex_point;
            out_vertex_ids[tid] = best_vertex_id;
            out_edge_distances[tid] = std::sqrt(best_edge_dist_sq);
            out_edge_points[tid] = best_edge_point;
            out_edge_ids[tid] = best_edge_id;
        }
    }
}

} // namespace

void CuMesh::build_bvh(
    const std::string& builder,
    int branching_factor,
    int leaf_size,
    int max_depth,
    const std::string& split_axis,
    int sah_bins,
    int min_prims_for_sah,
    float spatial_eps,
    bool refit,
    bool verbose
) {
    // build_bvh is a CPU algorithm (OpenMP + gnu_parallel::nth_element);
    // the kCUDA path just rounds primary buffers through host before/after
    // the build. On a CPU-resident mesh we skip those copies entirely and
    // leave the BVH buffers on host, which is what dataloader workers want.
    TORCH_CHECK(!refit, "build_bvh(refit=True) is not implemented in the first BVH version");
    TORCH_CHECK(builder == "median",
                "build_bvh builder='", builder, "' is not implemented; supported builders: 'median'");
    TORCH_CHECK(branching_factor >= 2 &&
                (branching_factor & (branching_factor - 1)) == 0,
                "build_bvh branching_factor must be a power of 2 (got ",
                branching_factor, ")");
    TORCH_CHECK(branching_factor == 2 || branching_factor == 4,
                "build_bvh branching_factor=", branching_factor,
                " is not supported by the current query kernels; use 2 or 4");
    TORCH_CHECK(leaf_size > 0, "build_bvh leaf_size must be positive");
    TORCH_CHECK(max_depth >= 0, "build_bvh max_depth must be >= 0 (0 means unlimited)");
    TORCH_CHECK(sah_bins > 0, "build_bvh sah_bins must be positive");
    TORCH_CHECK(min_prims_for_sah > 0, "build_bvh min_prims_for_sah must be positive");
    TORCH_CHECK(this->vertices.size > 0 && this->faces.size > 0,
                "build_bvh requires a non-empty mesh");

    // face2edge is NOT needed for BVH construction itself; only the GPU
    // query kernel reads it (to translate a hit to a global edge id). Build
    // it lazily on the first closest_points() call instead, so users who
    // only need build + node stats don't pay the ~2.8 ms at F=750k.
    const auto t0 = std::chrono::high_resolution_clock::now();

    const bool on_cuda = (this->device().type() == c10::kCUDA);
    cudaStream_t stream = on_cuda ? current_stream() : nullptr;
    const int V = static_cast<int>(this->vertices.size);
    const int F = static_cast<int>(this->faces.size);

    // Host-side views of the vertex / face buffers. On CUDA the buffers
    // live in device memory so we D2H into owned scratch; on CPU we just
    // alias the existing host pointers and skip the copy entirely.
    std::unique_ptr<float3[]> h_vertices_owned;
    std::unique_ptr<int3[]> h_faces_owned;
    const float3* h_vertices = nullptr;
    const int3*   h_faces    = nullptr;
    if (on_cuda) {
        // Uninitialized host buffers (POD). cudaMemcpyAsync overwrites them in
        // full, so the std::vector value-init (~15 MB at F=750k) is wasted work
        // and shows up as a bandwidth-bound spike when the OpenMP runtime keeps
        // worker threads spinning.
        h_vertices_owned.reset(new float3[V]);
        h_faces_owned.reset(new int3[F]);
        CUDA_CHECK(cudaMemcpyAsync(h_vertices_owned.get(), this->vertices.ptr, V * sizeof(float3), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_faces_owned.get(), this->faces.ptr, F * sizeof(int3), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        h_vertices = h_vertices_owned.get();
        h_faces    = h_faces_owned.get();
    } else {
        h_vertices = this->vertices.ptr;
        h_faces    = this->faces.ptr;
    }
    const auto t_after_d2h = std::chrono::high_resolution_clock::now();

    // Same idea for the per-face derived buffers: every entry is written by
    // the prepass loop below, so leave them uninitialized.
    std::unique_ptr<HostFaceBB[]> face_bbs(new HostFaceBB[F]);
    std::unique_ptr<float3[]> centroids(new float3[F]);

    // Parse split_mode early so the prepass loop can fold the root's
    // AABB + per-axis statistics reduction into the existing parallel
    // streaming pass. process_root_node() then consumes the precomputed
    // stats directly and skips its own scan, which was DRAM-bandwidth
    // bound (~27 MB read) and didn't speed up with more threads.
    const SplitMode split_mode = parse_split_mode(split_axis);
    const bool need_var    = (split_mode == SplitMode::Variance);
    const bool need_extent = (split_mode == SplitMode::Extent);

    float r_bb_min_x =  std::numeric_limits<float>::infinity();
    float r_bb_min_y =  std::numeric_limits<float>::infinity();
    float r_bb_min_z =  std::numeric_limits<float>::infinity();
    float r_bb_max_x = -std::numeric_limits<float>::infinity();
    float r_bb_max_y = -std::numeric_limits<float>::infinity();
    float r_bb_max_z = -std::numeric_limits<float>::infinity();
    double r_sx = 0.0, r_sy = 0.0, r_sz = 0.0;
    double r_sx2 = 0.0, r_sy2 = 0.0, r_sz2 = 0.0;
    float r_cmin_x =  std::numeric_limits<float>::infinity();
    float r_cmin_y =  std::numeric_limits<float>::infinity();
    float r_cmin_z =  std::numeric_limits<float>::infinity();
    float r_cmax_x = -std::numeric_limits<float>::infinity();
    float r_cmax_y = -std::numeric_limits<float>::infinity();
    float r_cmax_z = -std::numeric_limits<float>::infinity();

    // Per-face triangle bounding box + centroid, fused with the root
    // AABB / axis-stats reduction. Each iteration is independent and
    // touches only h_faces[fid] + 3 h_vertices entries, so the loop is
    // trivially data-parallel. Static scheduling keeps per-thread chunks
    // contiguous for L2-friendly writes into face_bbs/centroids. The 14
    // scalar reductions are register-resident per thread and reduce in
    // O(threads) at the end of the region, so the bandwidth cost is the
    // same as the original loop.
    #pragma omp parallel for schedule(static) if(F >= 4096) \
        reduction(min:r_bb_min_x, r_bb_min_y, r_bb_min_z, r_cmin_x, r_cmin_y, r_cmin_z) \
        reduction(max:r_bb_max_x, r_bb_max_y, r_bb_max_z, r_cmax_x, r_cmax_y, r_cmax_z) \
        reduction(+:r_sx, r_sy, r_sz, r_sx2, r_sy2, r_sz2)
    for (int fid = 0; fid < F; ++fid) {
        const int3 face = h_faces[fid];
        const float3 a = h_vertices[face.x];
        const float3 b = h_vertices[face.y];
        const float3 c = h_vertices[face.z];
        const float3 fb_min = host_min3(a, host_min3(b, c));
        const float3 fb_max = host_max3(a, host_max3(b, c));
        face_bbs[fid].bb_min = fb_min;
        face_bbs[fid].bb_max = fb_max;
        const float3 cent = make_host_float3(
            (a.x + b.x + c.x) / 3.0f,
            (a.y + b.y + c.y) / 3.0f,
            (a.z + b.z + c.z) / 3.0f);
        centroids[fid] = cent;
        r_bb_min_x = std::min(r_bb_min_x, fb_min.x);
        r_bb_min_y = std::min(r_bb_min_y, fb_min.y);
        r_bb_min_z = std::min(r_bb_min_z, fb_min.z);
        r_bb_max_x = std::max(r_bb_max_x, fb_max.x);
        r_bb_max_y = std::max(r_bb_max_y, fb_max.y);
        r_bb_max_z = std::max(r_bb_max_z, fb_max.z);
        if (need_var) {
            r_sx  += cent.x;             r_sy  += cent.y;             r_sz  += cent.z;
            r_sx2 += double(cent.x) * cent.x;
            r_sy2 += double(cent.y) * cent.y;
            r_sz2 += double(cent.z) * cent.z;
        } else if (need_extent) {
            r_cmin_x = std::min(r_cmin_x, cent.x); r_cmax_x = std::max(r_cmax_x, cent.x);
            r_cmin_y = std::min(r_cmin_y, cent.y); r_cmax_y = std::max(r_cmax_y, cent.y);
            r_cmin_z = std::min(r_cmin_z, cent.z); r_cmax_z = std::max(r_cmax_z, cent.z);
        }
    }

    // Derive the whole-range split axis from the reduced stats. This is
    // what process_root_node() would have computed at the end of its own
    // scan; doing it here lets us pass an opaque RootPrecomputed in.
    int root_axis_full;
    if (split_mode == SplitMode::X) {
        root_axis_full = 0;
    } else if (split_mode == SplitMode::Y) {
        root_axis_full = 1;
    } else if (split_mode == SplitMode::Z) {
        root_axis_full = 2;
    } else if (need_var) {
        const double inv = 1.0 / double(F);
        const double mx = r_sx * inv, my = r_sy * inv, mz = r_sz * inv;
        const double vx = r_sx2 * inv - mx * mx;
        const double vy = r_sy2 * inv - my * my;
        const double vz = r_sz2 * inv - mz * mz;
        root_axis_full = (vx >= vy && vx >= vz) ? 0 : (vy >= vz ? 1 : 2);
    } else {
        const float ex = r_cmax_x - r_cmin_x;
        const float ey = r_cmax_y - r_cmin_y;
        const float ez = r_cmax_z - r_cmin_z;
        root_axis_full = (ex >= ey && ex >= ez) ? 0 : (ey >= ez ? 1 : 2);
    }
    const RootPrecomputed root_pre{
        make_host_float3(r_bb_min_x, r_bb_min_y, r_bb_min_z),
        make_host_float3(r_bb_max_x, r_bb_max_y, r_bb_max_z),
        root_axis_full
    };
    const auto t_after_prepass = std::chrono::high_resolution_clock::now();

    HostBuildContext ctx;
    ctx.face_bbs = face_bbs.get();
    ctx.centroids = centroids.get();
    ctx.split_mode = split_mode;
    ctx.prims.resize(F);
    std::iota(ctx.prims.begin(), ctx.prims.end(), 0);
    ctx.options.builder = builder;
    ctx.options.branching_factor = branching_factor;
    ctx.options.leaf_size = leaf_size;
    ctx.options.max_depth = max_depth;
    ctx.options.split_axis = split_axis;
    ctx.options.sah_bins = sah_bins;
    ctx.options.min_prims_for_sah = min_prims_for_sah;
    ctx.options.spatial_eps = spatial_eps;
    ctx.options.refit = refit;
    ctx.options.verbose = verbose;

    // Pre-allocate the node array so concurrent tasks can claim slots via the
    // atomic counter without ever resizing the storage. Upper bound 2*F+64 is
    // provably safe for K in {2,4} with leaf_size>=1: bf=2 needs <= 2F-1
    // nodes, balanced bf=4 needs <= 4F/3, and empty-sibling inflation at the
    // last level is bounded by K-1 extra leaves per partitioned range. The
    // buffer is intentionally *uninitialized* (`new BvhNode[N]`); since
    // `BvhNode` is POD, untouched pages remain unbacked, so the only physical
    // memory cost is proportional to the actual node count written by tasks.
    const int max_nodes = std::max(64, 2 * F + 64);
    ctx.node_buf.reset(new BvhNode[max_nodes]);
    ctx.node_capacity = max_nodes;
    ctx.next_node.store(1, std::memory_order_relaxed);
    // Choose a task cutoff: bigger of (F / threads / 8) and 1024, so very
    // small meshes still fall back to nearly-serial execution and big meshes
    // produce ample tasks for work-stealing.
#ifdef _OPENMP
    const int omp_threads = std::max(1, omp_get_max_threads());
#else
    const int omp_threads = 1;
#endif
    ctx.task_cutoff = std::max(1024, F / (8 * omp_threads));

    const auto t_after_setup = std::chrono::high_resolution_clock::now();

#ifdef _OPENMP
    // Root is built OUTSIDE the omp parallel region. The AABB+axis stats
    // were already accumulated by the prepass loop above, so all that
    // remains here is the serial K-1 nth_element bisection. Then we enter
    // a parallel region and dispatch the K subtree tasks.
    int child_bounds[MAX_BF + 1];
    bool root_is_leaf = false;
    process_root_node(ctx, F, root_pre, child_bounds, &root_is_leaf);
    const auto t_after_root = std::chrono::high_resolution_clock::now();

    if (!root_is_leaf) {
        const int K = branching_factor;
        const int first_child = ctx.node_buf[0].start;
        const int cutoff = ctx.task_cutoff;
        #pragma omp parallel default(shared)
        {
            #pragma omp single nowait
            {
                for (int c = 0; c < K; ++c) {
                    const int cidx = first_child + c;
                    const int cb = child_bounds[c];
                    const int ce = child_bounds[c + 1];
                    const bool spawn = (ce - cb) >= cutoff;
                    #pragma omp task if(spawn) firstprivate(cidx, cb, ce) shared(ctx) default(shared)
                    fill_node(ctx, cidx, cb, ce, 1);
                }
            }
        }
    }
#else
    const auto t_after_root = std::chrono::high_resolution_clock::now();
    fill_node(ctx, 0, 0, F, 0);
#endif

    const auto t_after_build = std::chrono::high_resolution_clock::now();

    // Number of nodes actually claimed by the parallel tasks. The buffer
    // beyond `used_nodes` is left untouched.
    const int used_nodes = ctx.next_node.load(std::memory_order_relaxed);
    TORCH_CHECK(used_nodes <= ctx.node_capacity,
                "build_bvh internal error: used_nodes=", used_nodes,
                " exceeds capacity=", ctx.node_capacity);

    // Post-build single-pass scan to compute stats; `node.reserved` holds the
    // depth that fill_node stashed during construction.
    BvhStats& s = ctx.stats;
    s.num_leaves = 0;
    s.max_depth_observed = 0;
    s.max_leaf_prims = 0;
    s.empty_leaf_count = 0;
    double leaf_depth_sum = 0.0;
    for (int i = 0; i < used_nodes; ++i) {
        const BvhNode& n = ctx.node_buf[i];
        if (n.is_leaf) {
            s.num_leaves += 1;
            s.max_depth_observed = std::max(s.max_depth_observed, n.reserved);
            s.max_leaf_prims = std::max(s.max_leaf_prims, n.count);
            if (n.count == 0) s.empty_leaf_count += 1;
            leaf_depth_sum += double(n.reserved);
        }
    }
    s.avg_leaf_depth = s.num_leaves > 0 ? leaf_depth_sum / double(s.num_leaves) : 0.0;

    const auto t_after_stats = std::chrono::high_resolution_clock::now();

    // Allocate the BVH output buffers explicitly on the mesh's current
    // device. Buffer::resize() on a previously-undefined buffer falls back
    // to CUDA allocation (see `device()` default in utils.h); for a CPU
    // mesh that would mismatch the rest of the storage and segfault the
    // std::memcpy below.
    const c10::Device mesh_dev = this->device();
    const size_t prims_size = ctx.prims.size();
    this->bvh_nodes.free();
    this->bvh_nodes.init(static_cast<size_t>(used_nodes), mesh_dev);
    this->bvh_nodes.size = static_cast<size_t>(used_nodes);
    this->bvh_face_ids.free();
    this->bvh_face_ids.init(prims_size, mesh_dev);
    this->bvh_face_ids.size = prims_size;
    // Push the built node array + primitive id array into the mesh-resident
    // buffers. On CUDA we async-memcpy onto the mesh's CUDA stream; on a
    // CPU mesh the buffers were already allocated on host by resize(), so
    // a straight std::memcpy keeps the build off the GPU entirely.
    if (on_cuda) {
        CUDA_CHECK(cudaMemcpyAsync(this->bvh_nodes.ptr, ctx.node_buf.get(),
                                   static_cast<size_t>(used_nodes) * sizeof(BvhNode),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(this->bvh_face_ids.ptr, ctx.prims.data(), ctx.prims.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    } else {
        std::memcpy(this->bvh_nodes.ptr, ctx.node_buf.get(),
                    static_cast<size_t>(used_nodes) * sizeof(BvhNode));
        std::memcpy(this->bvh_face_ids.ptr, ctx.prims.data(),
                    ctx.prims.size() * sizeof(int));
    }
    // Pre-pack per-primitive triangle vertex coordinates in BVH-leaf order
    // so the closest_points kernel can read each triangle via three
    // sequential float3 loads instead of indirecting through
    // faces[fid] -> vertices[face.{x,y,z}]. Uses 36 B per primitive.
    this->bvh_triangle_verts.free();
    this->bvh_triangle_verts.init(static_cast<size_t>(3) * prims_size, mesh_dev);
    this->bvh_triangle_verts.size = static_cast<size_t>(3) * prims_size;
    if (F > 0) {
        if (on_cuda) {
            const int pack_threads = 256;
            const int pack_blocks = (F + pack_threads - 1) / pack_threads;
            pack_bvh_triangle_verts_kernel<<<pack_blocks, pack_threads, 0, stream>>>(
                F,
                this->bvh_face_ids.ptr,
                this->faces.ptr,
                this->vertices.ptr,
                this->bvh_triangle_verts.ptr);
            CUDA_CHECK(cudaGetLastError());
        } else {
            // CPU equivalent of pack_bvh_triangle_verts_kernel. We reuse
            // the host views (h_faces / h_vertices) which already alias
            // the mesh buffers on CPU, so there is no extra indirection.
            const int num_prims = static_cast<int>(ctx.prims.size());
            float3* out_tri = this->bvh_triangle_verts.ptr;
            #pragma omp parallel for schedule(static) if(num_prims >= 4096)
            for (int i = 0; i < num_prims; ++i) {
                const int fid = ctx.prims[i];
                const int3 f = h_faces[fid];
                out_tri[3 * i + 0] = h_vertices[f.x];
                out_tri[3 * i + 1] = h_vertices[f.y];
                out_tri[3 * i + 2] = h_vertices[f.z];
            }
        }
    }
    if (on_cuda) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const auto t1 = std::chrono::high_resolution_clock::now();
    ctx.stats.num_nodes = used_nodes;
    ctx.stats.num_faces = F;
    ctx.stats.branching_factor = branching_factor;
    ctx.stats.leaf_size = leaf_size;
    const int required_stack = 1 + (branching_factor - 1) * ctx.stats.max_depth_observed;
    ctx.stats.recommended_stack_size = round_stack_size(std::max(1, required_stack));
    ctx.stats.node_bytes = static_cast<int64_t>(used_nodes) * static_cast<int64_t>(sizeof(BvhNode));
    ctx.stats.prim_bytes = static_cast<int64_t>(ctx.prims.size() * sizeof(int));
    ctx.stats.build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    this->bvh_options = ctx.options;
    this->bvh_stats_data = ctx.stats;
    this->bvh_is_built = true;

    if (verbose) {
        auto ms = [](auto a, auto b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr,
            "[bvh.build F=%d V=%d T=%d] d2h=%.2f  prepass=%.2f  setup=%.2f  root=%.2f  subtrees=%.2f  stats=%.2f  h2d=%.2f  total=%.2f ms\n",
            F, V, omp_threads,
            ms(t0, t_after_d2h),
            ms(t_after_d2h, t_after_prepass),
            ms(t_after_prepass, t_after_setup),
            ms(t_after_setup, t_after_root),
            ms(t_after_root, t_after_build),
            ms(t_after_build, t_after_stats),
            ms(t_after_stats, t1),
            ms(t0, t1));
    }
}

std::unordered_map<std::string, double> CuMesh::bvh_stats() const {
    std::unordered_map<std::string, double> out;
    out["is_built"] = this->bvh_is_built ? 1.0 : 0.0;
    out["num_nodes"] = static_cast<double>(this->bvh_stats_data.num_nodes);
    out["num_leaves"] = static_cast<double>(this->bvh_stats_data.num_leaves);
    out["num_faces"] = static_cast<double>(this->bvh_stats_data.num_faces);
    out["branching_factor"] = static_cast<double>(this->bvh_stats_data.branching_factor);
    out["leaf_size"] = static_cast<double>(this->bvh_stats_data.leaf_size);
    out["max_depth_observed"] = static_cast<double>(this->bvh_stats_data.max_depth_observed);
    out["avg_leaf_depth"] = this->bvh_stats_data.avg_leaf_depth;
    out["max_leaf_prims"] = static_cast<double>(this->bvh_stats_data.max_leaf_prims);
    out["empty_leaf_count"] = static_cast<double>(this->bvh_stats_data.empty_leaf_count);
    out["node_bytes"] = static_cast<double>(this->bvh_stats_data.node_bytes);
    out["prim_bytes"] = static_cast<double>(this->bvh_stats_data.prim_bytes);
    out["build_ms"] = this->bvh_stats_data.build_ms;
    out["recommended_stack_size"] = static_cast<double>(this->bvh_stats_data.recommended_stack_size);
    return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
CuMesh::closest_points(
    const torch::Tensor& points,
    bool return_distance,
    bool return_point,
    bool return_barycentric,
    bool return_hit,
    const std::string& stack_policy,
    int stack_size,
    int max_static_stack,
    float hit_eps,
    float initial_max_distance,
    const std::string& tie_break,
    const std::string& norm
) {
    (void)return_distance;
    (void)return_point;
    (void)return_barycentric;
    (void)return_hit;
    const c10::Device mesh_dev = this->device();
    const bool on_cuda = (mesh_dev.type() == c10::kCUDA);
    const bool on_cpu = (mesh_dev.type() == c10::kCPU);
    TORCH_CHECK(on_cuda || on_cpu,
                "closest_points supports CPU or CUDA meshes, got device '",
                mesh_dev.str(), "'");
    TORCH_CHECK(this->bvh_is_built && !this->bvh_nodes.is_empty() && !this->bvh_face_ids.is_empty(),
                "closest_points requires build_bvh() to be called first");
    // Lazily build edge/face adjacency on first query. The closest_points
    // GPU kernel reads face2edge[fid] to translate a triangle-edge hit
    // into a global edge index; build_bvh() no longer eagerly computes
    // this so users who only need the tree don't pay for it.
    if (this->face2edge.is_empty()) {
        if (on_cuda) {
            this->get_edge_face_adjacency();
        } else {
            ensure_cpu_face2edge(*this);
        }
    }
    TORCH_CHECK(points.device() == mesh_dev,
                "closest_points points must live on the same device as the mesh (points=",
                points.device().str(), ", mesh=", mesh_dev.str(), ")");
    TORCH_CHECK(points.dtype() == torch::kFloat32, "closest_points points must be float32");
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 3,
                "closest_points points must have shape [N, 3]");
    TORCH_CHECK(hit_eps >= 0.0f, "closest_points hit_eps must be non-negative");
    TORCH_CHECK(initial_max_distance >= 0.0f,
                "closest_points initial_max_distance must be non-negative (0 means infinity)");
    TORCH_CHECK(tie_break == "vertex_edge_face_then_min_id",
                "closest_points tie_break='", tie_break, "' is not implemented; supported: 'vertex_edge_face_then_min_id'");
    TORCH_CHECK(stack_policy == "auto" || stack_policy == "manual",
                "closest_points stack_policy must be 'auto' or 'manual'");
    TORCH_CHECK(max_static_stack > 0, "closest_points max_static_stack must be positive");
    TORCH_CHECK(norm == "l2" || norm == "l1" || norm == "linf",
                "closest_points norm='", norm, "' is not supported; expected 'l2', 'l1' or 'linf'");
    if (stack_policy == "manual") {
        TORCH_CHECK(stack_size > 0, "closest_points stack_policy='manual' requires stack_size > 0");
    }

    torch::Tensor q = points.contiguous();
    const int required_stack = 1 + (this->bvh_stats_data.branching_factor - 1) * this->bvh_stats_data.max_depth_observed;
    int requested_stack = stack_policy == "manual" ? stack_size : this->bvh_stats_data.recommended_stack_size;
    if (stack_policy == "auto" && stack_size > 0) {
        requested_stack = stack_size;
    }
    TORCH_CHECK(requested_stack >= required_stack,
                "closest_points stack too small: requested ", requested_stack,
                ", required ", required_stack,
                " (max_depth_observed=", this->bvh_stats_data.max_depth_observed,
                ", branching_factor=", this->bvh_stats_data.branching_factor, ")");
    TORCH_CHECK(requested_stack <= max_static_stack,
                "closest_points stack exceeds max_static_stack: requested ", requested_stack,
                ", max_static_stack ", max_static_stack,
                ". Increase max_static_stack or rebuild with larger leaf_size / smaller max_depth.");
    const int dispatch_stack = round_stack_size(requested_stack);
    TORCH_CHECK(dispatch_stack <= max_static_stack && dispatch_stack <= 256,
                "closest_points required stack dispatch size ", dispatch_stack,
                " exceeds supported max ", std::min(max_static_stack, 256),
                " (required=", required_stack,
                ", max_depth_observed=", this->bvh_stats_data.max_depth_observed,
                ", branching_factor=", this->bvh_stats_data.branching_factor,
                "). Rebuild with larger leaf_size / smaller max_depth or compile larger stack templates.");

    const int64_t N = q.size(0);
    auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(q.device());
    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(q.device());
    torch::Tensor distances = torch::empty({N}, opts_f);
    torch::Tensor closest = torch::empty({N, 3}, opts_f);
    torch::Tensor bary = torch::empty({N, 3}, opts_f);
    torch::Tensor hit_type = torch::empty({N}, opts_i);
    torch::Tensor hit_index = torch::empty({N}, opts_i);
    torch::Tensor face_id = torch::empty({N}, opts_i);

    const int norm_kind = (norm == "l1") ? 1 : (norm == "linf") ? 2 : 0;
    if (on_cuda) {
        #define CUMESH_DISPATCH_CLOSEST(STACK)                                              \
            do {                                                                            \
                switch (norm_kind) {                                                        \
                    case 1:                                                                 \
                        launch_closest_points<STACK, 1>(q, *this, initial_max_distance,     \
                            hit_eps, distances, closest, bary, hit_type, hit_index, face_id); \
                        break;                                                              \
                    case 2:                                                                 \
                        launch_closest_points<STACK, 2>(q, *this, initial_max_distance,     \
                            hit_eps, distances, closest, bary, hit_type, hit_index, face_id); \
                        break;                                                              \
                    default:                                                                \
                        launch_closest_points<STACK, 0>(q, *this, initial_max_distance,     \
                            hit_eps, distances, closest, bary, hit_type, hit_index, face_id); \
                        break;                                                              \
                }                                                                           \
            } while (0)

        if (dispatch_stack <= 16) {
            CUMESH_DISPATCH_CLOSEST(16);
        } else if (dispatch_stack <= 32) {
            CUMESH_DISPATCH_CLOSEST(32);
        } else if (dispatch_stack <= 64) {
            CUMESH_DISPATCH_CLOSEST(64);
        } else if (dispatch_stack <= 128) {
            CUMESH_DISPATCH_CLOSEST(128);
        } else {
            CUMESH_DISPATCH_CLOSEST(256);
        }
        #undef CUMESH_DISPATCH_CLOSEST
    } else {
        switch (norm_kind) {
            case 1:
                launch_closest_points_cpu<1>(q, *this, initial_max_distance, hit_eps,
                    dispatch_stack, distances, closest, bary, hit_type, hit_index, face_id);
                break;
            case 2:
                launch_closest_points_cpu<2>(q, *this, initial_max_distance, hit_eps,
                    dispatch_stack, distances, closest, bary, hit_type, hit_index, face_id);
                break;
            default:
                launch_closest_points_cpu<0>(q, *this, initial_max_distance, hit_eps,
                    dispatch_stack, distances, closest, bary, hit_type, hit_index, face_id);
                break;
        }
    }

    return std::make_tuple(distances, closest, bary, hit_type, hit_index, face_id);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
CuMesh::closest_vertices_and_edges(
    const torch::Tensor& points,
    const std::string& stack_policy,
    int stack_size,
    int max_static_stack,
    float tie_eps
) {
    const c10::Device mesh_dev = this->device();
    const bool on_cuda = mesh_dev.type() == c10::kCUDA;
    const bool on_cpu = mesh_dev.type() == c10::kCPU;
    TORCH_CHECK(on_cuda || on_cpu,
                "closest_vertices_and_edges supports CPU or CUDA meshes, got device '",
                mesh_dev.str(), "'");
    TORCH_CHECK(this->bvh_is_built && !this->bvh_nodes.is_empty()
                    && !this->bvh_face_ids.is_empty() && !this->bvh_triangle_verts.is_empty(),
                "closest_vertices_and_edges requires build_bvh() to be called first");
    if (this->face2edge.is_empty()) {
        if (on_cuda) {
            this->get_edge_face_adjacency();
        } else {
            ensure_cpu_face2edge(*this);
        }
    }
    TORCH_CHECK(points.device() == mesh_dev,
                "closest_vertices_and_edges points must live on the same device as the mesh");
    TORCH_CHECK(points.dtype() == torch::kFloat32,
                "closest_vertices_and_edges points must be float32");
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 3,
                "closest_vertices_and_edges points must have shape [N, 3]");
    TORCH_CHECK(stack_policy == "auto" || stack_policy == "manual",
                "closest_vertices_and_edges stack_policy must be 'auto' or 'manual'");
    TORCH_CHECK(max_static_stack > 0,
                "closest_vertices_and_edges max_static_stack must be positive");
    TORCH_CHECK(tie_eps >= 0.0f,
                "closest_vertices_and_edges tie_eps must be non-negative");
    if (stack_policy == "manual") {
        TORCH_CHECK(stack_size > 0,
                    "closest_vertices_and_edges stack_policy='manual' requires stack_size > 0");
    }

    torch::Tensor query_points = points.contiguous();
    const int required_stack = 1 + (this->bvh_stats_data.branching_factor - 1)
        * this->bvh_stats_data.max_depth_observed;
    int requested_stack = stack_policy == "manual"
        ? stack_size
        : this->bvh_stats_data.recommended_stack_size;
    if (stack_policy == "auto" && stack_size > 0) requested_stack = stack_size;
    TORCH_CHECK(requested_stack >= required_stack,
                "closest_vertices_and_edges stack too small: requested ", requested_stack,
                ", required ", required_stack);
    TORCH_CHECK(requested_stack <= max_static_stack,
                "closest_vertices_and_edges stack exceeds max_static_stack: requested ",
                requested_stack, ", max_static_stack ", max_static_stack);
    const int dispatch_stack = round_stack_size(requested_stack);
    TORCH_CHECK(dispatch_stack <= max_static_stack && dispatch_stack <= 256,
                "closest_vertices_and_edges required stack dispatch size ", dispatch_stack,
                " exceeds supported max ", std::min(max_static_stack, 256));

    const int64_t count = query_points.size(0);
    auto float_options = torch::TensorOptions().dtype(torch::kFloat32).device(mesh_dev);
    auto int_options = torch::TensorOptions().dtype(torch::kInt32).device(mesh_dev);
    torch::Tensor vertex_distances = torch::empty({count}, float_options);
    torch::Tensor vertex_points = torch::empty({count, 3}, float_options);
    torch::Tensor vertex_ids = torch::empty({count}, int_options);
    torch::Tensor edge_distances = torch::empty({count}, float_options);
    torch::Tensor edge_points = torch::empty({count, 3}, float_options);
    torch::Tensor edge_ids = torch::empty({count}, int_options);

    if (count > 0 && on_cuda) {
        #define CUMESH_DISPATCH_TOPOLOGY(STACK) \
            launch_closest_vertices_and_edges<STACK>(query_points, *this, tie_eps, \
                vertex_distances, vertex_points, vertex_ids, \
                edge_distances, edge_points, edge_ids)
        if (dispatch_stack <= 16) {
            CUMESH_DISPATCH_TOPOLOGY(16);
        } else if (dispatch_stack <= 32) {
            CUMESH_DISPATCH_TOPOLOGY(32);
        } else if (dispatch_stack <= 64) {
            CUMESH_DISPATCH_TOPOLOGY(64);
        } else if (dispatch_stack <= 128) {
            CUMESH_DISPATCH_TOPOLOGY(128);
        } else {
            CUMESH_DISPATCH_TOPOLOGY(256);
        }
        #undef CUMESH_DISPATCH_TOPOLOGY
    } else if (count > 0) {
        launch_closest_vertices_and_edges_cpu(
            query_points, *this, tie_eps, dispatch_stack,
            vertex_distances, vertex_points, vertex_ids,
            edge_distances, edge_points, edge_ids);
    }
    return std::make_tuple(
        vertex_distances, vertex_points, vertex_ids,
        edge_distances, edge_points, edge_ids);
}

} // namespace cumesh
