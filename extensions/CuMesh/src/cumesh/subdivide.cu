#include "cumesh.h"
#include "../shared.h"
#include <cub/cub.cuh>
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAGuard.h>


namespace cumesh {


__device__ inline float3 pn_add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}


__device__ inline float3 pn_sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}


__device__ inline float3 pn_mul(float3 value, float scale) {
    return make_float3(value.x * scale, value.y * scale, value.z * scale);
}


__device__ inline float pn_dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}


__device__ inline float3 pn_normalize(float3 value) {
    const float length_squared = pn_dot(value, value);
    if (!(length_squared > 1.0e-24f) || !isfinite(length_squared)) {
        return make_float3(0.0f, 0.0f, 0.0f);
    }
    return pn_mul(value, rsqrtf(length_squared));
}


__device__ inline float3 pn_position_edge_control(
    float3 start,
    float3 end,
    float3 start_normal
) {
    const float3 edge = pn_sub(end, start);
    return pn_mul(pn_sub(
        pn_add(pn_mul(start, 2.0f), end),
        pn_mul(start_normal, pn_dot(edge, start_normal))
    ), 1.0f / 3.0f);
}


__device__ inline float3 pn_normal_edge_control(
    float3 start,
    float3 end,
    float3 start_normal,
    float3 end_normal
) {
    const float3 edge = pn_sub(end, start);
    const float length_squared = pn_dot(edge, edge);
    const float coefficient = length_squared > 1.0e-24f
        ? 2.0f * pn_dot(edge, pn_add(start_normal, end_normal)) / length_squared
        : 0.0f;
    return pn_normalize(pn_sub(
        pn_add(start_normal, end_normal),
        pn_mul(edge, coefficient)
    ));
}


template <typename index_t>
__global__ void evaluate_pn_kernel(
    int64_t query_count,
    int attr_channels,
    const float3* vertices,
    const int3* faces,
    const float* corner_attrs,
    const index_t* face_ids,
    const float* uvw,
    float3* positions,
    float3* normals
) {
    const int64_t query_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (query_id >= query_count) return;
    const int64_t face_id = static_cast<int64_t>(face_ids[query_id]);
    const int3 face = faces[face_id];
    const float3 p0 = vertices[face.x];
    const float3 p1 = vertices[face.y];
    const float3 p2 = vertices[face.z];
    const float* attributes = corner_attrs + face_id * 3 * attr_channels;
    const float3 n0 = pn_normalize(make_float3(
        attributes[0], attributes[1], attributes[2]
    ));
    const float3 n1 = pn_normalize(make_float3(
        attributes[attr_channels],
        attributes[attr_channels + 1],
        attributes[attr_channels + 2]
    ));
    const float3 n2 = pn_normalize(make_float3(
        attributes[2 * attr_channels],
        attributes[2 * attr_channels + 1],
        attributes[2 * attr_channels + 2]
    ));

    const float3 b210 = pn_position_edge_control(p0, p1, n0);
    const float3 b120 = pn_position_edge_control(p1, p0, n1);
    const float3 b021 = pn_position_edge_control(p1, p2, n1);
    const float3 b012 = pn_position_edge_control(p2, p1, n2);
    const float3 b102 = pn_position_edge_control(p2, p0, n2);
    const float3 b201 = pn_position_edge_control(p0, p2, n0);
    const float3 edge_average = pn_mul(
        pn_add(pn_add(pn_add(b210, b120), pn_add(b021, b012)), pn_add(b102, b201)),
        1.0f / 6.0f
    );
    const float3 vertex_average = pn_mul(
        pn_add(pn_add(p0, p1), p2), 1.0f / 3.0f
    );
    const float3 b111 = pn_add(
        edge_average, pn_mul(pn_sub(edge_average, vertex_average), 0.5f)
    );

    const float u = uvw[3 * query_id];
    const float v = uvw[3 * query_id + 1];
    const float w = uvw[3 * query_id + 2];
    float3 position = make_float3(0.0f, 0.0f, 0.0f);
    position = pn_add(position, pn_mul(p0, u * u * u));
    position = pn_add(position, pn_mul(p1, v * v * v));
    position = pn_add(position, pn_mul(p2, w * w * w));
    position = pn_add(position, pn_mul(b210, 3.0f * u * u * v));
    position = pn_add(position, pn_mul(b120, 3.0f * u * v * v));
    position = pn_add(position, pn_mul(b021, 3.0f * v * v * w));
    position = pn_add(position, pn_mul(b012, 3.0f * v * w * w));
    position = pn_add(position, pn_mul(b102, 3.0f * u * w * w));
    position = pn_add(position, pn_mul(b201, 3.0f * u * u * w));
    position = pn_add(position, pn_mul(b111, 6.0f * u * v * w));
    positions[query_id] = position;

    const float3 n110 = pn_normal_edge_control(p0, p1, n0, n1);
    const float3 n011 = pn_normal_edge_control(p1, p2, n1, n2);
    const float3 n101 = pn_normal_edge_control(p2, p0, n2, n0);
    float3 normal = make_float3(0.0f, 0.0f, 0.0f);
    normal = pn_add(normal, pn_mul(n0, u * u));
    normal = pn_add(normal, pn_mul(n1, v * v));
    normal = pn_add(normal, pn_mul(n2, w * w));
    normal = pn_add(normal, pn_mul(n110, 2.0f * u * v));
    normal = pn_add(normal, pn_mul(n011, 2.0f * v * w));
    normal = pn_add(normal, pn_mul(n101, 2.0f * u * w));
    normals[query_id] = pn_normalize(normal);
}


std::tuple<torch::Tensor, torch::Tensor> CuMesh::evaluate_pn(
    const torch::Tensor& face_ids,
    const torch::Tensor& uvw
) {
    CUMESH_REQUIRE_CUDA();
    TORCH_CHECK(this->attr_channels >= 3 && !this->corner_attrs.is_empty(),
                "evaluate_pn requires corner_attrs with at least 3 normal channels");
    TORCH_CHECK(face_ids.is_cuda() && uvw.is_cuda(),
                "evaluate_pn inputs must be CUDA tensors");
    TORCH_CHECK(face_ids.device() == this->device() && uvw.device() == this->device(),
                "evaluate_pn inputs must share the mesh CUDA device");
    TORCH_CHECK(face_ids.dim() == 1, "face_ids must have shape [Q]");
    TORCH_CHECK(face_ids.scalar_type() == torch::kInt32
                || face_ids.scalar_type() == torch::kInt64,
                "face_ids must be int32 or int64");
    TORCH_CHECK(uvw.scalar_type() == torch::kFloat32,
                "uvw must be float32");
    TORCH_CHECK(uvw.dim() == 2 && uvw.size(1) == 3
                && uvw.size(0) == face_ids.size(0),
                "uvw must have shape [Q, 3]");
    auto query_faces = face_ids.contiguous();
    auto query_uvw = uvw.contiguous();
    if (query_faces.numel() > 0) {
        const int64_t minimum = query_faces.min().item<int64_t>();
        const int64_t maximum = query_faces.max().item<int64_t>();
        TORCH_CHECK(minimum >= 0 && maximum < this->num_faces(),
                    "face_ids must be in [0, ", this->num_faces(), ")");
    }
    c10::cuda::CUDAGuard device_guard(this->device());
    auto positions = torch::empty({query_faces.size(0), 3}, query_uvw.options());
    auto normals = torch::empty_like(positions);
    if (query_faces.numel() > 0) {
        const int blocks = static_cast<int>(
            (query_faces.numel() + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        AT_DISPATCH_INDEX_TYPES(
            query_faces.scalar_type(), "cumesh_evaluate_pn", [&] {
                evaluate_pn_kernel<index_t><<<
                    blocks, BLOCK_SIZE, 0, current_stream()
                >>>(
                    query_faces.numel(),
                    this->attr_channels,
                    this->vertices.ptr,
                    this->faces.ptr,
                    this->corner_attrs.ptr,
                    query_faces.data_ptr<index_t>(),
                    query_uvw.data_ptr<float>(),
                    reinterpret_cast<float3*>(positions.data_ptr<float>()),
                    reinterpret_cast<float3*>(normals.data_ptr<float>())
                );
            }
        );
        CUDA_CHECK(cudaGetLastError());
    }
    return std::make_tuple(positions, normals);
}


// ===========================================================================
// Adaptive edge-split subdivision with per-face per-corner attribute
// interpolation.
//
// For each triangle, any incident edge whose length exceeds the user
// threshold is split at its midpoint. Depending on how many of the 3 edges
// are split, the triangle is replaced by:
//
//     0 split -> 1 sub-tri  (unchanged)
//     1 split -> 2 sub-tris
//     2 split -> 3 sub-tris (the quadrilateral half is cut along its
//                            shorter diagonal)
//     3 split -> 4 sub-tris (regular 1-to-4 subdivision)
//
// Midpoint vertex positions are simple averages of the two endpoints.
// Per-corner attributes for a midpoint corner are averaged from the two
// adjacent corner attributes WITHIN THE SAME FACE only -- this preserves
// hard-edge / UV-seam discontinuities across faces.
// ===========================================================================


// ---------- LUTs ----------------------------------------------------------
//
// Per-face the 3 "midpoint corner descriptors" are encoded as:
//   0,1,2  -> original corners c0, c1, c2 (= face indices 0,1,2)
//   3      -> midpoint m01 (edge between c0 and c1, == face2edge.x)
//   4      -> midpoint m12 (edge between c1 and c2, == face2edge.y)
//   5      -> midpoint m20 (edge between c2 and c0, == face2edge.z)
//
// The "_n" suffix denotes how many output sub-tris (1, 2, 3, or 4).
// Patterns are indexed by bits = b0|b1<<1|b2<<2 where b_i = "edge i split".
//
// For 2-edge patterns (bits 3, 5, 6) there are two possible diagonal
// choices for the quadrilateral half, denoted "_a" / "_b" below; the
// kernel selects whichever has the shorter cut.

// bits=0 (no split): 1 sub-tri
__device__ static const int LUT_0[1 * 3] = { 0, 1, 2 };

// bits=1 (m01 only): 2 sub-tris
//   (c0, m01, c2)
//   (m01, c1, c2)
__device__ static const int LUT_1[2 * 3] = {
    0, 3, 2,
    3, 1, 2,
};

// bits=2 (m12 only): 2 sub-tris
//   (c0, c1, m12)
//   (c0, m12, c2)
__device__ static const int LUT_2[2 * 3] = {
    0, 1, 4,
    0, 4, 2,
};

// bits=4 (m20 only): 2 sub-tris
//   (c0, c1, m20)
//   (m20, c1, c2)
__device__ static const int LUT_4[2 * 3] = {
    0, 1, 5,
    5, 1, 2,
};

// bits=3 (m01 + m12): quad (c0, m01, m12, c2) + small (c1, m12, m01)
//   diag-a: split along (c0, m12)
//   diag-b: split along (m01, c2)
__device__ static const int LUT_3a[3 * 3] = {
    1, 4, 3,           // small tri
    0, 3, 4,           // quad split-a: (c0, m01, m12)
    0, 4, 2,           // quad split-a: (c0, m12, c2)
};
__device__ static const int LUT_3b[3 * 3] = {
    1, 4, 3,
    0, 3, 2,           // quad split-b: (c0, m01, c2)
    3, 4, 2,           // quad split-b: (m01, m12, c2)
};

// bits=5 (m01 + m20): quad (m01, c1, c2, m20) + small (c0, m01, m20)
//   diag-a: split along (m01, c2)
//   diag-b: split along (c1, m20)
__device__ static const int LUT_5a[3 * 3] = {
    0, 3, 5,
    3, 1, 2,
    3, 2, 5,
};
__device__ static const int LUT_5b[3 * 3] = {
    0, 3, 5,
    3, 1, 5,
    5, 1, 2,
};

// bits=6 (m12 + m20): quad (c0, c1, m12, m20) + small (c2, m20, m12)
//   diag-a: split along (c0, m12)
//   diag-b: split along (c1, m20)
__device__ static const int LUT_6a[3 * 3] = {
    2, 5, 4,
    0, 1, 4,
    0, 4, 5,
};
__device__ static const int LUT_6b[3 * 3] = {
    2, 5, 4,
    0, 1, 5,
    5, 1, 4,
};

// bits=7 (all three split): 1-to-4 subdivision
__device__ static const int LUT_7[4 * 3] = {
    0, 3, 5,
    3, 1, 4,
    5, 4, 2,
    3, 4, 5,
};

// Per-pattern sub-tri count
__device__ static const int LUT_NSUB[8] = { 1, 2, 2, 3, 2, 3, 3, 4 };


// ---------- helpers ------------------------------------------------------

__host__ __device__ inline int popcount3(int bits) {
    // bits in [0,7]
    return ((bits >> 0) & 1) + ((bits >> 1) & 1) + ((bits >> 2) & 1);
}


// ---------- Kernel 1: mark long edges ------------------------------------

__global__ void mark_long_edges_kernel(
    int E,
    const uint64_t* edges,
    const float3*   vertices,
    float           thresh_sq,
    int*            edge_split           // (E,) 0/1
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    uint64_t pk = edges[e];
    int v0 = int(pk >> 32);
    int v1 = int(pk & 0xFFFFFFFFu);
    float3 A = vertices[v0];
    float3 B = vertices[v1];
    float dx = A.x - B.x, dy = A.y - B.y, dz = A.z - B.z;
    edge_split[e] = (dx*dx + dy*dy + dz*dz > thresh_sq) ? 1 : 0;
}


// ---------- Kernel 2: write midpoint positions ---------------------------

__global__ void write_midpoint_positions_kernel(
    int E,
    const uint64_t* edges,
    const int*      edge_split,
    const int*      edge_mid_offset,     // exclusive scan of edge_split
    int             Nv_old,
    float3*         vertices_out         // (Nv_old + Nadd,)
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (!edge_split[e]) return;
    uint64_t pk = edges[e];
    int v0 = int(pk >> 32);
    int v1 = int(pk & 0xFFFFFFFFu);
    float3 A = vertices_out[v0];
    float3 B = vertices_out[v1];
    float3 M;
    M.x = 0.5f * (A.x + B.x);
    M.y = 0.5f * (A.y + B.y);
    M.z = 0.5f * (A.z + B.z);
    vertices_out[Nv_old + edge_mid_offset[e]] = M;
}


// ---------- Kernel 2-PN-a: per-face PN edge data --------------------------
//
// For each face, for each of its 3 face-edge slots whose underlying edge
// is split, compute and store:
//   - m_f: PN-Triangle cubic-Bezier midpoint at t=0.5 on that edge,
//          m_f = 0.5(Pi+Pj) + (1/8)( proj_perp(d, Ni) - proj_perp(d, Nj) )
//          with d = Pj - Pi, proj_perp(v, n) = v - (v.n) n. The inner
//          b111 control point is irrelevant on the edge, so this is the
//          exact PN cubic Bezier evaluated at t=0.5.
//   - n_f: interpolated unit normal at t=0.5, i.e. normalize(Ni + Nj).
//
// Consumed by ``resolve_pn_midpoint_kernel`` for tangent-plane
// intersection on hard seams (cnt == 2), lone-face fallback on
// boundaries (cnt == 1), or arithmetic mean on non-manifold edges
// (cnt >= 3).
//
// Layout of ``face_pn_data`` is (F, 3, 6) with the last axis packing
// ``[m.x, m.y, m.z, n.x, n.y, n.z]``. Slot index matches ``face2edge``:
// slot 0 = edge (c0,c1), slot 1 = (c1,c2), slot 2 = (c2,c0).

__global__ void compute_face_pn_data_kernel(
    int             F,
    int             C,
    const int3*     faces,
    const int3*     face2edge,
    const float3*   vertices,
    const float*    corner_attrs,        // (F, 3, C); first 3 chans = normals
    const int*      edge_split,
    float*          face_pn_data         // (F, 3, 6)
) {
    int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= F) return;
    int3 f = faces[fi];
    int3 e = face2edge[fi];

    auto load_normal = [&] (int corner) {
        const float* p = corner_attrs + ((size_t)fi * 3 + corner) * C;
        float3 n = make_float3(p[0], p[1], p[2]);
        float l2 = n.x * n.x + n.y * n.y + n.z * n.z;
        if (l2 > 1e-24f) {
            float inv = rsqrtf(l2);
            n.x *= inv; n.y *= inv; n.z *= inv;
        }
        return n;
    };
    float3 N0 = load_normal(0);
    float3 N1 = load_normal(1);
    float3 N2 = load_normal(2);

    float3 P0 = vertices[f.x];
    float3 P1 = vertices[f.y];
    float3 P2 = vertices[f.z];

    auto write_slot = [&] (int slot, int eid,
                           float3 Pi, float3 Pj, float3 Ni, float3 Nj) {
        if (!edge_split[eid]) return;
        float3 d = make_float3(Pj.x - Pi.x, Pj.y - Pi.y, Pj.z - Pi.z);
        float diNi = d.x * Ni.x + d.y * Ni.y + d.z * Ni.z;
        float diNj = d.x * Nj.x + d.y * Nj.y + d.z * Nj.z;
        float3 pi = make_float3(d.x - diNi * Ni.x,
                                d.y - diNi * Ni.y,
                                d.z - diNi * Ni.z);
        float3 pj = make_float3(d.x - diNj * Nj.x,
                                d.y - diNj * Nj.y,
                                d.z - diNj * Nj.z);
        // m_f = 0.5(Pi+Pj) + (1/8)(pi - pj)
        float mx = 0.5f * (Pi.x + Pj.x) + 0.125f * (pi.x - pj.x);
        float my = 0.5f * (Pi.y + Pj.y) + 0.125f * (pi.y - pj.y);
        float mz = 0.5f * (Pi.z + Pj.z) + 0.125f * (pi.z - pj.z);
        // Linear-interpolated normal at t=0.5, renormalised.
        float nx = Ni.x + Nj.x;
        float ny = Ni.y + Nj.y;
        float nz = Ni.z + Nj.z;
        float l2 = nx * nx + ny * ny + nz * nz;
        if (l2 > 1e-24f) {
            float inv = rsqrtf(l2);
            nx *= inv; ny *= inv; nz *= inv;
        }
        float* dst = face_pn_data + ((size_t)fi * 3 + slot) * 6;
        dst[0] = mx; dst[1] = my; dst[2] = mz;
        dst[3] = nx; dst[4] = ny; dst[5] = nz;
    };
    write_slot(0, e.x, P0, P1, N0, N1);
    write_slot(1, e.y, P1, P2, N1, N2);
    write_slot(2, e.z, P2, P0, N2, N0);
}


// ---------- Kernel 2-PN-b: resolve per-edge midpoint with seam fix -------
//
// For each split edge, walk its incident faces via
// ``edge2face_offset[e]:edge2face_offset[e+1]``. Then:
//   - cnt == 1 (boundary): use that face's m_f.
//   - cnt == 2 (interior / seam): closed-form least-squares intersection
//     of the two tangent planes ``(m_A, n_A)`` and ``(m_B, n_B)`` closest
//     to the midpoint ``0.5 (m_A + m_B)``. Falls back to the midpoint
//     when the planes are near-parallel or when the solution lies far
//     outside the seam (mirrors ``_seam_fix`` in pn_subdivide.py).
//     Soft edges produce identical ``m_f`` and ``n_f`` on both sides, so
//     ``det == 0`` triggers the fallback, which simply returns the
//     (already equal) midpoint -- behaviourally identical to no seam fix.
//   - cnt >= 3 (non-manifold): arithmetic mean of all ``m_f``.

__global__ void resolve_pn_midpoint_kernel(
    int             E,
    const int*      edge_split,
    const int*      edge_mid_offset,
    const int*      edge2face,
    const int*      edge2face_offset,
    const int3*     face2edge,
    const float*    face_pn_data,        // (F, 3, 6)
    int             Nv_old,
    float3*         vertices_out
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (!edge_split[e]) return;
    int base = edge2face_offset[e];
    int cnt  = edge2face_offset[e + 1] - base;

    auto lookup = [&] (int k, float3& m, float3& n) {
        int fi = edge2face[base + k];
        int3 fe = face2edge[fi];
        int slot = (fe.x == e) ? 0 : (fe.y == e) ? 1 : 2;
        const float* p = face_pn_data + ((size_t)fi * 3 + slot) * 6;
        m = make_float3(p[0], p[1], p[2]);
        n = make_float3(p[3], p[4], p[5]);
    };

    float3 M;
    if (cnt == 1) {
        float3 m, n;
        lookup(0, m, n);
        M = m;
    } else if (cnt == 2) {
        float3 mA, nA, mB, nB;
        lookup(0, mA, nA);
        lookup(1, mB, nB);
        float3 Pbar = make_float3(0.5f * (mA.x + mB.x),
                                  0.5f * (mA.y + mB.y),
                                  0.5f * (mA.z + mB.z));
        // Build 2x2 normal-equations matrix M_n M_n^T, with M_n = [nA; nB].
        float a11 = nA.x * nA.x + nA.y * nA.y + nA.z * nA.z;  // ~1
        float a22 = nB.x * nB.x + nB.y * nB.y + nB.z * nB.z;  // ~1
        float a12 = nA.x * nB.x + nA.y * nB.y + nA.z * nB.z;
        float det = a11 * a22 - a12 * a12;  // = sin^2(angle) when unit
        const float eps_par = 1e-3f;
        bool near_par = fabsf(det) < eps_par;
        float bA = nA.x * (mA.x - Pbar.x)
                 + nA.y * (mA.y - Pbar.y)
                 + nA.z * (mA.z - Pbar.z);
        float bB = nB.x * (mB.x - Pbar.x)
                 + nB.y * (mB.y - Pbar.y)
                 + nB.z * (mB.z - Pbar.z);
        float det_safe = near_par ? eps_par : det;
        float invD = 1.0f / det_safe;
        float inv11 =  a22 * invD;
        float inv22 =  a11 * invD;
        float inv12 = -a12 * invD;
        float lamA = inv11 * bA + inv12 * bB;
        float lamB = inv12 * bA + inv22 * bB;
        float3 x = make_float3(Pbar.x + lamA * nA.x + lamB * nB.x,
                               Pbar.y + lamA * nA.y + lamB * nB.y,
                               Pbar.z + lamA * nA.z + lamB * nB.z);
        // Stability clamp: reject solutions that wander too far from the
        // seam (in units of |m_A - m_B|).
        float sx = mA.x - mB.x, sy = mA.y - mB.y, sz = mA.z - mB.z;
        float sep = sqrtf(sx * sx + sy * sy + sz * sz);
        const float clamp_factor = 5.0f;
        float max_off = clamp_factor * fmaxf(sep, 1e-6f);
        float ox = x.x - Pbar.x, oy = x.y - Pbar.y, oz = x.z - Pbar.z;
        float off = sqrtf(ox * ox + oy * oy + oz * oz);
        bool too_far = off > max_off;
        bool fallback = near_par || too_far;
        M = fallback ? Pbar : x;
    } else {
        // Non-manifold: arithmetic mean of all m_f.
        float3 acc = make_float3(0.f, 0.f, 0.f);
        for (int k = 0; k < cnt; ++k) {
            float3 m, n;
            lookup(k, m, n);
            acc.x += m.x; acc.y += m.y; acc.z += m.z;
        }
        float inv = 1.0f / (float)cnt;
        M = make_float3(acc.x * inv, acc.y * inv, acc.z * inv);
    }
    vertices_out[Nv_old + edge_mid_offset[e]] = M;
}


// ---------- Kernel 2b: write midpoint vertex attributes ------------------

__global__ void write_midpoint_vertex_attrs_kernel(
    int E,
    const uint64_t* edges,
    const int*      edge_split,
    const int*      edge_mid_offset,
    int             Nv_old,
    int             Cv,
    float*          vertex_attrs_out     // (Nv_old + Nadd, Cv)
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E) return;
    if (!edge_split[e]) return;
    uint64_t pk = edges[e];
    int v0 = int(pk >> 32);
    int v1 = int(pk & 0xFFFFFFFFu);
    int row = Nv_old + edge_mid_offset[e];
    const float* a = vertex_attrs_out + (size_t)v0 * Cv;
    const float* b = vertex_attrs_out + (size_t)v1 * Cv;
    float* dst = vertex_attrs_out + (size_t)row * Cv;
    for (int c = 0; c < Cv; ++c) {
        dst[c] = 0.5f * (a[c] + b[c]);
    }
}


// ---------- Kernel 3: per-face pattern + sub-tri count -------------------

__global__ void compute_face_pattern_kernel(
    int F,
    const int3* face2edge,
    const int*  edge_split,
    int*        face_pattern,            // (F,) 0..7
    int*        face_out_count           // (F,) 1..4
) {
    int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= F) return;
    int3 e = face2edge[fi];
    int b0 = edge_split[e.x] & 1;
    int b1 = edge_split[e.y] & 1;
    int b2 = edge_split[e.z] & 1;
    int bits = b0 | (b1 << 1) | (b2 << 2);
    face_pattern[fi] = bits;
    face_out_count[fi] = LUT_NSUB[bits];
}


// ---------- Kernel 4: write sub-tris and corner attrs --------------------

template <bool HAS_ATTRS>
__global__ void emit_subfaces_kernel(
    int F,
    int Nv_old,
    int C,
    const int3*     faces_in,
    const int3*     face2edge,
    const int*      edge_split,
    const int*      edge_mid_offset,
    const float3*   vertices,            // already includes new midpoints
    const float*    corner_attrs_in,     // (F, 3, C)
    const int*      face_pattern,
    const int*      face_out_offset,     // exclusive scan of face_out_count
    int3*           faces_out,
    float*          corner_attrs_out     // (F_new, 3, C)
) {
    int fi = blockIdx.x * blockDim.x + threadIdx.x;
    if (fi >= F) return;
    int bits = face_pattern[fi];
    int out  = face_out_offset[fi];

    int3 f   = faces_in[fi];
    int3 e   = face2edge[fi];

    // Resolve midpoint global ids (only used if the corresponding bit is set;
    // -1 otherwise).
    int m01 = (bits & 1) ? Nv_old + edge_mid_offset[e.x] : -1;
    int m12 = (bits & 2) ? Nv_old + edge_mid_offset[e.y] : -1;
    int m20 = (bits & 4) ? Nv_old + edge_mid_offset[e.z] : -1;

    int verts[6] = { f.x, f.y, f.z, m01, m12, m20 };

    // Select LUT
    const int* lut = nullptr;
    int nsub = LUT_NSUB[bits];

    switch (bits) {
        case 0: lut = LUT_0; break;
        case 1: lut = LUT_1; break;
        case 2: lut = LUT_2; break;
        case 4: lut = LUT_4; break;
        case 7: lut = LUT_7; break;
        case 3: {
            // diag-a along (c0, m12)  -- length |c0 - m12|
            // diag-b along (m01, c2)
            float3 c0  = vertices[f.x];
            float3 c2  = vertices[f.z];
            float3 M01 = vertices[m01];
            float3 M12 = vertices[m12];
            float da = (c0.x-M12.x)*(c0.x-M12.x) + (c0.y-M12.y)*(c0.y-M12.y) + (c0.z-M12.z)*(c0.z-M12.z);
            float db = (M01.x-c2.x)*(M01.x-c2.x) + (M01.y-c2.y)*(M01.y-c2.y) + (M01.z-c2.z)*(M01.z-c2.z);
            lut = (da <= db) ? LUT_3a : LUT_3b;
            break;
        }
        case 5: {
            // diag-a along (m01, c2)
            // diag-b along (c1, m20)
            float3 c1  = vertices[f.y];
            float3 c2  = vertices[f.z];
            float3 M01 = vertices[m01];
            float3 M20 = vertices[m20];
            float da = (M01.x-c2.x)*(M01.x-c2.x) + (M01.y-c2.y)*(M01.y-c2.y) + (M01.z-c2.z)*(M01.z-c2.z);
            float db = (c1.x-M20.x)*(c1.x-M20.x) + (c1.y-M20.y)*(c1.y-M20.y) + (c1.z-M20.z)*(c1.z-M20.z);
            lut = (da <= db) ? LUT_5a : LUT_5b;
            break;
        }
        case 6: {
            // diag-a along (c0, m12)
            // diag-b along (c1, m20)
            float3 c0  = vertices[f.x];
            float3 c1  = vertices[f.y];
            float3 M12 = vertices[m12];
            float3 M20 = vertices[m20];
            float da = (c0.x-M12.x)*(c0.x-M12.x) + (c0.y-M12.y)*(c0.y-M12.y) + (c0.z-M12.z)*(c0.z-M12.z);
            float db = (c1.x-M20.x)*(c1.x-M20.x) + (c1.y-M20.y)*(c1.y-M20.y) + (c1.z-M20.z)*(c1.z-M20.z);
            lut = (da <= db) ? LUT_6a : LUT_6b;
            break;
        }
    }

    // Emit sub-tris (and interpolate attrs)
    for (int k = 0; k < nsub; ++k) {
        int d0 = lut[k * 3 + 0];
        int d1 = lut[k * 3 + 1];
        int d2 = lut[k * 3 + 2];
        faces_out[out + k] = make_int3(verts[d0], verts[d1], verts[d2]);

        if (HAS_ATTRS) {
            int desc[3] = { d0, d1, d2 };
            for (int s = 0; s < 3; ++s) {
                int d = desc[s];
                float* dst = corner_attrs_out + ((size_t)(out + k) * 3 + s) * C;
                if (d < 3) {
                    // original corner: direct copy
                    const float* src = corner_attrs_in + ((size_t)fi * 3 + d) * C;
                    for (int c = 0; c < C; ++c) dst[c] = src[c];
                } else {
                    // midpoint: average of its two adjacent face-corners
                    int A = (d == 3) ? 0 : (d == 4) ? 1 : 2;
                    int B = (d == 3) ? 1 : (d == 4) ? 2 : 0;
                    const float* sa = corner_attrs_in + ((size_t)fi * 3 + A) * C;
                    const float* sb = corner_attrs_in + ((size_t)fi * 3 + B) * C;
                    for (int c = 0; c < C; ++c) dst[c] = 0.5f * (sa[c] + sb[c]);
                }
            }
        }
    }
}


// ===========================================================================
// CuMesh::adaptive_subdivide
// ===========================================================================

std::tuple<int64_t, int64_t> CuMesh::adaptive_subdivide(
    float edge_thresh,
    bool pn_triangle
) {
    CUMESH_REQUIRE_CUDA();
    TORCH_CHECK(edge_thresh > 0.f, "edge_thresh must be > 0");

    // Need edges + face2edge
    if (this->edges.is_empty() || this->edge2face_cnt.is_empty()) {
        this->get_edges();
    }
    if (this->face2edge.is_empty()) {
        this->get_edge_face_adjacency();
    }

    cudaStream_t stream = current_stream();
    int F  = this->num_faces();
    int E  = this->num_edges();
    int Nv = this->num_vertices();
    int C  = this->attr_channels;
    bool has_attrs = (!this->corner_attrs.is_empty() && C > 0);
    if (has_attrs) {
        TORCH_CHECK((int64_t)this->corner_attrs.size == (int64_t)F * 3 * C,
                    "corner_attrs size out of sync with num_faces; "
                    "did you forget to call set_corner_attrs() after "
                    "init()?");
    }
    int Cv = this->vertex_attr_channels;
    bool has_vattrs = (!this->vertex_attrs.is_empty() && Cv > 0);
    if (has_vattrs) {
        TORCH_CHECK((int64_t)this->vertex_attrs.size == (int64_t)Nv * Cv,
                    "vertex_attrs size out of sync with num_vertices; "
                    "did you forget to call set_vertex_attrs() after "
                    "init()?");
    }

    if (pn_triangle) {
        TORCH_CHECK(has_attrs && C >= 3,
                    "adaptive_subdivide(pn_triangle=true) requires "
                    "corner_attrs to be set with at least 3 channels "
                    "(the leading 3 channels are read as corner normals).");
    }

    // ---- 1. mark long edges ----------------------------------------------
    Buffer<int> edge_split;
    edge_split.resize(E);
    {
        int grid = (E + BLOCK_SIZE - 1) / BLOCK_SIZE;
        mark_long_edges_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
            E, this->edges.ptr, this->vertices.ptr,
            edge_thresh * edge_thresh, edge_split.ptr);
        CUDA_CHECK(cudaGetLastError());
    }

    // ---- 2. scan to get midpoint slot offsets ----------------------------
    Buffer<int> edge_mid_off;
    edge_mid_off.resize(E + 1);
    CUDA_CHECK(cudaMemsetAsync(edge_mid_off.ptr, 0, sizeof(int), stream));
    {
        size_t temp_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            nullptr, temp_bytes, edge_split.ptr, edge_mid_off.ptr + 1,
            E, stream));
        this->cub_temp_storage.resize(temp_bytes);
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            this->cub_temp_storage.ptr, temp_bytes,
            edge_split.ptr, edge_mid_off.ptr + 1,
            E, stream));
    }
    int Nadd_v = 0;
    CUDA_CHECK(cudaMemcpyAsync(&Nadd_v, edge_mid_off.ptr + E, sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Early exit: nothing to split.
    if (Nadd_v == 0) {
        edge_split.free();
        edge_mid_off.free();
        return std::make_tuple((int64_t)0, (int64_t)0);
    }

    // ---- 3. extend vertices buffer, write midpoint positions -------------
    this->vertices.extend(Nadd_v);
    Buffer<float> face_pn_data;
    if (pn_triangle) {
        // Per-face PN edge data (F, 3, 6) = [m.xyz, n.xyz] for each of
        // the 3 face-edges (slot indices matching face2edge).
        face_pn_data.resize((size_t)F * 3 * 6);
        int grid_f = (F + BLOCK_SIZE - 1) / BLOCK_SIZE;
        compute_face_pn_data_kernel<<<grid_f, BLOCK_SIZE, 0, stream>>>(
            F, C,
            this->faces.ptr, this->face2edge.ptr,
            this->vertices.ptr, this->corner_attrs.ptr,
            edge_split.ptr, face_pn_data.ptr);
        CUDA_CHECK(cudaGetLastError());
        // Resolve per-edge midpoint with seam fix.
        int grid_e = (E + BLOCK_SIZE - 1) / BLOCK_SIZE;
        resolve_pn_midpoint_kernel<<<grid_e, BLOCK_SIZE, 0, stream>>>(
            E, edge_split.ptr, edge_mid_off.ptr,
            this->edge2face.ptr, this->edge2face_offset.ptr,
            this->face2edge.ptr, face_pn_data.ptr,
            Nv, this->vertices.ptr);
        CUDA_CHECK(cudaGetLastError());
    } else {
        int grid = (E + BLOCK_SIZE - 1) / BLOCK_SIZE;
        write_midpoint_positions_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
            E, this->edges.ptr, edge_split.ptr, edge_mid_off.ptr,
            Nv, this->vertices.ptr);
        CUDA_CHECK(cudaGetLastError());
    }

    // ---- 3b. extend vertex_attrs and write midpoint rows -----------------
    if (has_vattrs) {
        this->vertex_attrs.extend((size_t)Nadd_v * Cv);
        int grid = (E + BLOCK_SIZE - 1) / BLOCK_SIZE;
        write_midpoint_vertex_attrs_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
            E, this->edges.ptr, edge_split.ptr, edge_mid_off.ptr,
            Nv, Cv, this->vertex_attrs.ptr);
        CUDA_CHECK(cudaGetLastError());
    }

    // ---- 4. per-face pattern + sub-tri counts ----------------------------
    Buffer<int> face_pattern;
    Buffer<int> face_out_count;
    Buffer<int> face_out_off;
    face_pattern.resize(F);
    face_out_count.resize(F);
    face_out_off.resize(F + 1);
    CUDA_CHECK(cudaMemsetAsync(face_out_off.ptr, 0, sizeof(int), stream));
    {
        int grid = (F + BLOCK_SIZE - 1) / BLOCK_SIZE;
        compute_face_pattern_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
            F, this->face2edge.ptr, edge_split.ptr,
            face_pattern.ptr, face_out_count.ptr);
        CUDA_CHECK(cudaGetLastError());
    }

    // ---- 5. scan of out counts -------------------------------------------
    {
        size_t temp_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            nullptr, temp_bytes, face_out_count.ptr, face_out_off.ptr + 1,
            F, stream));
        this->cub_temp_storage.resize(temp_bytes);
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            this->cub_temp_storage.ptr, temp_bytes,
            face_out_count.ptr, face_out_off.ptr + 1,
            F, stream));
    }
    int F_new = 0;
    CUDA_CHECK(cudaMemcpyAsync(&F_new, face_out_off.ptr + F, sizeof(int),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // ---- 6. allocate new faces / corner_attrs and emit -------------------
    Buffer<int3> new_faces;
    new_faces.resize(F_new);
    Buffer<float> new_attrs;
    if (has_attrs) {
        new_attrs.resize((size_t)F_new * 3 * C);
    }

    {
        int grid = (F + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (has_attrs) {
            emit_subfaces_kernel<true><<<grid, BLOCK_SIZE, 0, stream>>>(
                F, Nv, C,
                this->faces.ptr, this->face2edge.ptr,
                edge_split.ptr, edge_mid_off.ptr,
                this->vertices.ptr,
                this->corner_attrs.ptr,
                face_pattern.ptr, face_out_off.ptr,
                new_faces.ptr,
                new_attrs.ptr);
        } else {
            emit_subfaces_kernel<false><<<grid, BLOCK_SIZE, 0, stream>>>(
                F, Nv, C,
                this->faces.ptr, this->face2edge.ptr,
                edge_split.ptr, edge_mid_off.ptr,
                this->vertices.ptr,
                nullptr,
                face_pattern.ptr, face_out_off.ptr,
                new_faces.ptr,
                nullptr);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // ---- 7. swap into mesh, free temps -----------------------------------
    int64_t F_added = (int64_t)F_new - (int64_t)F;
    swap_buffers(this->faces, new_faces);
    if (has_attrs) {
        swap_buffers(this->corner_attrs, new_attrs);
    }
    new_faces.free();
    new_attrs.free();
    edge_split.free();
    edge_mid_off.free();
    face_pattern.free();
    face_out_count.free();
    face_out_off.free();
    face_pn_data.free();

    // Subdivision invalidates all cached topology (edges, vert2face, etc.)
    // but we keep corner_attrs which is the updated one.
    this->clear_cache();

    return std::make_tuple((int64_t)Nadd_v, F_added);
}


} // namespace cumesh
