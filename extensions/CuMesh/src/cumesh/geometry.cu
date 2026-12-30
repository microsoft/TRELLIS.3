#include "cumesh.h"
#include "../dtypes.cuh"
#include "../shared.h"
#include <cub/cub.cuh>


namespace cumesh {


static __global__ void compute_face_areas_kernel(
    const float3* vertices,
    const int3* faces,
    const size_t F,
    float* face_areas
) {
    const int fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= F) return;
    int3 face = faces[fid];
    Vec3f v0 = Vec3f(vertices[face.x]);
    Vec3f v1 = Vec3f(vertices[face.y]);
    Vec3f v2 = Vec3f(vertices[face.z]);
    face_areas[fid] = 0.5 * (v1 - v0).cross(v2 - v0).norm();
}


void CuMesh::compute_face_areas() {
    CUMESH_REQUIRE_CUDA();
    cudaStream_t stream = current_stream();
    size_t F = this->faces.size;
    this->face_areas.resize(F);
    compute_face_areas_kernel<<<(F + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        this->vertices.ptr,
        this->faces.ptr,
        F,
        this->face_areas.ptr
    );
    CUDA_CHECK(cudaGetLastError());
}


static __global__ void compute_face_normals_kernel(
    const float3* vertices,
    const int3* faces,
    const size_t F,
    float3* face_normals
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= F) return;

    int3 face = faces[tid];
    Vec3f v0 = Vec3f(vertices[face.x]);
    Vec3f v1 = Vec3f(vertices[face.y]);
    Vec3f v2 = Vec3f(vertices[face.z]);

    Vec3f normal = (v1 - v0).cross(v2 - v0);
    normal.normalize();
    face_normals[tid] = make_float3(normal.x, normal.y, normal.z);
}


void CuMesh::compute_face_normals() {
    CUMESH_REQUIRE_CUDA();
    cudaStream_t stream = current_stream();
    size_t F = this->faces.size;
    this->face_normals.resize(F);
    compute_face_normals_kernel<<<(F + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        this->vertices.ptr,
        this->faces.ptr,
        F,
        this->face_normals.ptr
    );
    CUDA_CHECK(cudaGetLastError());
}


static __global__ void compute_vertex_normals_kernel(
    const float3* vertices,
    const int3* faces,
    const int* vert2face,
    const int* vert2face_offset,
    const size_t V,
    float3* vertex_normals
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= V) return;

    int v = tid;
    int start = vert2face_offset[v];
    int end   = vert2face_offset[v + 1];

    Vec3f normal(0.0f, 0.0f, 0.0f);
    Vec3f first_unit_normal(0.0f, 0.0f, 0.0f);
    Vec3f Pv = Vec3f(vertices[v]);

    // Angle-weighted (Bærentzen-Aanæs pseudonormal / Max 1999):
    //   N_v = sum_{f incident to v} theta_{f,v} * unit_face_normal(f)
    // where theta_{f,v} is the interior angle at v in face f.
    // Sign-correctness for SDF on watertight meshes follows from
    // (theta_{f,v} == solid-angle of f's spherical wedge at v).
    for (int i = start; i < end; i++) {
        int fid = vert2face[i];
        int3 face = faces[fid];

        // Pick (va, vb) so that (v, va, vb) preserves the face's CCW
        // winding -> cross(ea, eb) points along the face's outward normal.
        int va, vb;
        if (face.x == v) {
            va = face.y; vb = face.z;
        } else if (face.y == v) {
            va = face.z; vb = face.x;
        } else {
            va = face.x; vb = face.y;
        }

        Vec3f Pa = Vec3f(vertices[va]);
        Vec3f Pb = Vec3f(vertices[vb]);
        Vec3f ea = Pa - Pv;
        Vec3f eb = Pb - Pv;

        Vec3f raw = ea.cross(eb);          // ||raw|| = 2 * area, |a||b| sin(theta)
        float cross_norm = raw.norm();
        float dot_ab = ea.x * eb.x + ea.y * eb.y + ea.z * eb.z; // |a||b| cos(theta)
        // Robust corner angle in [0, pi]; avoids acosf/clamp issues.
        float theta = atan2f(cross_norm, dot_ab);

        float inv = (cross_norm > 1e-20f) ? (1.0f / cross_norm) : 0.0f;
        Vec3f unit_n = raw * inv;

        normal += unit_n * theta;
        if (i == start) first_unit_normal = unit_n;
    }

    normal.normalize();
    if (isnan(normal.x)) {
        normal = first_unit_normal;
    }
    vertex_normals[v] = make_float3(normal.x, normal.y, normal.z);
}


void CuMesh::compute_vertex_normals() {
    CUMESH_REQUIRE_CUDA();
    if (this->vert2face.is_empty() || this->vert2face_offset.is_empty()) {
        this->get_vertex_face_adjacency();
    }

    cudaStream_t stream = current_stream();
    size_t V = this->vertices.size;
    this->vertex_normals.resize(V);
    compute_vertex_normals_kernel<<<(V + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        this->vertices.ptr,
        this->faces.ptr,
        this->vert2face.ptr,
        this->vert2face_offset.ptr,
        V,
        this->vertex_normals.ptr
    );
    CUDA_CHECK(cudaGetLastError());
}


static __global__ void compute_edge_normals_kernel(
    const float3* face_normals,
    const int* edge2face,
    const int* edge2face_offset,
    const size_t E,
    float3* edge_normals
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= E) return;

    int e = tid;
    int start = edge2face_offset[e];
    int end   = edge2face_offset[e + 1];

    // Bærentzen-Aanæs edge pseudonormal:
    //   N_e = sum_{f incident to e} unit_face_normal(f)
    // (equivalent to n1 + n2 on a manifold edge; normalising afterwards
    // preserves the sign of dot((q-p), N_e), so it does not affect SDF
    // sign correctness on watertight meshes.)
    Vec3f normal(0.0f, 0.0f, 0.0f);
    Vec3f first_face_normal(0.0f, 0.0f, 0.0f);
    for (int i = start; i < end; i++) {
        int fid = edge2face[i];
        Vec3f fn = Vec3f(face_normals[fid]);
        normal += fn;
        if (i == start) first_face_normal = fn;
    }

    normal.normalize();
    if (isnan(normal.x)) {
        normal = first_face_normal;
    }
    edge_normals[e] = make_float3(normal.x, normal.y, normal.z);
}


void CuMesh::compute_edge_normals() {
    CUMESH_REQUIRE_CUDA();
    if (this->face_normals.is_empty()) {
        this->compute_face_normals();
    }
    if (this->edge2face.is_empty() || this->edge2face_offset.is_empty()) {
        this->get_edge_face_adjacency();
    }

    cudaStream_t stream = current_stream();
    size_t E = this->edges.size;
    this->edge_normals.resize(E);
    compute_edge_normals_kernel<<<(E + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        this->face_normals.ptr,
        this->edge2face.ptr,
        this->edge2face_offset.ptr,
        E,
        this->edge_normals.ptr
    );
    CUDA_CHECK(cudaGetLastError());
}


} // namespace cumesh