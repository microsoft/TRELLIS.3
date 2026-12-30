#include "cumesh.h"
#include "../shared.h"


namespace cumesh {


// ---------------------------------------------------------------------------
// set_corner_attrs / read_corner_attrs
// ---------------------------------------------------------------------------

void CuMesh::set_corner_attrs(const torch::Tensor& attrs) {
    TORCH_CHECK(attrs.dim() == 3, "corner_attrs must be (F, 3, C)");
    TORCH_CHECK(attrs.size(0) == (int64_t)this->faces.size,
                "corner_attrs F=", attrs.size(0),
                " does not match num_faces=", this->faces.size);
    TORCH_CHECK(attrs.size(1) == 3, "corner_attrs second dim must be 3");
    TORCH_CHECK(attrs.dtype() == torch::kFloat32, "corner_attrs must be float32");
    TORCH_CHECK(attrs.device() == this->device(),
                "corner_attrs must share the mesh device");
    TORCH_CHECK(attrs.is_contiguous(), "corner_attrs must be contiguous");

    int C = (int)attrs.size(2);
    this->attr_channels = C;
    size_t total = (size_t)this->faces.size * 3 * (size_t)C;
    if (!this->corner_attrs.storage_tensor().defined()
        || this->corner_attrs.device() != attrs.device()) {
        this->corner_attrs.free();
        this->corner_attrs.init(total, attrs.device());
        this->corner_attrs.size = total;
    } else {
        this->corner_attrs.resize(total);
    }
    this->corner_attrs.as_tensor(
        torch::kFloat32,
        {(int64_t)this->faces.size, 3, (int64_t)C}
    ).copy_(attrs);
}


torch::Tensor CuMesh::read_corner_attrs() {
    TORCH_CHECK(!this->corner_attrs.is_empty(),
                "corner_attrs is empty; call set_corner_attrs() first");
    return this->corner_attrs.as_tensor(
        torch::kFloat32,
        {(int64_t)this->faces.size, 3, (int64_t)this->attr_channels}
    ).clone();
}


// ---------------------------------------------------------------------------
// set_vertex_attrs / read_vertex_attrs
// ---------------------------------------------------------------------------

void CuMesh::set_vertex_attrs(const torch::Tensor& attrs) {
    CUMESH_REQUIRE_CUDA();
    TORCH_CHECK(attrs.dim() == 2, "vertex_attrs must be (V, Cv)");
    TORCH_CHECK(attrs.size(0) == (int64_t)this->vertices.size,
                "vertex_attrs V=", attrs.size(0),
                " does not match num_vertices=", this->vertices.size);
    TORCH_CHECK(attrs.dtype() == torch::kFloat32,
                "vertex_attrs must be float32");
    TORCH_CHECK(attrs.is_cuda(), "vertex_attrs must be on CUDA");
    TORCH_CHECK(attrs.is_contiguous(), "vertex_attrs must be contiguous");

    int Cv = (int)attrs.size(1);
    this->vertex_attr_channels = Cv;
    size_t total = (size_t)this->vertices.size * (size_t)Cv;
    this->vertex_attrs.resize(total);
    CUDA_CHECK(cudaMemcpyAsync(
        this->vertex_attrs.ptr,
        attrs.data_ptr<float>(),
        total * sizeof(float),
        cudaMemcpyDeviceToDevice,
        current_stream()
    ));
}


torch::Tensor CuMesh::read_vertex_attrs() {
    CUMESH_REQUIRE_CUDA();
    TORCH_CHECK(!this->vertex_attrs.is_empty(),
                "vertex_attrs is empty; call set_vertex_attrs() first");
    auto options = torch::dtype(torch::kFloat32).device(torch::kCUDA);
    auto out = torch::empty(
        {(int64_t)this->vertices.size,
         (int64_t)this->vertex_attr_channels},
        options
    );
    CUDA_CHECK(cudaMemcpyAsync(
        out.data_ptr<float>(),
        this->vertex_attrs.ptr,
        this->vertex_attrs.size * sizeof(float),
        cudaMemcpyDeviceToDevice,
        current_stream()
    ));
    return out;
}


// ---------------------------------------------------------------------------
// compute_vertex_metric
//
// Single pass over each vertex's incident faces. Returns four per-vertex
// channels:
//   1. shape (V, 3, 3) SPD ``M_v`` with ``lambda_max == 1``. Built as
//      ``Sum_c w_shape * n n^T`` then normalised by its largest eigenvalue.
//      ``w_shape`` is the interior corner angle when ``weight_by_angle``,
//      otherwise 1.
//   2. star_area (V,) Sum of incident face areas.
//   3. min_face_area (V,) Min of incident face areas.
//   4. min_edge_length (V,) Min over edges incident to v (i.e. the two
//      "fan" edges (v, va) and (v, vb) of each incident face; the edge
//      opposite to v is excluded).
// ---------------------------------------------------------------------------

// Largest eigenvalue of a 3x3 SPD matrix stored as 6 unique entries
// (m00, m01, m02, m11, m12, m22). Uses the analytic Cardano-style formula
// (see e.g. Smith 1961, Deledalle et al. 2017).
__device__ inline float max_eig_3x3_sym(float a, float b, float c,
                                        float d, float e, float f) {
    float p1 = b * b + c * c + e * e;
    if (p1 < 1e-20f) {
        return fmaxf(a, fmaxf(d, f));
    }
    float q  = (a + d + f) * (1.0f / 3.0f);
    float p2 = (a - q) * (a - q) + (d - q) * (d - q) + (f - q) * (f - q)
             + 2.0f * p1;
    float p  = sqrtf(p2 * (1.0f / 6.0f));
    float inv_p = 1.0f / fmaxf(p, 1e-20f);
    float ba = (a - q) * inv_p;
    float bd = (d - q) * inv_p;
    float bf = (f - q) * inv_p;
    float bb = b * inv_p;
    float bc = c * inv_p;
    float be = e * inv_p;
    float detB = ba * (bd * bf - be * be)
               - bb * (bb * bf - be * bc)
               + bc * (bb * be - bd * bc);
    float r = 0.5f * detB;
    r = fminf(1.0f, fmaxf(-1.0f, r));
    float phi = acosf(r) * (1.0f / 3.0f);
    return q + 2.0f * p * cosf(phi);
}

__global__ void compute_vertex_metric_kernel(
    int Nv,
    const int3*   faces,
    const float3* vertices,
    const float*  corner_attrs,      // (F, 3, C) flattened
    int C,
    const int*    vert2face,
    const int*    vert2face_offset,
    bool          weight_by_angle,
    float*        M_out,             // (Nv, 9)   shape
    float*        star_area_out,     // (Nv,)
    float*        min_face_area_out, // (Nv,)
    float*        min_edge_len_out   // (Nv,)
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= Nv) return;

    int beg = vert2face_offset[v];
    int end = vert2face_offset[v + 1];

    float m00 = 0.f, m01 = 0.f, m02 = 0.f;
    float m11 = 0.f, m12 = 0.f, m22 = 0.f;
    float area_sum = 0.f;
    float area_min = INFINITY;
    float edge_min = INFINITY;

    float3 Pv = vertices[v];

    for (int i = beg; i < end; ++i) {
        int fi = vert2face[i];
        int3 f = faces[fi];
        int ci = (f.x == v) ? 0 : ((f.y == v) ? 1 : 2);
        int va = (ci == 0) ? f.y : ((ci == 1) ? f.z : f.x);
        int vb = (ci == 0) ? f.z : ((ci == 1) ? f.x : f.y);

        const float* base = corner_attrs + ((size_t)fi * 3 + ci) * C;
        float nx = base[0];
        float ny = base[1];
        float nz = base[2];
        float inv = rsqrtf(nx * nx + ny * ny + nz * nz + 1e-20f);
        nx *= inv; ny *= inv; nz *= inv;

        float3 Pa = vertices[va];
        float3 Pb = vertices[vb];
        float ax = Pa.x - Pv.x, ay = Pa.y - Pv.y, az = Pa.z - Pv.z;
        float bx = Pb.x - Pv.x, by = Pb.y - Pv.y, bz = Pb.z - Pv.z;

        // ---- shape accumulator -------------------------------------------
        float w_shape = 1.f;
        if (weight_by_angle) {
            float ra = rsqrtf(ax*ax + ay*ay + az*az + 1e-20f);
            float rb = rsqrtf(bx*bx + by*by + bz*bz + 1e-20f);
            float dot = (ax * bx + ay * by + az * bz) * ra * rb;
            dot = fminf(1.f, fmaxf(-1.f, dot));
            w_shape = acosf(dot);
        }
        m00 += w_shape * nx * nx; m01 += w_shape * nx * ny; m02 += w_shape * nx * nz;
        m11 += w_shape * ny * ny; m12 += w_shape * ny * nz;
        m22 += w_shape * nz * nz;

        // ---- area / min-area / min-edge-len ------------------------------
        float cx = ay * bz - az * by;
        float cy = az * bx - ax * bz;
        float cz = ax * by - ay * bx;
        float A  = 0.5f * sqrtf(cx * cx + cy * cy + cz * cz + 1e-20f);
        area_sum += A;
        if (A < area_min) area_min = A;

        float la = sqrtf(ax * ax + ay * ay + az * az + 1e-20f);
        float lb = sqrtf(bx * bx + by * by + bz * bz + 1e-20f);
        if (la < edge_min) edge_min = la;
        if (lb < edge_min) edge_min = lb;
    }

    // ---- normalise shape so max eigenvalue == 1 --------------------------
    float lambda_max = max_eig_3x3_sym(m00, m01, m02, m11, m12, m22);
    float s = (lambda_max > 1e-20f) ? (1.f / lambda_max) : 0.f;

    float* o = M_out + (size_t)v * 9;
    o[0] = m00 * s; o[1] = m01 * s; o[2] = m02 * s;
    o[3] = m01 * s; o[4] = m11 * s; o[5] = m12 * s;
    o[6] = m02 * s; o[7] = m12 * s; o[8] = m22 * s;

    bool has_face = (end > beg);
    star_area_out[v]     = area_sum;
    min_face_area_out[v] = has_face ? area_min : 0.f;
    min_edge_len_out[v]  = has_face ? edge_min : 0.f;
}


std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
CuMesh::compute_vertex_metric(bool weight_by_angle) {
    CUMESH_REQUIRE_CUDA();
    TORCH_CHECK(!this->corner_attrs.is_empty(),
                "corner_attrs is empty; call set_corner_attrs() first");
    TORCH_CHECK(this->attr_channels >= 3,
                "corner_attrs must have >= 3 channels (the leading 3 are "
                "treated as the corner normal)");

    if (this->vert2face.is_empty() || this->vert2face_offset.is_empty()) {
        this->get_vertex_face_adjacency();
    }

    int Nv = this->num_vertices();
    auto options = torch::dtype(torch::kFloat32).device(torch::kCUDA);
    auto shape           = torch::empty({(int64_t)Nv, 3, 3}, options);
    auto star_area       = torch::empty({(int64_t)Nv},       options);
    auto min_face_area   = torch::empty({(int64_t)Nv},       options);
    auto min_edge_length = torch::empty({(int64_t)Nv},       options);

    cudaStream_t stream = current_stream();
    int grid = (Nv + BLOCK_SIZE - 1) / BLOCK_SIZE;
    compute_vertex_metric_kernel<<<grid, BLOCK_SIZE, 0, stream>>>(
        Nv,
        this->faces.ptr,
        this->vertices.ptr,
        this->corner_attrs.ptr,
        this->attr_channels,
        this->vert2face.ptr,
        this->vert2face_offset.ptr,
        weight_by_angle,
        shape.data_ptr<float>(),
        star_area.data_ptr<float>(),
        min_face_area.data_ptr<float>(),
        min_edge_length.data_ptr<float>()
    );
    CUDA_CHECK(cudaGetLastError());
    return std::make_tuple(shape, star_area, min_face_area, min_edge_length);
}


} // namespace cumesh
