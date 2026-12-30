#include "cumesh.h"
#include "smoothing_cpu.h"
#include "../dtypes.cuh"
#include "../shared.h"

#include <cmath>
#include <cub/cub.cuh>


namespace cumesh {

namespace {

enum CotangentNormalization : int {
    COTANGENT_ROW = 0,
    COTANGENT_AREA = 1,
};


__device__ __forceinline__ float clamped_cotangent(
    const Vec3f& u,
    const Vec3f& v,
    float twice_area,
    float cotangent_limit
) {
    if (twice_area <= 1e-20f) return 0.0f;
    return fminf(fmaxf(u.dot(v) / twice_area, 0.0f), cotangent_limit);
}


static __global__ void cotangent_laplacian_kernel(
    const float3* vertices,
    const int3* faces,
    const int* vert2face,
    const int* vert2face_offset,
    const uint8_t* vert_is_boundary,
    int num_vertices,
    int normalization,
    bool preserve_boundary,
    float cotangent_limit,
    float3* laplacian
) {
    const int vertex_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_id >= num_vertices) return;

    if (preserve_boundary && vert_is_boundary[vertex_id]) {
        laplacian[vertex_id] = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }

    const Vec3f center(vertices[vertex_id]);
    Vec3f weighted_delta(0.0f, 0.0f, 0.0f);
    float weight_sum = 0.0f;
    float twice_area_sum = 0.0f;

    const int begin = vert2face_offset[vertex_id];
    const int end = vert2face_offset[vertex_id + 1];
    for (int adjacency_id = begin; adjacency_id < end; ++adjacency_id) {
        const int3 face = faces[vert2face[adjacency_id]];
        int neighbor_a;
        int neighbor_b;
        if (face.x == vertex_id) {
            neighbor_a = face.y;
            neighbor_b = face.z;
        } else if (face.y == vertex_id) {
            neighbor_a = face.z;
            neighbor_b = face.x;
        } else {
            neighbor_a = face.x;
            neighbor_b = face.y;
        }

        const Vec3f edge_a = Vec3f(vertices[neighbor_a]) - center;
        const Vec3f edge_b = Vec3f(vertices[neighbor_b]) - center;
        const float twice_area = edge_a.cross(edge_b).norm();
        if (twice_area <= 1e-20f) continue;

        // The weight on edge (center, a) is the cotangent at corner b,
        // and vice versa. Summing over incident faces produces the usual
        // cot(alpha) + cot(beta) interior-edge stencil.
        const float weight_a = clamped_cotangent(
            edge_a - edge_b, Vec3f(0.0f, 0.0f, 0.0f) - edge_b,
            twice_area, cotangent_limit);
        const float weight_b = clamped_cotangent(
            edge_b - edge_a, Vec3f(0.0f, 0.0f, 0.0f) - edge_a,
            twice_area, cotangent_limit);

        weighted_delta += edge_a * weight_a + edge_b * weight_b;
        weight_sum += weight_a + weight_b;
        twice_area_sum += twice_area;
    }

    float denominator = weight_sum;
    if (normalization == COTANGENT_AREA) {
        // A_i is one third of the incident triangle area sum, therefore
        // 2 A_i = sum_f(2 area_f) / 3.
        denominator = twice_area_sum / 3.0f;
    }
    if (denominator <= 1e-20f || !isfinite(denominator)) {
        laplacian[vertex_id] = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }

    const Vec3f delta = weighted_delta / denominator;
    laplacian[vertex_id] = make_float3(delta.x, delta.y, delta.z);
}


static __global__ void apply_cotangent_step_kernel(
    const float3* vertices,
    const int3* faces,
    const int* vert2face,
    const int* vert2face_offset,
    const uint8_t* vert_is_boundary,
    int num_vertices,
    bool preserve_boundary,
    float cotangent_limit,
    float step_size,
    float3* output_vertices
) {
    const int vertex_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_id >= num_vertices) return;

    const float3 original = vertices[vertex_id];
    if (preserve_boundary && vert_is_boundary[vertex_id]) {
        output_vertices[vertex_id] = original;
        return;
    }

    const Vec3f center(original);
    Vec3f weighted_delta(0.0f, 0.0f, 0.0f);
    float weight_sum = 0.0f;

    const int begin = vert2face_offset[vertex_id];
    const int end = vert2face_offset[vertex_id + 1];
    for (int adjacency_id = begin; adjacency_id < end; ++adjacency_id) {
        const int3 face = faces[vert2face[adjacency_id]];
        int neighbor_a;
        int neighbor_b;
        if (face.x == vertex_id) {
            neighbor_a = face.y;
            neighbor_b = face.z;
        } else if (face.y == vertex_id) {
            neighbor_a = face.z;
            neighbor_b = face.x;
        } else {
            neighbor_a = face.x;
            neighbor_b = face.y;
        }

        const Vec3f edge_a = Vec3f(vertices[neighbor_a]) - center;
        const Vec3f edge_b = Vec3f(vertices[neighbor_b]) - center;
        const float twice_area = edge_a.cross(edge_b).norm();
        if (twice_area <= 1e-20f) continue;

        const float weight_a = clamped_cotangent(
            edge_a - edge_b, Vec3f(0.0f, 0.0f, 0.0f) - edge_b,
            twice_area, cotangent_limit);
        const float weight_b = clamped_cotangent(
            edge_b - edge_a, Vec3f(0.0f, 0.0f, 0.0f) - edge_a,
            twice_area, cotangent_limit);
        weighted_delta += edge_a * weight_a + edge_b * weight_b;
        weight_sum += weight_a + weight_b;
    }

    Vec3f updated = center;
    if (weight_sum > 1e-20f && isfinite(weight_sum)) {
        updated += weighted_delta * (step_size / weight_sum);
    }
    output_vertices[vertex_id] = make_float3(updated.x, updated.y, updated.z);
}


static __global__ void compute_face_cotangents_kernel(
    const float3* vertices,
    const int3* faces,
    int num_faces,
    float cotangent_limit,
    float3* face_cotangents,
    float* face_twice_areas
) {
    const int face_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (face_id >= num_faces) return;

    const int3 face = faces[face_id];
    const Vec3f p0(vertices[face.x]);
    const Vec3f p1(vertices[face.y]);
    const Vec3f p2(vertices[face.z]);
    const Vec3f edge01 = p1 - p0;
    const Vec3f edge02 = p2 - p0;
    const float twice_area = edge01.cross(edge02).norm();
    face_twice_areas[face_id] = twice_area;
    if (twice_area <= 1e-20f) {
        face_cotangents[face_id] = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }

    const float cotangent0 = clamped_cotangent(
        p1 - p0, p2 - p0, twice_area, cotangent_limit);
    const float cotangent1 = clamped_cotangent(
        p0 - p1, p2 - p1, twice_area, cotangent_limit);
    const float cotangent2 = clamped_cotangent(
        p0 - p2, p1 - p2, twice_area, cotangent_limit);
    face_cotangents[face_id] = make_float3(
        cotangent0, cotangent1, cotangent2);
}


__device__ __forceinline__ void face_stencil_at_vertex(
    int vertex_id,
    const int3& face,
    const float3& cotangents,
    int& neighbor_a,
    int& neighbor_b,
    float& weight_a,
    float& weight_b
) {
    if (face.x == vertex_id) {
        neighbor_a = face.y;
        neighbor_b = face.z;
        weight_a = cotangents.z;
        weight_b = cotangents.y;
    } else if (face.y == vertex_id) {
        neighbor_a = face.z;
        neighbor_b = face.x;
        weight_a = cotangents.x;
        weight_b = cotangents.z;
    } else {
        neighbor_a = face.x;
        neighbor_b = face.y;
        weight_a = cotangents.y;
        weight_b = cotangents.x;
    }
}


static __global__ void initialize_implicit_pcg_kernel(
    const float3* vertices,
    const int3* faces,
    const int* vert2face,
    const int* vert2face_offset,
    const uint8_t* vert_is_boundary,
    const float3* face_cotangents,
    const float* face_twice_areas,
    int num_vertices,
    float time_step,
    bool preserve_boundary,
    float* diagonal,
    float3* correction,
    float3* residual,
    float3* preconditioned_residual,
    float3* direction
) {
    const int vertex_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_id >= num_vertices) return;

    correction[vertex_id] = make_float3(0.0f, 0.0f, 0.0f);
    if (preserve_boundary && vert_is_boundary[vertex_id]) {
        diagonal[vertex_id] = 1.0f;
        residual[vertex_id] = make_float3(0.0f, 0.0f, 0.0f);
        preconditioned_residual[vertex_id] = make_float3(0.0f, 0.0f, 0.0f);
        direction[vertex_id] = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }

    const Vec3f center(vertices[vertex_id]);
    Vec3f weighted_delta(0.0f, 0.0f, 0.0f);
    float weight_sum = 0.0f;
    float double_mass = 0.0f;
    const int begin = vert2face_offset[vertex_id];
    const int end = vert2face_offset[vertex_id + 1];
    for (int adjacency_id = begin; adjacency_id < end; ++adjacency_id) {
        const int face_id = vert2face[adjacency_id];
        const int3 face = faces[face_id];
        const float3 cotangents = face_cotangents[face_id];
        int neighbor_a;
        int neighbor_b;
        float weight_a;
        float weight_b;
        face_stencil_at_vertex(
            vertex_id, face, cotangents,
            neighbor_a, neighbor_b, weight_a, weight_b);
        weighted_delta += (Vec3f(vertices[neighbor_a]) - center) * weight_a;
        weighted_delta += (Vec3f(vertices[neighbor_b]) - center) * weight_b;
        weight_sum += weight_a + weight_b;
        // This is 2 * barycentric mass. The stiffness weights above are
        // likewise 2 * the conventional 0.5*cot weights, so the common
        // factor cancels in (M + time_step*K).
        double_mass += face_twice_areas[face_id] / 3.0f;
    }

    const float matrix_diagonal = double_mass + time_step * weight_sum;
    if (matrix_diagonal <= 1e-20f || !isfinite(matrix_diagonal)) {
        diagonal[vertex_id] = 1.0f;
        residual[vertex_id] = make_float3(0.0f, 0.0f, 0.0f);
        preconditioned_residual[vertex_id] = make_float3(0.0f, 0.0f, 0.0f);
        direction[vertex_id] = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }

    const Vec3f rhs = weighted_delta * time_step;
    const Vec3f preconditioned = rhs / matrix_diagonal;
    diagonal[vertex_id] = matrix_diagonal;
    residual[vertex_id] = make_float3(rhs.x, rhs.y, rhs.z);
    preconditioned_residual[vertex_id] = make_float3(
        preconditioned.x, preconditioned.y, preconditioned.z);
    direction[vertex_id] = make_float3(
        preconditioned.x, preconditioned.y, preconditioned.z);
}


static __global__ void implicit_matvec_kernel(
    const int3* faces,
    const int* vert2face,
    const int* vert2face_offset,
    const uint8_t* vert_is_boundary,
    const float3* face_cotangents,
    const float* diagonal,
    const float3* input,
    int num_vertices,
    float time_step,
    bool preserve_boundary,
    float3* output
) {
    const int vertex_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex_id >= num_vertices) return;
    if (preserve_boundary && vert_is_boundary[vertex_id]) {
        output[vertex_id] = make_float3(0.0f, 0.0f, 0.0f);
        return;
    }

    Vec3f value = Vec3f(input[vertex_id]) * diagonal[vertex_id];
    Vec3f weighted_neighbors(0.0f, 0.0f, 0.0f);
    const int begin = vert2face_offset[vertex_id];
    const int end = vert2face_offset[vertex_id + 1];
    for (int adjacency_id = begin; adjacency_id < end; ++adjacency_id) {
        const int face_id = vert2face[adjacency_id];
        const int3 face = faces[face_id];
        int neighbor_a;
        int neighbor_b;
        float weight_a;
        float weight_b;
        face_stencil_at_vertex(
            vertex_id, face, face_cotangents[face_id],
            neighbor_a, neighbor_b, weight_a, weight_b);
        weighted_neighbors += Vec3f(input[neighbor_a]) * weight_a;
        weighted_neighbors += Vec3f(input[neighbor_b]) * weight_b;
    }
    value -= weighted_neighbors * time_step;
    output[vertex_id] = make_float3(value.x, value.y, value.z);
}


static __global__ void vector_dot_values_kernel(
    const float3* a,
    const float3* b,
    int count,
    float* values
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float3 av = a[index];
    const float3 bv = b[index];
    values[index] = av.x * bv.x + av.y * bv.y + av.z * bv.z;
}


static __global__ void pcg_update_solution_residual_kernel(
    float3* correction,
    float3* residual,
    const float3* direction,
    const float3* matrix_direction,
    int count,
    float alpha
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const Vec3f x(correction[index]);
    const Vec3f r(residual[index]);
    const Vec3f p(direction[index]);
    const Vec3f ap(matrix_direction[index]);
    const Vec3f updated_x = x + p * alpha;
    const Vec3f updated_r = r - ap * alpha;
    correction[index] = make_float3(updated_x.x, updated_x.y, updated_x.z);
    residual[index] = make_float3(updated_r.x, updated_r.y, updated_r.z);
}


static __global__ void pcg_precondition_kernel(
    const float3* residual,
    const float* diagonal,
    int count,
    float3* preconditioned_residual
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const Vec3f value = Vec3f(residual[index]) / diagonal[index];
    preconditioned_residual[index] = make_float3(value.x, value.y, value.z);
}


static __global__ void pcg_update_direction_kernel(
    float3* direction,
    const float3* preconditioned_residual,
    int count,
    float beta
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const Vec3f value = Vec3f(preconditioned_residual[index])
                      + Vec3f(direction[index]) * beta;
    direction[index] = make_float3(value.x, value.y, value.z);
}


static __global__ void apply_correction_kernel(
    const float3* vertices,
    const float3* correction,
    int count,
    float3* output_vertices
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const Vec3f value = Vec3f(vertices[index]) + Vec3f(correction[index]);
    output_vertices[index] = make_float3(value.x, value.y, value.z);
}


float device_vector_dot(
    const Buffer<float3>& a,
    const Buffer<float3>& b,
    int count,
    Buffer<float>& dot_values,
    Buffer<float>& dot_result,
    Buffer<char>& reduce_storage,
    size_t reduce_storage_bytes,
    cudaStream_t stream
) {
    vector_dot_values_kernel<<<
        (count + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream
    >>>(a.ptr, b.ptr, count, dot_values.ptr);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cub::DeviceReduce::Sum(
        reduce_storage.ptr, reduce_storage_bytes,
        dot_values.ptr, dot_result.ptr, count, stream));
    float host_result = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(
        &host_result, dot_result.ptr, sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return host_result;
}


int parse_normalization(const std::string& normalization) {
    if (normalization == "row") return COTANGENT_ROW;
    if (normalization == "area") return COTANGENT_AREA;
    TORCH_CHECK(false,
                "[CuMesh] cotangent_laplacian: normalization must be "
                "'row' or 'area' (got '", normalization, "')");
}

} // namespace


torch::Tensor CuMesh::cotangent_laplacian(
    const std::string& normalization,
    bool preserve_boundary,
    float cotangent_limit
) {
    CUMESH_REQUIRE_CUDA();
    TORCH_CHECK(std::isfinite(cotangent_limit) && cotangent_limit > 0.0f,
                "[CuMesh] cotangent_limit must be finite and > 0");
    const int normalization_id = parse_normalization(normalization);

    if (this->vert2face.is_empty() || this->vert2face_offset.is_empty()) {
        this->get_vertex_face_adjacency();
    }
    if (preserve_boundary && this->vert_is_boundary.is_empty()) {
        this->get_boundary_info();
    }

    const int num_vertices = static_cast<int>(this->vertices.size);
    auto result = torch::empty(
        {num_vertices, 3},
        torch::TensorOptions().dtype(torch::kFloat32).device(this->device()));
    if (num_vertices == 0) return result;

    cotangent_laplacian_kernel<<<
        (num_vertices + BLOCK_SIZE - 1) / BLOCK_SIZE,
        BLOCK_SIZE,
        0,
        current_stream()
    >>>(
        this->vertices.ptr,
        this->faces.ptr,
        this->vert2face.ptr,
        this->vert2face_offset.ptr,
        preserve_boundary ? this->vert_is_boundary.ptr : nullptr,
        num_vertices,
        normalization_id,
        preserve_boundary,
        cotangent_limit,
        reinterpret_cast<float3*>(result.data_ptr<float>())
    );
    CUDA_CHECK(cudaGetLastError());
    return result;
}


void CuMesh::cotangent_smooth(
    int iterations,
    float step_size,
    bool preserve_boundary,
    float cotangent_limit
) {
    TORCH_CHECK(iterations >= 0,
                "[CuMesh] cotangent_smooth: iterations must be >= 0");
    TORCH_CHECK(std::isfinite(step_size) && step_size > 0.0f && step_size <= 1.0f,
                "[CuMesh] cotangent_smooth: step_size must be in (0, 1]");
    TORCH_CHECK(std::isfinite(cotangent_limit) && cotangent_limit > 0.0f,
                "[CuMesh] cotangent_limit must be finite and > 0");
    if (iterations == 0 || this->vertices.size == 0 || this->faces.size == 0) return;

    if (this->device().is_cpu()) {
        detail::cotangent_smooth_cpu(
            *this, iterations, step_size,
            preserve_boundary, cotangent_limit);
        this->clear_cache();
        return;
    }
    CUMESH_REQUIRE_CUDA();

    if (this->vert2face.is_empty() || this->vert2face_offset.is_empty()) {
        this->get_vertex_face_adjacency();
    }
    if (preserve_boundary && this->vert_is_boundary.is_empty()) {
        this->get_boundary_info();
    }

    const int num_vertices = static_cast<int>(this->vertices.size);
    Buffer<float3> updated_vertices;
    updated_vertices.init(num_vertices, this->device());
    updated_vertices.size = num_vertices;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        apply_cotangent_step_kernel<<<
            (num_vertices + BLOCK_SIZE - 1) / BLOCK_SIZE,
            BLOCK_SIZE,
            0,
            current_stream()
        >>>(
            this->vertices.ptr,
            this->faces.ptr,
            this->vert2face.ptr,
            this->vert2face_offset.ptr,
            preserve_boundary ? this->vert_is_boundary.ptr : nullptr,
            num_vertices,
            preserve_boundary,
            cotangent_limit,
            step_size,
            updated_vertices.ptr
        );
        CUDA_CHECK(cudaGetLastError());
        swap_buffers(this->vertices, updated_vertices);
    }
    this->clear_cache();
}


void CuMesh::taubin_smooth(
    int iterations,
    float lambda,
    float mu,
    bool preserve_boundary,
    float cotangent_limit
) {
    TORCH_CHECK(iterations >= 0,
                "[CuMesh] taubin_smooth: iterations must be >= 0");
    TORCH_CHECK(std::isfinite(lambda) && lambda > 0.0f && lambda <= 1.0f,
                "[CuMesh] taubin_smooth: lambda must be in (0, 1]");
    TORCH_CHECK(std::isfinite(mu) && mu >= -1.0f && mu < 0.0f,
                "[CuMesh] taubin_smooth: mu must be in [-1, 0)");
    TORCH_CHECK(std::isfinite(cotangent_limit) && cotangent_limit > 0.0f,
                "[CuMesh] cotangent_limit must be finite and > 0");
    if (iterations == 0 || this->vertices.size == 0 || this->faces.size == 0) return;

    if (this->device().is_cpu()) {
        detail::taubin_smooth_cpu(
            *this, iterations, lambda, mu,
            preserve_boundary, cotangent_limit);
        this->clear_cache();
        return;
    }
    CUMESH_REQUIRE_CUDA();

    if (this->vert2face.is_empty() || this->vert2face_offset.is_empty()) {
        this->get_vertex_face_adjacency();
    }
    if (preserve_boundary && this->vert_is_boundary.is_empty()) {
        this->get_boundary_info();
    }

    const int num_vertices = static_cast<int>(this->vertices.size);
    Buffer<float3> updated_vertices;
    updated_vertices.init(num_vertices, this->device());
    updated_vertices.size = num_vertices;
    const float steps[2] = {lambda, mu};
    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (float step_size : steps) {
            apply_cotangent_step_kernel<<<
                (num_vertices + BLOCK_SIZE - 1) / BLOCK_SIZE,
                BLOCK_SIZE,
                0,
                current_stream()
            >>>(
                this->vertices.ptr,
                this->faces.ptr,
                this->vert2face.ptr,
                this->vert2face_offset.ptr,
                preserve_boundary ? this->vert_is_boundary.ptr : nullptr,
                num_vertices,
                preserve_boundary,
                cotangent_limit,
                step_size,
                updated_vertices.ptr
            );
            CUDA_CHECK(cudaGetLastError());
            swap_buffers(this->vertices, updated_vertices);
        }
    }
    this->clear_cache();
}


void CuMesh::implicit_cotangent_smooth(
    float time_step,
    int iterations,
    int cg_max_iterations,
    float cg_tolerance,
    bool preserve_boundary,
    float cotangent_limit
) {
    TORCH_CHECK(std::isfinite(time_step) && time_step > 0.0f,
                "[CuMesh] implicit_cotangent_smooth: time_step must be finite and > 0");
    TORCH_CHECK(iterations >= 0,
                "[CuMesh] implicit_cotangent_smooth: iterations must be >= 0");
    TORCH_CHECK(cg_max_iterations > 0,
                "[CuMesh] implicit_cotangent_smooth: cg_max_iterations must be > 0");
    TORCH_CHECK(std::isfinite(cg_tolerance) && cg_tolerance > 0.0f,
                "[CuMesh] implicit_cotangent_smooth: cg_tolerance must be finite and > 0");
    TORCH_CHECK(std::isfinite(cotangent_limit) && cotangent_limit > 0.0f,
                "[CuMesh] cotangent_limit must be finite and > 0");
    if (iterations == 0 || this->vertices.size == 0 || this->faces.size == 0) return;

    if (this->device().is_cpu()) {
        detail::implicit_cotangent_smooth_cpu(
            *this, time_step, iterations, cg_max_iterations,
            cg_tolerance, preserve_boundary, cotangent_limit);
        this->clear_cache();
        return;
    }
    CUMESH_REQUIRE_CUDA();

    if (this->vert2face.is_empty() || this->vert2face_offset.is_empty()) {
        this->get_vertex_face_adjacency();
    }
    if (preserve_boundary && this->vert_is_boundary.is_empty()) {
        this->get_boundary_info();
    }

    const int num_vertices = static_cast<int>(this->vertices.size);
    const int num_faces = static_cast<int>(this->faces.size);
    const c10::Device mesh_device = this->device();
    cudaStream_t stream = current_stream();

    Buffer<float3> face_cotangents;
    Buffer<float> face_twice_areas;
    Buffer<float> diagonal;
    Buffer<float3> correction;
    Buffer<float3> residual;
    Buffer<float3> preconditioned_residual;
    Buffer<float3> direction;
    Buffer<float3> matrix_direction;
    Buffer<float3> updated_vertices;
    Buffer<float> dot_values;
    Buffer<float> dot_result;
    face_cotangents.init(num_faces, mesh_device);
    face_cotangents.size = num_faces;
    face_twice_areas.init(num_faces, mesh_device);
    face_twice_areas.size = num_faces;
    diagonal.init(num_vertices, mesh_device);
    diagonal.size = num_vertices;
    correction.init(num_vertices, mesh_device);
    correction.size = num_vertices;
    residual.init(num_vertices, mesh_device);
    residual.size = num_vertices;
    preconditioned_residual.init(num_vertices, mesh_device);
    preconditioned_residual.size = num_vertices;
    direction.init(num_vertices, mesh_device);
    direction.size = num_vertices;
    matrix_direction.init(num_vertices, mesh_device);
    matrix_direction.size = num_vertices;
    updated_vertices.init(num_vertices, mesh_device);
    updated_vertices.size = num_vertices;
    dot_values.init(num_vertices, mesh_device);
    dot_values.size = num_vertices;
    dot_result.init(1, mesh_device);
    dot_result.size = 1;

    size_t reduce_storage_bytes = 0;
    CUDA_CHECK(cub::DeviceReduce::Sum(
        nullptr, reduce_storage_bytes,
        dot_values.ptr, dot_result.ptr, num_vertices, stream));
    Buffer<char> reduce_storage;
    reduce_storage.init(reduce_storage_bytes, mesh_device);
    reduce_storage.size = reduce_storage_bytes;

    const int vertex_blocks = (num_vertices + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const int face_blocks = (num_faces + BLOCK_SIZE - 1) / BLOCK_SIZE;
    const float tolerance_squared = cg_tolerance * cg_tolerance;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        compute_face_cotangents_kernel<<<
            face_blocks, BLOCK_SIZE, 0, stream
        >>>(
            this->vertices.ptr, this->faces.ptr, num_faces,
            cotangent_limit, face_cotangents.ptr, face_twice_areas.ptr);
        CUDA_CHECK(cudaGetLastError());

        initialize_implicit_pcg_kernel<<<
            vertex_blocks, BLOCK_SIZE, 0, stream
        >>>(
            this->vertices.ptr,
            this->faces.ptr,
            this->vert2face.ptr,
            this->vert2face_offset.ptr,
            preserve_boundary ? this->vert_is_boundary.ptr : nullptr,
            face_cotangents.ptr,
            face_twice_areas.ptr,
            num_vertices,
            time_step,
            preserve_boundary,
            diagonal.ptr,
            correction.ptr,
            residual.ptr,
            preconditioned_residual.ptr,
            direction.ptr);
        CUDA_CHECK(cudaGetLastError());

        float rho = device_vector_dot(
            residual, preconditioned_residual, num_vertices,
            dot_values, dot_result, reduce_storage,
            reduce_storage_bytes, stream);
        const float initial_rho = rho;
        if (initial_rho > 0.0f && std::isfinite(initial_rho)) {
            for (int cg_iteration = 0;
                 cg_iteration < cg_max_iterations;
                 ++cg_iteration) {
                implicit_matvec_kernel<<<
                    vertex_blocks, BLOCK_SIZE, 0, stream
                >>>(
                    this->faces.ptr,
                    this->vert2face.ptr,
                    this->vert2face_offset.ptr,
                    preserve_boundary ? this->vert_is_boundary.ptr : nullptr,
                    face_cotangents.ptr,
                    diagonal.ptr,
                    direction.ptr,
                    num_vertices,
                    time_step,
                    preserve_boundary,
                    matrix_direction.ptr);
                CUDA_CHECK(cudaGetLastError());

                const float denominator = device_vector_dot(
                    direction, matrix_direction, num_vertices,
                    dot_values, dot_result, reduce_storage,
                    reduce_storage_bytes, stream);
                if (!(denominator > 0.0f) || !std::isfinite(denominator)) break;
                const float alpha = rho / denominator;
                pcg_update_solution_residual_kernel<<<
                    vertex_blocks, BLOCK_SIZE, 0, stream
                >>>(
                    correction.ptr, residual.ptr, direction.ptr,
                    matrix_direction.ptr, num_vertices, alpha);
                CUDA_CHECK(cudaGetLastError());

                pcg_precondition_kernel<<<
                    vertex_blocks, BLOCK_SIZE, 0, stream
                >>>(
                    residual.ptr, diagonal.ptr, num_vertices,
                    preconditioned_residual.ptr);
                CUDA_CHECK(cudaGetLastError());
                const float new_rho = device_vector_dot(
                    residual, preconditioned_residual, num_vertices,
                    dot_values, dot_result, reduce_storage,
                    reduce_storage_bytes, stream);
                if (!std::isfinite(new_rho)) break;
                if (new_rho <= tolerance_squared * initial_rho) {
                    rho = new_rho;
                    break;
                }
                const float beta = new_rho / rho;
                pcg_update_direction_kernel<<<
                    vertex_blocks, BLOCK_SIZE, 0, stream
                >>>(
                    direction.ptr, preconditioned_residual.ptr,
                    num_vertices, beta);
                CUDA_CHECK(cudaGetLastError());
                rho = new_rho;
            }
        }

        apply_correction_kernel<<<
            vertex_blocks, BLOCK_SIZE, 0, stream
        >>>(
            this->vertices.ptr, correction.ptr,
            num_vertices, updated_vertices.ptr);
        CUDA_CHECK(cudaGetLastError());
        swap_buffers(this->vertices, updated_vertices);
    }
    this->clear_cache();
}

} // namespace cumesh