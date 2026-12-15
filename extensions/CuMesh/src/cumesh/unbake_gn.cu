#include "unbake_gn.h"

#include "../shared.h"
#include <ATen/Dispatch.h>
#include <c10/cuda/CUDAGuard.h>


namespace cumesh {
namespace {

inline void check_cuda_float_tensor(
    const torch::Tensor& tensor,
    const char* name,
    int64_t dimension
) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be on CUDA");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(tensor.scalar_type() == torch::kFloat32,
                name, " must be float32");
    TORCH_CHECK(tensor.dim() == dimension,
                name, " must have ", dimension, " dimensions");
}


template <typename index_t>
__global__ void face_terms_kernel(
    const float* __restrict__ vertices,
    const index_t* __restrict__ faces,
    const float* __restrict__ target_normals,
    const float* __restrict__ face_weights,
    int64_t face_count,
    float epsilon,
    float* __restrict__ edge_1,
    float* __restrict__ edge_2,
    float* __restrict__ normals,
    float* __restrict__ double_area,
    float* __restrict__ gn_weights,
    float* __restrict__ energy,
    bool* __restrict__ valid
) {
    const int64_t face_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (face_id >= face_count) return;

    const int64_t i0 = static_cast<int64_t>(faces[3 * face_id]);
    const int64_t i1 = static_cast<int64_t>(faces[3 * face_id + 1]);
    const int64_t i2 = static_cast<int64_t>(faces[3 * face_id + 2]);
    const float* v0 = vertices + 3 * i0;
    const float* v1 = vertices + 3 * i1;
    const float* v2 = vertices + 3 * i2;

    const float e1x = v1[0] - v0[0];
    const float e1y = v1[1] - v0[1];
    const float e1z = v1[2] - v0[2];
    const float e2x = v2[0] - v0[0];
    const float e2y = v2[1] - v0[1];
    const float e2z = v2[2] - v0[2];
    edge_1[3 * face_id] = e1x;
    edge_1[3 * face_id + 1] = e1y;
    edge_1[3 * face_id + 2] = e1z;
    edge_2[3 * face_id] = e2x;
    edge_2[3 * face_id + 1] = e2y;
    edge_2[3 * face_id + 2] = e2z;

    const float cx = e1y * e2z - e1z * e2y;
    const float cy = e1z * e2x - e1x * e2z;
    const float cz = e1x * e2y - e1y * e2x;
    const float area2 = sqrtf(cx * cx + cy * cy + cz * cz);
    const bool is_valid = isfinite(area2) && area2 > 1.0e-20f;
    double_area[face_id] = area2;
    valid[face_id] = is_valid;
    if (!is_valid) {
        normals[3 * face_id] = 0.0f;
        normals[3 * face_id + 1] = 0.0f;
        normals[3 * face_id + 2] = 0.0f;
        gn_weights[face_id] = 0.0f;
        energy[face_id] = 0.0f;
        return;
    }

    const float inverse_area2 = 1.0f / fmaxf(area2, 1.0e-30f);
    const float nx = cx * inverse_area2;
    const float ny = cy * inverse_area2;
    const float nz = cz * inverse_area2;
    normals[3 * face_id] = nx;
    normals[3 * face_id + 1] = ny;
    normals[3 * face_id + 2] = nz;

    const float* target = target_normals + 3 * face_id;
    const float rx = nx - target[0];
    const float ry = ny - target[1];
    const float rz = nz - target[2];
    const float residual_squared = rx * rx + ry * ry + rz * rz;
    const float robust_norm = sqrtf(
        residual_squared + epsilon * epsilon
    );
    const float weight = face_weights[face_id];
    gn_weights[face_id] = weight / fmaxf(robust_norm, 1.0e-30f);
    energy[face_id] = weight * (robust_norm - epsilon);
}


__global__ void sd_metric_kernel(
    const float* __restrict__ current,
    const float* __restrict__ gradients,
    const bool* __restrict__ valid,
    int64_t face_count,
    float weight,
    float* __restrict__ metric
) {
    const int64_t face_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (face_id >= face_count) return;

    float* face_metric = metric + 4 * face_id;
    if (!valid[face_id]) {
#pragma unroll
        for (int index = 0; index < 4; ++index) {
            face_metric[index] = 0.0f;
        }
        return;
    }

    const float* face_gradients = gradients + 6 * face_id;
    const float* current_triangle = current + 9 * face_id;
    float jacobian_0[3];
    float jacobian_1[3];
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        const float current_edge_1 =
            current_triangle[3 + axis] - current_triangle[axis];
        const float current_edge_2 =
            current_triangle[6 + axis] - current_triangle[axis];
        jacobian_0[axis] =
            current_edge_1 * face_gradients[2]
            + current_edge_2 * face_gradients[4];
        jacobian_1[axis] =
            current_edge_1 * face_gradients[3]
            + current_edge_2 * face_gradients[5];
    }
    const float c00 =
        jacobian_0[0] * jacobian_0[0]
        + jacobian_0[1] * jacobian_0[1]
        + jacobian_0[2] * jacobian_0[2];
    const float c01 =
        jacobian_0[0] * jacobian_1[0]
        + jacobian_0[1] * jacobian_1[1]
        + jacobian_0[2] * jacobian_1[2];
    const float c11 =
        jacobian_1[0] * jacobian_1[0]
        + jacobian_1[1] * jacobian_1[1]
        + jacobian_1[2] * jacobian_1[2];
    const float trace = c00 + c11;
    const float discriminant = sqrtf(fmaxf(
        (c00 - c11) * (c00 - c11) + 4.0f * c01 * c01,
        0.0f
    ));
    const float eigenvalue_min = fmaxf(
        0.5f * (trace - discriminant), 1.0e-6f
    );
    const float eigenvalue_max = fmaxf(
        0.5f * (trace + discriminant), 1.0e-6f
    );
    const float inverse_sigma_min = 1.0f / sqrtf(eigenvalue_min);
    const float inverse_sigma_max = 1.0f / sqrtf(eigenvalue_max);
    const float value_min = fminf(
        2.0f * (
            1.0f + inverse_sigma_min
            + inverse_sigma_min * inverse_sigma_min
            + inverse_sigma_min * inverse_sigma_min * inverse_sigma_min
        ),
        1.0e6f
    );
    const float value_max = fminf(
        2.0f * (
            1.0f + inverse_sigma_max
            + inverse_sigma_max * inverse_sigma_max
            + inverse_sigma_max * inverse_sigma_max * inverse_sigma_max
        ),
        1.0e6f
    );
    const float difference = eigenvalue_max - eigenvalue_min;
    const float scale = fmaxf(eigenvalue_max + eigenvalue_min, 1.0e-30f);
    float slope;
    float intercept;
    if (difference > 1.0e-6f * scale) {
        slope = (value_max - value_min) / fmaxf(difference, 1.0e-30f);
        intercept = value_min - slope * eigenvalue_min;
    } else {
        slope = 0.0f;
        intercept = 0.5f * (value_min + value_max);
    }
    face_metric[0] = weight * (slope * c00 + intercept);
    face_metric[1] = weight * slope * c01;
    face_metric[2] = face_metric[1];
    face_metric[3] = weight * (slope * c11 + intercept);
}


template <typename index_t>
__global__ void hessian_face_kernel(
    const float* __restrict__ direction,
    const index_t* __restrict__ faces,
    const float* __restrict__ edge_1,
    const float* __restrict__ edge_2,
    const float* __restrict__ normals,
    const float* __restrict__ double_area,
    const float* __restrict__ normal_weights,
    const float* __restrict__ gradients,
    const float* __restrict__ sd_metric,
    const float* __restrict__ face_area,
    int64_t face_count,
    float* __restrict__ output
) {
    const int64_t face_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (face_id >= face_count) return;

    const int64_t vertex_ids[3] = {
        static_cast<int64_t>(faces[3 * face_id]),
        static_cast<int64_t>(faces[3 * face_id + 1]),
        static_cast<int64_t>(faces[3 * face_id + 2])
    };
    float displacement[3][3];
#pragma unroll
    for (int local = 0; local < 3; ++local) {
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            displacement[local][axis] =
                direction[3 * vertex_ids[local] + axis];
        }
    }
    float face_gradient[3][3] = {};
    const float area2 = double_area[face_id];
    if (isfinite(area2) && area2 > 1.0e-20f) {
        const float* e1 = edge_1 + 3 * face_id;
        const float* e2 = edge_2 + 3 * face_id;
        const float* normal = normals + 3 * face_id;
        const float de1x = displacement[1][0] - displacement[0][0];
        const float de1y = displacement[1][1] - displacement[0][1];
        const float de1z = displacement[1][2] - displacement[0][2];
        const float de2x = displacement[2][0] - displacement[0][0];
        const float de2y = displacement[2][1] - displacement[0][1];
        const float de2z = displacement[2][2] - displacement[0][2];
        float dax = de1y * e2[2] - de1z * e2[1]
            + e1[1] * de2z - e1[2] * de2y;
        float day = de1z * e2[0] - de1x * e2[2]
            + e1[2] * de2x - e1[0] * de2z;
        float daz = de1x * e2[1] - de1y * e2[0]
            + e1[0] * de2y - e1[1] * de2x;
        const float normal_component =
            normal[0] * dax + normal[1] * day + normal[2] * daz;
        const float inverse_area2 = 1.0f / fmaxf(area2, 1.0e-30f);
        dax = (dax - normal[0] * normal_component) * inverse_area2;
        day = (day - normal[1] * normal_component) * inverse_area2;
        daz = (daz - normal[2] * normal_component) * inverse_area2;
        const float weight = normal_weights[face_id];
        float ax = weight * dax;
        float ay = weight * day;
        float az = weight * daz;
        const float adjoint_component =
            normal[0] * ax + normal[1] * ay + normal[2] * az;
        ax = (ax - normal[0] * adjoint_component) * inverse_area2;
        ay = (ay - normal[1] * adjoint_component) * inverse_area2;
        az = (az - normal[2] * adjoint_component) * inverse_area2;
        const float gradient_1[3] = {
            e2[1] * az - e2[2] * ay,
            e2[2] * ax - e2[0] * az,
            e2[0] * ay - e2[1] * ax
        };
        const float gradient_2[3] = {
            ay * e1[2] - az * e1[1],
            az * e1[0] - ax * e1[2],
            ax * e1[1] - ay * e1[0]
        };
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            face_gradient[0][axis] =
                -gradient_1[axis] - gradient_2[axis];
            face_gradient[1][axis] = gradient_1[axis];
            face_gradient[2][axis] = gradient_2[axis];
        }
    }

    const float* gradient = gradients + 6 * face_id;
    const float* metric = sd_metric + 4 * face_id;
    const float area = face_area[face_id];
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        const float jacobian_0 =
            displacement[0][axis] * gradient[0]
            + displacement[1][axis] * gradient[2]
            + displacement[2][axis] * gradient[4];
        const float jacobian_1 =
            displacement[0][axis] * gradient[1]
            + displacement[1][axis] * gradient[3]
            + displacement[2][axis] * gradient[5];
        const float weighted_0 =
            jacobian_0 * metric[0] + jacobian_1 * metric[2];
        const float weighted_1 =
            jacobian_0 * metric[1] + jacobian_1 * metric[3];
#pragma unroll
        for (int local = 0; local < 3; ++local) {
            face_gradient[local][axis] += area * (
                gradient[2 * local] * weighted_0
                + gradient[2 * local + 1] * weighted_1
            );
        }
    }

#pragma unroll
    for (int local = 0; local < 3; ++local) {
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            atomicAdd(
                output + 3 * vertex_ids[local] + axis,
                face_gradient[local][axis]
            );
        }
    }
}


__global__ void hessian_vertex_kernel(
    const float* __restrict__ direction,
    const float* __restrict__ damping_weights,
    int64_t value_count,
    float tikhonov,
    float* __restrict__ result
) {
    const int64_t value_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (value_id >= value_count) return;
    const int64_t vertex_id = value_id / 3;
    result[value_id] += (
        2.0f * damping_weights[vertex_id] + tikhonov
    ) * direction[value_id];
}


template <typename index_t>
__global__ void jacobi_face_kernel(
    const index_t* __restrict__ faces,
    const float* __restrict__ edge_1,
    const float* __restrict__ edge_2,
    const float* __restrict__ double_area,
    const float* __restrict__ normal_weights,
    const float* __restrict__ gradients,
    const float* __restrict__ sd_metric,
    const float* __restrict__ face_area,
    int64_t face_count,
    float* __restrict__ diagonal
) {
    const int64_t face_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (face_id >= face_count) return;

    const float* e1 = edge_1 + 3 * face_id;
    const float* e2 = edge_2 + 3 * face_id;
    const float area2 = double_area[face_id];
    float normal_scale = 0.0f;
    if (isfinite(area2)) {
        const float edge_norm_squared =
            e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]
            + e2[0] * e2[0] + e2[1] * e2[1] + e2[2] * e2[2];
        normal_scale = normal_weights[face_id] * edge_norm_squared
            / fmaxf(area2 * area2, 1.0e-30f);
    }
    const float* gradient = gradients + 6 * face_id;
    const float* metric = sd_metric + 4 * face_id;
    const float area = face_area[face_id];
#pragma unroll
    for (int local = 0; local < 3; ++local) {
        const float g0 = gradient[2 * local];
        const float g1 = gradient[2 * local + 1];
        const float metric_g0 = g0 * metric[0] + g1 * metric[2];
        const float metric_g1 = g0 * metric[1] + g1 * metric[3];
        const float sd_scale = area * (metric_g0 * g0 + metric_g1 * g1);
        const int64_t vertex_id = static_cast<int64_t>(
            faces[3 * face_id + local]
        );
        atomicAdd(diagonal + vertex_id, normal_scale + sd_scale);
    }
}


__global__ void jacobi_vertex_kernel(
    const float* __restrict__ damping_weights,
    int64_t vertex_count,
    float tikhonov,
    float* __restrict__ diagonal
) {
    const int64_t vertex_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vertex_id >= vertex_count) return;
    const float value = fmaxf(
        diagonal[vertex_id] + 2.0f * damping_weights[vertex_id] + tikhonov,
        1.0e-12f
    );
    diagonal[vertex_id] = 1.0f / value;
}


__global__ void pcg_update_search_kernel(
    const float* __restrict__ beta,
    const float* __restrict__ preconditioned,
    int64_t value_count,
    float* __restrict__ search
) {
    const int64_t value_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (value_id >= value_count) return;
    search[value_id] = preconditioned[value_id] + beta[0] * search[value_id];
}


__global__ void pcg_initialize_dot_kernel(
    const float* __restrict__ residual,
    const float* __restrict__ inverse_diagonal,
    int64_t value_count,
    float* __restrict__ preconditioned,
    float* __restrict__ search,
    float* __restrict__ partial
) {
    __shared__ float values[BLOCK_SIZE];
    const int64_t value_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float dot_value = 0.0f;
    if (value_id < value_count) {
        const float residual_value = residual[value_id];
        const float preconditioned_value =
            inverse_diagonal[value_id / 3] * residual_value;
        preconditioned[value_id] = preconditioned_value;
        search[value_id] = preconditioned_value;
        dot_value = residual_value * preconditioned_value;
    }
    values[threadIdx.x] = dot_value;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            values[threadIdx.x] += values[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = values[0];
}


__global__ void hessian_vertex_dot_kernel(
    const float* __restrict__ direction,
    const float* __restrict__ damping_weights,
    int64_t value_count,
    float tikhonov,
    float* __restrict__ result,
    float* __restrict__ partial
) {
    __shared__ float values[BLOCK_SIZE];
    const int64_t value_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float dot_value = 0.0f;
    if (value_id < value_count) {
        const int64_t vertex_id = value_id / 3;
        const float direction_value = direction[value_id];
        const float result_value = result[value_id] + (
            2.0f * damping_weights[vertex_id] + tikhonov
        ) * direction_value;
        result[value_id] = result_value;
        dot_value = direction_value * result_value;
    }
    values[threadIdx.x] = dot_value;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            values[threadIdx.x] += values[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = values[0];
}


__global__ void pcg_update_precondition_dot_kernel(
    const float* __restrict__ step,
    const float* __restrict__ search,
    const float* __restrict__ matrix_search,
    const float* __restrict__ inverse_diagonal,
    int64_t value_count,
    float* __restrict__ solution,
    float* __restrict__ residual,
    float* __restrict__ preconditioned,
    float* __restrict__ partial
) {
    __shared__ float values[BLOCK_SIZE];
    const int64_t value_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float dot_value = 0.0f;
    if (value_id < value_count) {
        const float scale = step[0];
        solution[value_id] += scale * search[value_id];
        const float residual_value = residual[value_id]
            - scale * matrix_search[value_id];
        residual[value_id] = residual_value;
        const float preconditioned_value =
            inverse_diagonal[value_id / 3] * residual_value;
        preconditioned[value_id] = preconditioned_value;
        dot_value = residual_value * preconditioned_value;
    }
    values[threadIdx.x] = dot_value;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            values[threadIdx.x] += values[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = values[0];
}


void launch_hessian(
    const torch::Tensor& direction,
    const torch::Tensor& faces,
    const torch::Tensor& edge_1,
    const torch::Tensor& edge_2,
    const torch::Tensor& normals,
    const torch::Tensor& double_area,
    const torch::Tensor& normal_weights,
    const torch::Tensor& gradients,
    const torch::Tensor& sd_metric,
    const torch::Tensor& face_area,
    const torch::Tensor& damping_weights,
    float tikhonov,
    torch::Tensor& result
) {
    result.zero_();
    const int64_t face_count = faces.size(0);
    if (face_count > 0) {
        const int blocks = static_cast<int>(
            (face_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        AT_DISPATCH_INDEX_TYPES(
            faces.scalar_type(), "unbake_gn_hessian_apply_cuda", [&] {
                hessian_face_kernel<index_t><<<
                    blocks, BLOCK_SIZE, 0, current_stream()
                >>>(
                    direction.data_ptr<float>(),
                    faces.data_ptr<index_t>(),
                    edge_1.data_ptr<float>(),
                    edge_2.data_ptr<float>(),
                    normals.data_ptr<float>(),
                    double_area.data_ptr<float>(),
                    normal_weights.data_ptr<float>(),
                    gradients.data_ptr<float>(),
                    sd_metric.data_ptr<float>(),
                    face_area.data_ptr<float>(),
                    face_count,
                    result.data_ptr<float>()
                );
            }
        );
    }
    const int64_t value_count = direction.numel();
    if (value_count > 0) {
        const int blocks = static_cast<int>(
            (value_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        hessian_vertex_kernel<<<blocks, BLOCK_SIZE, 0, current_stream()>>>(
            direction.data_ptr<float>(),
            damping_weights.data_ptr<float>(),
            value_count,
            tikhonov,
            result.data_ptr<float>()
        );
    }
}


void launch_hessian_and_dot(
    const torch::Tensor& direction,
    const torch::Tensor& faces,
    const torch::Tensor& edge_1,
    const torch::Tensor& edge_2,
    const torch::Tensor& normals,
    const torch::Tensor& double_area,
    const torch::Tensor& normal_weights,
    const torch::Tensor& gradients,
    const torch::Tensor& sd_metric,
    const torch::Tensor& face_area,
    const torch::Tensor& damping_weights,
    float tikhonov,
    torch::Tensor& result,
    torch::Tensor& partial
) {
    result.zero_();
    const int64_t face_count = faces.size(0);
    if (face_count > 0) {
        const int blocks = static_cast<int>(
            (face_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        AT_DISPATCH_INDEX_TYPES(
            faces.scalar_type(), "unbake_gn_hessian_dot_cuda", [&] {
                hessian_face_kernel<index_t><<<
                    blocks, BLOCK_SIZE, 0, current_stream()
                >>>(
                    direction.data_ptr<float>(),
                    faces.data_ptr<index_t>(),
                    edge_1.data_ptr<float>(),
                    edge_2.data_ptr<float>(),
                    normals.data_ptr<float>(),
                    double_area.data_ptr<float>(),
                    normal_weights.data_ptr<float>(),
                    gradients.data_ptr<float>(),
                    sd_metric.data_ptr<float>(),
                    face_area.data_ptr<float>(),
                    face_count,
                    result.data_ptr<float>()
                );
            }
        );
    }
    const int64_t value_count = direction.numel();
    if (value_count > 0) {
        const int blocks = static_cast<int>(
            (value_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        hessian_vertex_dot_kernel<<<
            blocks, BLOCK_SIZE, 0, current_stream()
        >>>(
            direction.data_ptr<float>(),
            damping_weights.data_ptr<float>(),
            value_count,
            tikhonov,
            result.data_ptr<float>(),
            partial.data_ptr<float>()
        );
    }
}


struct TriangleGeometry {
    float nx;
    float ny;
    float nz;
    float area;
    bool valid;
};


__device__ TriangleGeometry triangle_geometry(const float triangle[3][3]) {
    const float e1x = triangle[1][0] - triangle[0][0];
    const float e1y = triangle[1][1] - triangle[0][1];
    const float e1z = triangle[1][2] - triangle[0][2];
    const float e2x = triangle[2][0] - triangle[0][0];
    const float e2y = triangle[2][1] - triangle[0][1];
    const float e2z = triangle[2][2] - triangle[0][2];
    const float cx = e1y * e2z - e1z * e2y;
    const float cy = e1z * e2x - e1x * e2z;
    const float cz = e1x * e2y - e1y * e2x;
    const float double_area = sqrtf(cx * cx + cy * cy + cz * cz);
    const bool valid = isfinite(double_area) && double_area > 1.0e-20f;
    const float inverse = 1.0f / fmaxf(double_area, 1.0e-30f);
    return {
        cx * inverse,
        cy * inverse,
        cz * inverse,
        0.5f * double_area,
        valid
    };
}


__device__ bool projection_feasible(
    const float current_triangle[3][3],
    const float scaled_displacement[3][3],
    float scale,
    const TriangleGeometry& current_geometry,
    float input_nx,
    float input_ny,
    float input_nz,
    float input_area,
    float input_area_min,
    float input_area_max,
    float input_normal_min,
    float step_normal_min,
    float step_area_min,
    float step_area_max
) {
    float candidate[3][3];
#pragma unroll
    for (int local = 0; local < 3; ++local) {
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            candidate[local][axis] = current_triangle[local][axis]
                + scale * scaled_displacement[local][axis];
        }
    }
    const TriangleGeometry geometry = triangle_geometry(candidate);
    if (!geometry.valid) return !current_geometry.valid;
    const bool input_valid = isfinite(input_area) && input_area > 1.0e-20f
        && isfinite(input_nx) && isfinite(input_ny) && isfinite(input_nz);
    if (current_geometry.valid) {
        const float step_dot = geometry.nx * current_geometry.nx
            + geometry.ny * current_geometry.ny
            + geometry.nz * current_geometry.nz;
        const float step_area_ratio = geometry.area / current_geometry.area;
        if (!isfinite(step_dot) || !isfinite(step_area_ratio)
            || step_dot < step_normal_min
            || step_area_ratio < step_area_min
            || step_area_ratio > step_area_max) {
            return false;
        }
    }
    if (input_valid) {
        const float input_dot = geometry.nx * input_nx
            + geometry.ny * input_ny + geometry.nz * input_nz;
        const float input_area_ratio = geometry.area / input_area;
        const float tolerant_input_normal_min = input_normal_min - 1.0e-6f;
        if (!isfinite(input_dot) || !isfinite(input_area_ratio)
            || input_dot < tolerant_input_normal_min
            || input_area_ratio < input_area_min
            || input_area_ratio > input_area_max) {
            return false;
        }
    }
    return true;
}


__device__ void atomic_min_nonnegative(float* address, float value) {
    atomicMin(
        reinterpret_cast<unsigned int*>(address),
        __float_as_uint(fmaxf(value, 0.0f))
    );
}


template <typename index_t, bool Bisect>
__global__ void projection_face_kernel(
    const float* __restrict__ current_vertices,
    const float* __restrict__ displacement,
    const index_t* __restrict__ faces,
    const float* __restrict__ input_normals,
    const float* __restrict__ input_areas,
    const float* __restrict__ input_area_ratio_min,
    const float* __restrict__ input_area_ratio_max,
    const float* __restrict__ input_normal_dot_min,
    const float* __restrict__ alpha,
    int64_t face_count,
    float step_normal_min,
    float step_area_min,
    float step_area_max,
    float boundary_fraction,
    float fallback_shrink,
    const int* __restrict__ active_count,
    int* __restrict__ violation_count,
    float* __restrict__ next_alpha
) {
    const int64_t face_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (face_id >= face_count) return;
    if (active_count != nullptr && active_count[0] == 0) return;

    int64_t vertex_ids[3];
    float current_triangle[3][3];
    float scaled_displacement[3][3];
    float face_alpha[3];
#pragma unroll
    for (int local = 0; local < 3; ++local) {
        vertex_ids[local] = static_cast<int64_t>(
            faces[3 * face_id + local]
        );
        face_alpha[local] = alpha[vertex_ids[local]];
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            current_triangle[local][axis] =
                current_vertices[3 * vertex_ids[local] + axis];
            scaled_displacement[local][axis] = face_alpha[local]
                * displacement[3 * vertex_ids[local] + axis];
        }
    }
    const TriangleGeometry current_geometry = triangle_geometry(
        current_triangle
    );
    const float* input_normal = input_normals + 3 * face_id;
    const bool feasible = projection_feasible(
        current_triangle,
        scaled_displacement,
        1.0f,
        current_geometry,
        input_normal[0],
        input_normal[1],
        input_normal[2],
        input_areas[face_id],
        input_area_ratio_min[face_id],
        input_area_ratio_max[face_id],
        input_normal_dot_min[face_id],
        step_normal_min,
        step_area_min,
        step_area_max
    );
    if (feasible) return;
    atomicAdd(violation_count, 1);

    float safe_scale = fallback_shrink;
    if (Bisect) {
        float lower = 0.0f;
        float upper = 1.0f;
#pragma unroll
        for (int iteration = 0; iteration < 8; ++iteration) {
            const float middle = 0.5f * (lower + upper);
            if (projection_feasible(
                current_triangle,
                scaled_displacement,
                middle,
                current_geometry,
                input_normal[0],
                input_normal[1],
                input_normal[2],
                input_areas[face_id],
                input_area_ratio_min[face_id],
                input_area_ratio_max[face_id],
                input_normal_dot_min[face_id],
                step_normal_min,
                step_area_min,
                step_area_max
            )) {
                lower = middle;
            } else {
                upper = middle;
            }
        }
        safe_scale = lower * boundary_fraction;
    }
#pragma unroll
    for (int local = 0; local < 3; ++local) {
        atomic_min_nonnegative(
            next_alpha + vertex_ids[local],
            face_alpha[local] * safe_scale
        );
    }
}


template <typename index_t>
__global__ void projection_count_kernel(
    const float* __restrict__ current_vertices,
    const float* __restrict__ displacement,
    const index_t* __restrict__ faces,
    const float* __restrict__ input_normals,
    const float* __restrict__ input_areas,
    const float* __restrict__ input_area_ratio_min,
    const float* __restrict__ input_area_ratio_max,
    const float* __restrict__ input_normal_dot_min,
    const float* __restrict__ alpha,
    int64_t face_count,
    float step_normal_min,
    float step_area_min,
    float step_area_max,
    int* __restrict__ violation_count
) {
    const int64_t face_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (face_id >= face_count) return;
    float current_triangle[3][3];
    float scaled_displacement[3][3];
#pragma unroll
    for (int local = 0; local < 3; ++local) {
        const int64_t vertex_id = static_cast<int64_t>(
            faces[3 * face_id + local]
        );
        const float vertex_alpha = alpha[vertex_id];
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            current_triangle[local][axis] =
                current_vertices[3 * vertex_id + axis];
            scaled_displacement[local][axis] = vertex_alpha
                * displacement[3 * vertex_id + axis];
        }
    }
    const TriangleGeometry current_geometry = triangle_geometry(
        current_triangle
    );
    const float* input_normal = input_normals + 3 * face_id;
    if (!projection_feasible(
        current_triangle,
        scaled_displacement,
        1.0f,
        current_geometry,
        input_normal[0],
        input_normal[1],
        input_normal[2],
        input_areas[face_id],
        input_area_ratio_min[face_id],
        input_area_ratio_max[face_id],
        input_normal_dot_min[face_id],
        step_normal_min,
        step_area_min,
        step_area_max
    )) {
        atomicAdd(violation_count, 1);
    }
}


__global__ void projection_candidate_kernel(
    const float* __restrict__ current_vertices,
    const float* __restrict__ displacement,
    const int* __restrict__ final_violation_count,
    int64_t value_count,
    float* __restrict__ alpha,
    float* __restrict__ candidate
) {
    const int64_t value_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (value_id >= value_count) return;
    const int64_t vertex_id = value_id / 3;
    float vertex_alpha = alpha[vertex_id];
    if (final_violation_count[0] > 0) {
        vertex_alpha = 0.0f;
        alpha[vertex_id] = 0.0f;
    }
    candidate[value_id] = current_vertices[value_id]
        + vertex_alpha * displacement[value_id];
}


template <typename index_t>
__global__ void projection_freeze_violating_vertices_kernel(
    const float* __restrict__ current_vertices,
    const float* __restrict__ displacement,
    const index_t* __restrict__ faces,
    const float* __restrict__ input_normals,
    const float* __restrict__ input_areas,
    const float* __restrict__ input_area_ratio_min,
    const float* __restrict__ input_area_ratio_max,
    const float* __restrict__ input_normal_dot_min,
    const float* __restrict__ alpha,
    int64_t face_count,
    float step_normal_min,
    float step_area_min,
    float step_area_max,
    float violation_scale,
    const int* __restrict__ active_count,
    int* __restrict__ violation_count,
    float* __restrict__ next_alpha
) {
    const int64_t face_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (face_id >= face_count) return;
    if (active_count != nullptr && active_count[0] == 0) return;
    int64_t vertex_ids[3];
    float current_triangle[3][3];
    float scaled_displacement[3][3];
    float face_alpha[3];
#pragma unroll
    for (int local = 0; local < 3; ++local) {
        vertex_ids[local] = static_cast<int64_t>(faces[3 * face_id + local]);
        face_alpha[local] = alpha[vertex_ids[local]];
        atomic_min_nonnegative(
            next_alpha + vertex_ids[local], face_alpha[local]
        );
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            current_triangle[local][axis] =
                current_vertices[3 * vertex_ids[local] + axis];
            scaled_displacement[local][axis] = face_alpha[local]
                * displacement[3 * vertex_ids[local] + axis];
        }
    }
    const TriangleGeometry current_geometry = triangle_geometry(
        current_triangle
    );
    const float* input_normal = input_normals + 3 * face_id;
    if (projection_feasible(
        current_triangle,
        scaled_displacement,
        1.0f,
        current_geometry,
        input_normal[0],
        input_normal[1],
        input_normal[2],
        input_areas[face_id],
        input_area_ratio_min[face_id],
        input_area_ratio_max[face_id],
        input_normal_dot_min[face_id],
        step_normal_min,
        step_area_min,
        step_area_max
    )) return;
    atomicAdd(violation_count, 1);
#pragma unroll
    for (int local = 0; local < 3; ++local) {
        atomic_min_nonnegative(
            next_alpha + vertex_ids[local],
            face_alpha[local] * violation_scale
        );
    }
}


template <typename index_t>
__global__ void projection_extrema_kernel(
    const float* __restrict__ current_vertices,
    const float* __restrict__ candidate_vertices,
    const index_t* __restrict__ faces,
    const float* __restrict__ input_normals,
    const float* __restrict__ input_areas,
    int64_t face_count,
    float* __restrict__ partial
) {
    __shared__ float step_dot_min[BLOCK_SIZE];
    __shared__ float step_ratio_min[BLOCK_SIZE];
    __shared__ float step_ratio_max[BLOCK_SIZE];
    __shared__ float input_dot_min[BLOCK_SIZE];
    __shared__ float input_ratio_min[BLOCK_SIZE];
    __shared__ float input_ratio_max[BLOCK_SIZE];
    const int64_t face_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float local_step_dot_min = INFINITY;
    float local_step_ratio_min = INFINITY;
    float local_step_ratio_max = -INFINITY;
    float local_input_dot_min = INFINITY;
    float local_input_ratio_min = INFINITY;
    float local_input_ratio_max = -INFINITY;
    if (face_id < face_count) {
        float current_triangle[3][3];
        float candidate_triangle[3][3];
#pragma unroll
        for (int local = 0; local < 3; ++local) {
            const int64_t vertex_id = static_cast<int64_t>(
                faces[3 * face_id + local]
            );
#pragma unroll
            for (int axis = 0; axis < 3; ++axis) {
                current_triangle[local][axis] =
                    current_vertices[3 * vertex_id + axis];
                candidate_triangle[local][axis] =
                    candidate_vertices[3 * vertex_id + axis];
            }
        }
        const TriangleGeometry current_geometry = triangle_geometry(
            current_triangle
        );
        const TriangleGeometry candidate_geometry = triangle_geometry(
            candidate_triangle
        );
        if (current_geometry.valid) {
            local_step_dot_min =
                candidate_geometry.nx * current_geometry.nx
                + candidate_geometry.ny * current_geometry.ny
                + candidate_geometry.nz * current_geometry.nz;
            const float ratio = candidate_geometry.area / current_geometry.area;
            local_step_ratio_min = ratio;
            local_step_ratio_max = ratio;
        }
        const float input_area = input_areas[face_id];
        const float* input_normal = input_normals + 3 * face_id;
        const bool input_valid = isfinite(input_area)
            && input_area > 1.0e-20f
            && isfinite(input_normal[0])
            && isfinite(input_normal[1])
            && isfinite(input_normal[2]);
        if (input_valid) {
            local_input_dot_min =
                candidate_geometry.nx * input_normal[0]
                + candidate_geometry.ny * input_normal[1]
                + candidate_geometry.nz * input_normal[2];
            const float ratio = candidate_geometry.area / input_area;
            local_input_ratio_min = ratio;
            local_input_ratio_max = ratio;
        }
    }
    step_dot_min[threadIdx.x] = local_step_dot_min;
    step_ratio_min[threadIdx.x] = local_step_ratio_min;
    step_ratio_max[threadIdx.x] = local_step_ratio_max;
    input_dot_min[threadIdx.x] = local_input_dot_min;
    input_ratio_min[threadIdx.x] = local_input_ratio_min;
    input_ratio_max[threadIdx.x] = local_input_ratio_max;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            step_dot_min[threadIdx.x] = fminf(
                step_dot_min[threadIdx.x], step_dot_min[threadIdx.x + stride]
            );
            step_ratio_min[threadIdx.x] = fminf(
                step_ratio_min[threadIdx.x],
                step_ratio_min[threadIdx.x + stride]
            );
            step_ratio_max[threadIdx.x] = fmaxf(
                step_ratio_max[threadIdx.x],
                step_ratio_max[threadIdx.x + stride]
            );
            input_dot_min[threadIdx.x] = fminf(
                input_dot_min[threadIdx.x], input_dot_min[threadIdx.x + stride]
            );
            input_ratio_min[threadIdx.x] = fminf(
                input_ratio_min[threadIdx.x],
                input_ratio_min[threadIdx.x + stride]
            );
            input_ratio_max[threadIdx.x] = fmaxf(
                input_ratio_max[threadIdx.x],
                input_ratio_max[threadIdx.x + stride]
            );
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float* output = partial + 6 * blockIdx.x;
        output[0] = step_dot_min[0];
        output[1] = step_ratio_min[0];
        output[2] = step_ratio_max[0];
        output[3] = input_dot_min[0];
        output[4] = input_ratio_min[0];
        output[5] = input_ratio_max[0];
    }
}


template <typename index_t>
__global__ void gradient_face_terms_kernel(
    const float* __restrict__ vertices,
    const index_t* __restrict__ faces,
    const float* __restrict__ target_normals,
    const float* __restrict__ face_weights,
    const float* __restrict__ gradients,
    const bool* __restrict__ sd_valid,
    const float* __restrict__ face_area,
    int64_t face_count,
    float epsilon,
    float sd_weight,
    float* __restrict__ vertex_gradient,
    float* __restrict__ edge_1,
    float* __restrict__ edge_2,
    float* __restrict__ normals,
    float* __restrict__ double_area,
    float* __restrict__ gn_weights,
    bool* __restrict__ face_valid
) {
    const int64_t face_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (face_id >= face_count) return;
    const int64_t vertex_ids[3] = {
        static_cast<int64_t>(faces[3 * face_id]),
        static_cast<int64_t>(faces[3 * face_id + 1]),
        static_cast<int64_t>(faces[3 * face_id + 2])
    };
    float triangle[3][3];
#pragma unroll
    for (int local = 0; local < 3; ++local) {
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            triangle[local][axis] = vertices[3 * vertex_ids[local] + axis];
        }
    }
    float* first_edge = edge_1 + 3 * face_id;
    float* second_edge = edge_2 + 3 * face_id;
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        first_edge[axis] = triangle[1][axis] - triangle[0][axis];
        second_edge[axis] = triangle[2][axis] - triangle[0][axis];
    }
    const float cx = first_edge[1] * second_edge[2]
        - first_edge[2] * second_edge[1];
    const float cy = first_edge[2] * second_edge[0]
        - first_edge[0] * second_edge[2];
    const float cz = first_edge[0] * second_edge[1]
        - first_edge[1] * second_edge[0];
    const float area2 = sqrtf(cx * cx + cy * cy + cz * cz);
    const bool normal_valid = isfinite(area2) && area2 > 1.0e-20f;
    double_area[face_id] = area2;
    face_valid[face_id] = normal_valid;
    float face_gradient[3][3] = {};
    float normal[3] = {};
    if (normal_valid) {
        const float inverse_area2 = 1.0f / fmaxf(area2, 1.0e-30f);
        normal[0] = cx * inverse_area2;
        normal[1] = cy * inverse_area2;
        normal[2] = cz * inverse_area2;
        const float* target = target_normals + 3 * face_id;
        const float residual[3] = {
            normal[0] - target[0],
            normal[1] - target[1],
            normal[2] - target[2]
        };
        const float robust_norm = sqrtf(
            residual[0] * residual[0]
            + residual[1] * residual[1]
            + residual[2] * residual[2]
            + epsilon * epsilon
        );
        const float gn_weight = face_weights[face_id]
            / fmaxf(robust_norm, 1.0e-30f);
        gn_weights[face_id] = gn_weight;
        float adjoint[3] = {
            gn_weight * residual[0],
            gn_weight * residual[1],
            gn_weight * residual[2]
        };
        const float normal_component =
            normal[0] * adjoint[0]
            + normal[1] * adjoint[1]
            + normal[2] * adjoint[2];
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            adjoint[axis] = (
                adjoint[axis] - normal[axis] * normal_component
            ) * inverse_area2;
        }
        const float gradient_1[3] = {
            second_edge[1] * adjoint[2] - second_edge[2] * adjoint[1],
            second_edge[2] * adjoint[0] - second_edge[0] * adjoint[2],
            second_edge[0] * adjoint[1] - second_edge[1] * adjoint[0]
        };
        const float gradient_2[3] = {
            adjoint[1] * first_edge[2] - adjoint[2] * first_edge[1],
            adjoint[2] * first_edge[0] - adjoint[0] * first_edge[2],
            adjoint[0] * first_edge[1] - adjoint[1] * first_edge[0]
        };
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            face_gradient[0][axis] = -gradient_1[axis] - gradient_2[axis];
            face_gradient[1][axis] = gradient_1[axis];
            face_gradient[2][axis] = gradient_2[axis];
        }
    } else {
        gn_weights[face_id] = 0.0f;
    }
    normals[3 * face_id] = normal[0];
    normals[3 * face_id + 1] = normal[1];
    normals[3 * face_id + 2] = normal[2];

    if (sd_valid[face_id] && sd_weight > 0.0f) {
        const float* face_gradients = gradients + 6 * face_id;
        float jacobian_0[3];
        float jacobian_1[3];
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            jacobian_0[axis] =
                first_edge[axis] * face_gradients[2]
                + second_edge[axis] * face_gradients[4];
            jacobian_1[axis] =
                first_edge[axis] * face_gradients[3]
                + second_edge[axis] * face_gradients[5];
        }
        const float c00 =
            jacobian_0[0] * jacobian_0[0]
            + jacobian_0[1] * jacobian_0[1]
            + jacobian_0[2] * jacobian_0[2];
        const float c01 =
            jacobian_0[0] * jacobian_1[0]
            + jacobian_0[1] * jacobian_1[1]
            + jacobian_0[2] * jacobian_1[2];
        const float c11 =
            jacobian_1[0] * jacobian_1[0]
            + jacobian_1[1] * jacobian_1[1]
            + jacobian_1[2] * jacobian_1[2];
        const float trace = c00 + c11;
        const float raw_determinant = c00 * c11 - c01 * c01;
        const float determinant = fmaxf(raw_determinant, 1.0e-12f);
        const float raw_energy = trace + trace / determinant - 4.0f;
        if (raw_energy > 0.0f) {
            const float inverse_determinant = 1.0f / determinant;
            float derivative_00 = 1.0f + inverse_determinant;
            float derivative_11 = derivative_00;
            float derivative_01 = 0.0f;
            if (raw_determinant > 1.0e-12f) {
                const float determinant_factor = trace
                    * inverse_determinant * inverse_determinant;
                derivative_00 -= determinant_factor * c11;
                derivative_11 -= determinant_factor * c00;
                derivative_01 = 2.0f * determinant_factor * c01;
            }
            const float scale = sd_weight * face_area[face_id];
#pragma unroll
            for (int axis = 0; axis < 3; ++axis) {
                const float jacobian_gradient_0 =
                    2.0f * derivative_00 * jacobian_0[axis]
                    + derivative_01 * jacobian_1[axis];
                const float jacobian_gradient_1 =
                    derivative_01 * jacobian_0[axis]
                    + 2.0f * derivative_11 * jacobian_1[axis];
#pragma unroll
                for (int local = 0; local < 3; ++local) {
                    face_gradient[local][axis] += scale * (
                        face_gradients[2 * local] * jacobian_gradient_0
                        + face_gradients[2 * local + 1] * jacobian_gradient_1
                    );
                }
            }
        }
    }
#pragma unroll
    for (int local = 0; local < 3; ++local) {
#pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            atomicAdd(
                vertex_gradient + 3 * vertex_ids[local] + axis,
                face_gradient[local][axis]
            );
        }
    }
}


__global__ void gradient_damping_kernel(
    const float* __restrict__ vertices,
    const float* __restrict__ reference_vertices,
    const float* __restrict__ damping_weights,
    int64_t value_count,
    float* __restrict__ gradient
) {
    const int64_t value_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (value_id >= value_count) return;
    gradient[value_id] += 2.0f * damping_weights[value_id / 3]
        * (vertices[value_id] - reference_vertices[value_id]);
}


template <typename index_t>
__global__ void energy_from_frame_face_kernel(
    const float* __restrict__ vertices,
    const index_t* __restrict__ faces,
    const float* __restrict__ target_normals,
    const float* __restrict__ face_weights,
    const float* __restrict__ reference_frame,
    const bool* __restrict__ reference_valid,
    const float* __restrict__ face_area,
    int64_t face_count,
    float epsilon,
    float* __restrict__ partial
) {
    __shared__ float normal_values[BLOCK_SIZE];
    __shared__ float sd_values[BLOCK_SIZE];
    const int64_t face_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float normal_value = 0.0f;
    float sd_value = 0.0f;
    if (face_id < face_count) {
        const int64_t i0 = static_cast<int64_t>(faces[3 * face_id]);
        const int64_t i1 = static_cast<int64_t>(faces[3 * face_id + 1]);
        const int64_t i2 = static_cast<int64_t>(faces[3 * face_id + 2]);
        const float* v0 = vertices + 3 * i0;
        const float* v1 = vertices + 3 * i1;
        const float* v2 = vertices + 3 * i2;
        const float e1x = v1[0] - v0[0];
        const float e1y = v1[1] - v0[1];
        const float e1z = v1[2] - v0[2];
        const float e2x = v2[0] - v0[0];
        const float e2y = v2[1] - v0[1];
        const float e2z = v2[2] - v0[2];
        const float cx = e1y * e2z - e1z * e2y;
        const float cy = e1z * e2x - e1x * e2z;
        const float cz = e1x * e2y - e1y * e2x;
        const float area2 = sqrtf(cx * cx + cy * cy + cz * cz);
        if (isfinite(area2) && area2 > 1.0e-20f) {
            const float inverse_area2 = 1.0f / fmaxf(area2, 1.0e-30f);
            const float* target = target_normals + 3 * face_id;
            const float rx = cx * inverse_area2 - target[0];
            const float ry = cy * inverse_area2 - target[1];
            const float rz = cz * inverse_area2 - target[2];
            normal_value = face_weights[face_id] * (
                sqrtf(rx * rx + ry * ry + rz * rz + epsilon * epsilon)
                - epsilon
            );
        }
        if (reference_valid[face_id]) {
            const float* frame = reference_frame + 3 * face_id;
            const float inverse_x = 1.0f / frame[0];
            const float inverse_y = 1.0f / frame[2];
            const float j0x = e1x * inverse_x;
            const float j0y = e1y * inverse_x;
            const float j0z = e1z * inverse_x;
            const float j1x = (e2x - j0x * frame[1]) * inverse_y;
            const float j1y = (e2y - j0y * frame[1]) * inverse_y;
            const float j1z = (e2z - j0z * frame[1]) * inverse_y;
            const float c00 = j0x * j0x + j0y * j0y + j0z * j0z;
            const float c01 = j0x * j1x + j0y * j1y + j0z * j1z;
            const float c11 = j1x * j1x + j1y * j1y + j1z * j1z;
            const float trace = c00 + c11;
            const float determinant = fmaxf(
                c00 * c11 - c01 * c01, 1.0e-12f
            );
            sd_value = face_area[face_id] * fmaxf(
                trace + trace / determinant - 4.0f, 0.0f
            );
        }
    }
    normal_values[threadIdx.x] = normal_value;
    sd_values[threadIdx.x] = sd_value;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            normal_values[threadIdx.x] += normal_values[threadIdx.x + stride];
            sd_values[threadIdx.x] += sd_values[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[2 * blockIdx.x] = normal_values[0];
        partial[2 * blockIdx.x + 1] = sd_values[0];
    }
}


__global__ void energy_damping_partial_kernel(
    const float* __restrict__ vertices,
    const float* __restrict__ reference_vertices,
    const float* __restrict__ damping_weights,
    int64_t vertex_count,
    float* __restrict__ partial
) {
    __shared__ float values[BLOCK_SIZE];
    const int64_t vertex_id =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    float value = 0.0f;
    if (vertex_id < vertex_count) {
        const float dx = vertices[3 * vertex_id]
            - reference_vertices[3 * vertex_id];
        const float dy = vertices[3 * vertex_id + 1]
            - reference_vertices[3 * vertex_id + 1];
        const float dz = vertices[3 * vertex_id + 2]
            - reference_vertices[3 * vertex_id + 2];
        value = damping_weights[vertex_id]
            * (dx * dx + dy * dy + dz * dz);
    }
    values[threadIdx.x] = value;
    __syncthreads();
    for (int stride = BLOCK_SIZE / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            values[threadIdx.x] += values[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = values[0];
    }
}


}  // namespace


std::vector<torch::Tensor> unbake_gn_face_terms_cuda(
    const torch::Tensor& vertices,
    const torch::Tensor& faces,
    const torch::Tensor& target_normals,
    const torch::Tensor& face_weights,
    double l1_epsilon
) {
    check_cuda_float_tensor(vertices, "vertices", 2);
    check_cuda_float_tensor(target_normals, "target_normals", 2);
    check_cuda_float_tensor(face_weights, "face_weights", 1);
    TORCH_CHECK(vertices.size(1) == 3, "vertices must have shape (V, 3)");
    TORCH_CHECK(faces.is_cuda(), "faces must be on CUDA");
    TORCH_CHECK(faces.is_contiguous(), "faces must be contiguous");
    TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3,
                "faces must have shape (F, 3)");
    TORCH_CHECK(
        faces.scalar_type() == torch::kInt32
        || faces.scalar_type() == torch::kInt64,
        "faces must be int32 or int64"
    );
    const int64_t face_count = faces.size(0);
    TORCH_CHECK(target_normals.size(0) == face_count
                && target_normals.size(1) == 3,
                "target_normals must have shape (F, 3)");
    TORCH_CHECK(face_weights.size(0) == face_count,
                "face_weights must have shape (F)");
    TORCH_CHECK(vertices.device() == faces.device()
                && vertices.device() == target_normals.device()
                && vertices.device() == face_weights.device(),
                "all inputs must be on the same CUDA device");
    TORCH_CHECK(l1_epsilon > 0.0, "l1_epsilon must be positive");

    c10::cuda::CUDAGuard device_guard(vertices.device());
    auto float_options = vertices.options();
    auto bool_options = vertices.options().dtype(torch::kBool);
    auto edge_1 = torch::empty({face_count, 3}, float_options);
    auto edge_2 = torch::empty({face_count, 3}, float_options);
    auto normals = torch::empty({face_count, 3}, float_options);
    auto double_area = torch::empty({face_count}, float_options);
    auto gn_weights = torch::empty({face_count}, float_options);
    auto energy = torch::empty({face_count}, float_options);
    auto valid = torch::empty({face_count}, bool_options);
    if (face_count == 0) {
        return {
            edge_1, edge_2, normals, double_area,
            gn_weights, energy, valid
        };
    }

    const int blocks = static_cast<int>(
        (face_count + BLOCK_SIZE - 1) / BLOCK_SIZE
    );
    const float epsilon = static_cast<float>(l1_epsilon);
    AT_DISPATCH_INDEX_TYPES(
        faces.scalar_type(), "unbake_gn_face_terms_cuda", [&] {
            face_terms_kernel<index_t><<<
                blocks, BLOCK_SIZE, 0, current_stream()
            >>>(
                vertices.data_ptr<float>(),
                faces.data_ptr<index_t>(),
                target_normals.data_ptr<float>(),
                face_weights.data_ptr<float>(),
                face_count,
                epsilon,
                edge_1.data_ptr<float>(),
                edge_2.data_ptr<float>(),
                normals.data_ptr<float>(),
                double_area.data_ptr<float>(),
                gn_weights.data_ptr<float>(),
                energy.data_ptr<float>(),
                valid.data_ptr<bool>()
            );
        }
    );
    CUDA_CHECK(cudaGetLastError());
    return {
        edge_1, edge_2, normals, double_area,
        gn_weights, energy, valid
    };
}


torch::Tensor unbake_gn_sd_metric_cuda(
    const torch::Tensor& current,
    const torch::Tensor& gradients,
    const torch::Tensor& valid,
    double weight
) {
    check_cuda_float_tensor(current, "current", 3);
    check_cuda_float_tensor(gradients, "gradients", 3);
    TORCH_CHECK(current.size(1) == 3 && current.size(2) == 3,
                "current must have shape (F, 3, 3)");
    const int64_t face_count = current.size(0);
    TORCH_CHECK(gradients.sizes() == torch::IntArrayRef({face_count, 3, 2}),
                "gradients must have shape (F, 3, 2)");
    TORCH_CHECK(valid.is_cuda() && valid.is_contiguous(),
                "valid must be contiguous and on CUDA");
    TORCH_CHECK(valid.scalar_type() == torch::kBool
                && valid.dim() == 1 && valid.size(0) == face_count,
                "valid must have shape (F) and bool dtype");
    TORCH_CHECK(current.device() == gradients.device()
                && current.device() == valid.device(),
                "all inputs must be on the same CUDA device");
    TORCH_CHECK(weight >= 0.0, "weight must be nonnegative");

    c10::cuda::CUDAGuard device_guard(current.device());
    auto metric = torch::empty({face_count, 2, 2}, current.options());
    if (face_count == 0) {
        return metric;
    }
    const int blocks = static_cast<int>(
        (face_count + BLOCK_SIZE - 1) / BLOCK_SIZE
    );
    sd_metric_kernel<<<blocks, BLOCK_SIZE, 0, current_stream()>>>(
        current.data_ptr<float>(),
        gradients.data_ptr<float>(),
        valid.data_ptr<bool>(),
        face_count,
        static_cast<float>(weight),
        metric.data_ptr<float>()
    );
    CUDA_CHECK(cudaGetLastError());
    return metric;
}


std::vector<torch::Tensor> unbake_gn_gradient_face_terms_cuda(
    const torch::Tensor& vertices,
    const torch::Tensor& reference_vertices,
    const torch::Tensor& faces,
    const torch::Tensor& target_normals,
    const torch::Tensor& face_weights,
    const torch::Tensor& gradients,
    const torch::Tensor& sd_valid,
    const torch::Tensor& face_area,
    const torch::Tensor& damping_weights,
    double l1_epsilon,
    double sd_weight
) {
    check_cuda_float_tensor(vertices, "vertices", 2);
    check_cuda_float_tensor(reference_vertices, "reference_vertices", 2);
    check_cuda_float_tensor(target_normals, "target_normals", 2);
    check_cuda_float_tensor(face_weights, "face_weights", 1);
    check_cuda_float_tensor(gradients, "gradients", 3);
    check_cuda_float_tensor(face_area, "face_area", 1);
    check_cuda_float_tensor(damping_weights, "damping_weights", 1);
    TORCH_CHECK(vertices.size(1) == 3, "vertices must have shape (V, 3)");
    TORCH_CHECK(reference_vertices.sizes() == vertices.sizes(),
                "reference_vertices must have shape (V, 3)");
    TORCH_CHECK(faces.is_cuda() && faces.is_contiguous(),
                "faces must be contiguous and on CUDA");
    TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3,
                "faces must have shape (F, 3)");
    TORCH_CHECK(faces.scalar_type() == torch::kInt32
                || faces.scalar_type() == torch::kInt64,
                "faces must be int32 or int64");
    const int64_t face_count = faces.size(0);
    const int64_t vertex_count = vertices.size(0);
    TORCH_CHECK(target_normals.sizes() == torch::IntArrayRef({face_count, 3}),
                "target_normals must have shape (F, 3)");
    TORCH_CHECK(face_weights.size(0) == face_count
                && face_area.size(0) == face_count,
                "face weights and areas must have shape (F)");
    TORCH_CHECK(gradients.sizes() == torch::IntArrayRef({face_count, 3, 2}),
                "gradients must have shape (F, 3, 2)");
    TORCH_CHECK(sd_valid.is_cuda() && sd_valid.is_contiguous()
                && sd_valid.scalar_type() == torch::kBool
                && sd_valid.dim() == 1 && sd_valid.size(0) == face_count,
                "sd_valid must have shape (F) and bool dtype");
    TORCH_CHECK(damping_weights.size(0) == vertex_count,
                "damping_weights must have shape (V)");
    TORCH_CHECK(vertices.device() == reference_vertices.device()
                && vertices.device() == faces.device()
                && vertices.device() == target_normals.device()
                && vertices.device() == face_weights.device()
                && vertices.device() == gradients.device()
                && vertices.device() == sd_valid.device()
                && vertices.device() == face_area.device()
                && vertices.device() == damping_weights.device(),
                "all inputs must be on the same CUDA device");
    TORCH_CHECK(l1_epsilon > 0.0, "l1_epsilon must be positive");
    TORCH_CHECK(sd_weight >= 0.0, "sd_weight must be nonnegative");

    c10::cuda::CUDAGuard device_guard(vertices.device());
    auto gradient = torch::zeros_like(vertices);
    auto edge_1 = torch::empty({face_count, 3}, vertices.options());
    auto edge_2 = torch::empty({face_count, 3}, vertices.options());
    auto normals = torch::empty({face_count, 3}, vertices.options());
    auto double_area = torch::empty({face_count}, vertices.options());
    auto gn_weights = torch::empty({face_count}, vertices.options());
    auto valid = torch::empty(
        {face_count}, vertices.options().dtype(torch::kBool)
    );
    if (face_count > 0) {
        const int blocks = static_cast<int>(
            (face_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        AT_DISPATCH_INDEX_TYPES(
            faces.scalar_type(), "unbake_gn_gradient_face_terms_cuda", [&] {
                gradient_face_terms_kernel<index_t><<<
                    blocks, BLOCK_SIZE, 0, current_stream()
                >>>(
                    vertices.data_ptr<float>(),
                    faces.data_ptr<index_t>(),
                    target_normals.data_ptr<float>(),
                    face_weights.data_ptr<float>(),
                    gradients.data_ptr<float>(),
                    sd_valid.data_ptr<bool>(),
                    face_area.data_ptr<float>(),
                    face_count,
                    static_cast<float>(l1_epsilon),
                    static_cast<float>(sd_weight),
                    gradient.data_ptr<float>(),
                    edge_1.data_ptr<float>(),
                    edge_2.data_ptr<float>(),
                    normals.data_ptr<float>(),
                    double_area.data_ptr<float>(),
                    gn_weights.data_ptr<float>(),
                    valid.data_ptr<bool>()
                );
            }
        );
    }
    const int64_t value_count = vertices.numel();
    if (value_count > 0) {
        const int blocks = static_cast<int>(
            (value_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        gradient_damping_kernel<<<blocks, BLOCK_SIZE, 0, current_stream()>>>(
            vertices.data_ptr<float>(),
            reference_vertices.data_ptr<float>(),
            damping_weights.data_ptr<float>(),
            value_count,
            gradient.data_ptr<float>()
        );
    }
    CUDA_CHECK(cudaGetLastError());
    return {
        gradient, edge_1, edge_2, normals,
        double_area, gn_weights, valid
    };
}


torch::Tensor unbake_gn_energy_from_frame_cuda(
    const torch::Tensor& vertices,
    const torch::Tensor& reference_vertices,
    const torch::Tensor& faces,
    const torch::Tensor& target_normals,
    const torch::Tensor& face_weights,
    const torch::Tensor& reference_frame,
    const torch::Tensor& reference_valid,
    const torch::Tensor& face_area,
    const torch::Tensor& damping_weights,
    double l1_epsilon
) {
    check_cuda_float_tensor(vertices, "vertices", 2);
    check_cuda_float_tensor(reference_vertices, "reference_vertices", 2);
    check_cuda_float_tensor(target_normals, "target_normals", 2);
    check_cuda_float_tensor(face_weights, "face_weights", 1);
    check_cuda_float_tensor(reference_frame, "reference_frame", 2);
    check_cuda_float_tensor(face_area, "face_area", 1);
    check_cuda_float_tensor(damping_weights, "damping_weights", 1);
    TORCH_CHECK(vertices.size(1) == 3, "vertices must have shape (V, 3)");
    TORCH_CHECK(reference_vertices.sizes() == vertices.sizes(),
                "reference_vertices must have shape (V, 3)");
    TORCH_CHECK(faces.is_cuda() && faces.is_contiguous()
                && faces.dim() == 2 && faces.size(1) == 3,
                "faces must be contiguous CUDA with shape (F, 3)");
    TORCH_CHECK(faces.scalar_type() == torch::kInt32
                || faces.scalar_type() == torch::kInt64,
                "faces must be int32 or int64");
    const int64_t face_count = faces.size(0);
    const int64_t vertex_count = vertices.size(0);
    TORCH_CHECK(target_normals.sizes() == torch::IntArrayRef({face_count, 3})
                && reference_frame.sizes() == torch::IntArrayRef({face_count, 3}),
                "target_normals and reference_frame must have shape (F, 3)");
    TORCH_CHECK(face_weights.size(0) == face_count
                && face_area.size(0) == face_count,
                "face scalars must have shape (F)");
    TORCH_CHECK(reference_valid.is_cuda() && reference_valid.is_contiguous()
                && reference_valid.scalar_type() == torch::kBool
                && reference_valid.dim() == 1
                && reference_valid.size(0) == face_count,
                "reference_valid must have shape (F) and bool dtype");
    TORCH_CHECK(damping_weights.size(0) == vertex_count,
                "damping_weights must have shape (V)");
    TORCH_CHECK(vertices.device() == reference_vertices.device()
                && vertices.device() == faces.device()
                && vertices.device() == target_normals.device()
                && vertices.device() == face_weights.device()
                && vertices.device() == reference_frame.device()
                && vertices.device() == reference_valid.device()
                && vertices.device() == face_area.device()
                && vertices.device() == damping_weights.device(),
                "all inputs must be on the same CUDA device");
    TORCH_CHECK(l1_epsilon > 0.0, "l1_epsilon must be positive");

    c10::cuda::CUDAGuard device_guard(vertices.device());
    const int face_blocks = static_cast<int>(
        (face_count + BLOCK_SIZE - 1) / BLOCK_SIZE
    );
    const int vertex_blocks = static_cast<int>(
        (vertex_count + BLOCK_SIZE - 1) / BLOCK_SIZE
    );
    auto face_partial = torch::empty({face_blocks, 2}, vertices.options());
    auto damping_partial = torch::empty({vertex_blocks}, vertices.options());
    if (face_count > 0) {
        AT_DISPATCH_INDEX_TYPES(
            faces.scalar_type(), "unbake_gn_energy_from_frame_cuda", [&] {
                energy_from_frame_face_kernel<index_t><<<
                    face_blocks, BLOCK_SIZE, 0, current_stream()
                >>>(
                    vertices.data_ptr<float>(),
                    faces.data_ptr<index_t>(),
                    target_normals.data_ptr<float>(),
                    face_weights.data_ptr<float>(),
                    reference_frame.data_ptr<float>(),
                    reference_valid.data_ptr<bool>(),
                    face_area.data_ptr<float>(),
                    face_count,
                    static_cast<float>(l1_epsilon),
                    face_partial.data_ptr<float>()
                );
            }
        );
    }
    if (vertex_count > 0) {
        energy_damping_partial_kernel<<<
            vertex_blocks, BLOCK_SIZE, 0, current_stream()
        >>>(
            vertices.data_ptr<float>(),
            reference_vertices.data_ptr<float>(),
            damping_weights.data_ptr<float>(),
            vertex_count,
            damping_partial.data_ptr<float>()
        );
    }
    CUDA_CHECK(cudaGetLastError());
    auto face_energy = face_partial.sum(0);
    return torch::cat({face_energy, damping_partial.sum().view({1})});
}


torch::Tensor unbake_gn_hessian_apply_cuda(
    const torch::Tensor& direction,
    const torch::Tensor& faces,
    const torch::Tensor& edge_1,
    const torch::Tensor& edge_2,
    const torch::Tensor& normals,
    const torch::Tensor& double_area,
    const torch::Tensor& normal_weights,
    const torch::Tensor& gradients,
    const torch::Tensor& sd_metric,
    const torch::Tensor& face_area,
    const torch::Tensor& damping_weights,
    double tikhonov
) {
    check_cuda_float_tensor(direction, "direction", 2);
    check_cuda_float_tensor(edge_1, "edge_1", 2);
    check_cuda_float_tensor(edge_2, "edge_2", 2);
    check_cuda_float_tensor(normals, "normals", 2);
    check_cuda_float_tensor(double_area, "double_area", 1);
    check_cuda_float_tensor(normal_weights, "normal_weights", 1);
    check_cuda_float_tensor(gradients, "gradients", 3);
    check_cuda_float_tensor(sd_metric, "sd_metric", 3);
    check_cuda_float_tensor(face_area, "face_area", 1);
    check_cuda_float_tensor(damping_weights, "damping_weights", 1);
    TORCH_CHECK(direction.size(1) == 3, "direction must have shape (V, 3)");
    TORCH_CHECK(faces.is_cuda() && faces.is_contiguous(),
                "faces must be contiguous and on CUDA");
    TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3,
                "faces must have shape (F, 3)");
    TORCH_CHECK(faces.scalar_type() == torch::kInt32
                || faces.scalar_type() == torch::kInt64,
                "faces must be int32 or int64");
    const int64_t face_count = faces.size(0);
    const int64_t vertex_count = direction.size(0);
    TORCH_CHECK(edge_1.sizes() == torch::IntArrayRef({face_count, 3})
                && edge_2.sizes() == torch::IntArrayRef({face_count, 3})
                && normals.sizes() == torch::IntArrayRef({face_count, 3}),
                "face vectors must have shape (F, 3)");
    TORCH_CHECK(double_area.size(0) == face_count
                && normal_weights.size(0) == face_count
                && face_area.size(0) == face_count,
                "face scalars must have shape (F)");
    TORCH_CHECK(gradients.size(0) == face_count
                && gradients.size(1) == 3 && gradients.size(2) == 2,
                "gradients must have shape (F, 3, 2)");
    TORCH_CHECK(sd_metric.size(0) == face_count
                && sd_metric.size(1) == 2 && sd_metric.size(2) == 2,
                "sd_metric must have shape (F, 2, 2)");
    TORCH_CHECK(damping_weights.size(0) == vertex_count,
                "damping_weights must have shape (V)");
    TORCH_CHECK(direction.device() == faces.device()
                && direction.device() == edge_1.device()
                && direction.device() == edge_2.device()
                && direction.device() == normals.device()
                && direction.device() == double_area.device()
                && direction.device() == normal_weights.device()
                && direction.device() == gradients.device()
                && direction.device() == sd_metric.device()
                && direction.device() == face_area.device()
                && direction.device() == damping_weights.device(),
                "all inputs must be on the same CUDA device");

    c10::cuda::CUDAGuard device_guard(direction.device());
    auto result = torch::zeros_like(direction);
    launch_hessian(
        direction, faces, edge_1, edge_2, normals, double_area,
        normal_weights, gradients, sd_metric, face_area, damping_weights,
        static_cast<float>(tikhonov), result
    );
    CUDA_CHECK(cudaGetLastError());
    return result;
}


torch::Tensor unbake_gn_jacobi_cuda(
    const torch::Tensor& faces,
    const torch::Tensor& edge_1,
    const torch::Tensor& edge_2,
    const torch::Tensor& double_area,
    const torch::Tensor& normal_weights,
    const torch::Tensor& gradients,
    const torch::Tensor& sd_metric,
    const torch::Tensor& face_area,
    const torch::Tensor& damping_weights,
    double tikhonov
) {
    check_cuda_float_tensor(edge_1, "edge_1", 2);
    check_cuda_float_tensor(edge_2, "edge_2", 2);
    check_cuda_float_tensor(double_area, "double_area", 1);
    check_cuda_float_tensor(normal_weights, "normal_weights", 1);
    check_cuda_float_tensor(gradients, "gradients", 3);
    check_cuda_float_tensor(sd_metric, "sd_metric", 3);
    check_cuda_float_tensor(face_area, "face_area", 1);
    check_cuda_float_tensor(damping_weights, "damping_weights", 1);
    TORCH_CHECK(faces.is_cuda() && faces.is_contiguous(),
                "faces must be contiguous and on CUDA");
    TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3,
                "faces must have shape (F, 3)");
    TORCH_CHECK(faces.scalar_type() == torch::kInt32
                || faces.scalar_type() == torch::kInt64,
                "faces must be int32 or int64");
    const int64_t face_count = faces.size(0);
    const int64_t vertex_count = damping_weights.size(0);
    TORCH_CHECK(edge_1.sizes() == torch::IntArrayRef({face_count, 3})
                && edge_2.sizes() == torch::IntArrayRef({face_count, 3}),
                "edge vectors must have shape (F, 3)");
    TORCH_CHECK(double_area.size(0) == face_count
                && normal_weights.size(0) == face_count
                && face_area.size(0) == face_count,
                "face scalars must have shape (F)");
    TORCH_CHECK(gradients.size(0) == face_count
                && gradients.size(1) == 3 && gradients.size(2) == 2,
                "gradients must have shape (F, 3, 2)");
    TORCH_CHECK(sd_metric.size(0) == face_count
                && sd_metric.size(1) == 2 && sd_metric.size(2) == 2,
                "sd_metric must have shape (F, 2, 2)");
    TORCH_CHECK(faces.device() == edge_1.device()
                && faces.device() == edge_2.device()
                && faces.device() == double_area.device()
                && faces.device() == normal_weights.device()
                && faces.device() == gradients.device()
                && faces.device() == sd_metric.device()
                && faces.device() == face_area.device()
                && faces.device() == damping_weights.device(),
                "all inputs must be on the same CUDA device");

    c10::cuda::CUDAGuard device_guard(faces.device());
    auto inverse_diagonal = torch::zeros(
        {vertex_count}, damping_weights.options()
    );
    if (face_count > 0) {
        const int blocks = static_cast<int>(
            (face_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        AT_DISPATCH_INDEX_TYPES(
            faces.scalar_type(), "unbake_gn_jacobi_cuda", [&] {
                jacobi_face_kernel<index_t><<<
                    blocks, BLOCK_SIZE, 0, current_stream()
                >>>(
                    faces.data_ptr<index_t>(),
                    edge_1.data_ptr<float>(),
                    edge_2.data_ptr<float>(),
                    double_area.data_ptr<float>(),
                    normal_weights.data_ptr<float>(),
                    gradients.data_ptr<float>(),
                    sd_metric.data_ptr<float>(),
                    face_area.data_ptr<float>(),
                    face_count,
                    inverse_diagonal.data_ptr<float>()
                );
            }
        );
    }
    if (vertex_count > 0) {
        const int blocks = static_cast<int>(
            (vertex_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        jacobi_vertex_kernel<<<blocks, BLOCK_SIZE, 0, current_stream()>>>(
            damping_weights.data_ptr<float>(),
            vertex_count,
            static_cast<float>(tikhonov),
            inverse_diagonal.data_ptr<float>()
        );
    }
    CUDA_CHECK(cudaGetLastError());
    return inverse_diagonal;
}


std::vector<torch::Tensor> unbake_gn_pcg_cuda(
    const torch::Tensor& rhs,
    const torch::Tensor& inverse_diagonal,
    const torch::Tensor& faces,
    const torch::Tensor& edge_1,
    const torch::Tensor& edge_2,
    const torch::Tensor& normals,
    const torch::Tensor& double_area,
    const torch::Tensor& normal_weights,
    const torch::Tensor& gradients,
    const torch::Tensor& sd_metric,
    const torch::Tensor& face_area,
    const torch::Tensor& damping_weights,
    double tikhonov,
    int64_t max_iterations
) {
    check_cuda_float_tensor(rhs, "rhs", 2);
    check_cuda_float_tensor(inverse_diagonal, "inverse_diagonal", 1);
    check_cuda_float_tensor(edge_1, "edge_1", 2);
    check_cuda_float_tensor(edge_2, "edge_2", 2);
    check_cuda_float_tensor(normals, "normals", 2);
    check_cuda_float_tensor(double_area, "double_area", 1);
    check_cuda_float_tensor(normal_weights, "normal_weights", 1);
    check_cuda_float_tensor(gradients, "gradients", 3);
    check_cuda_float_tensor(sd_metric, "sd_metric", 3);
    check_cuda_float_tensor(face_area, "face_area", 1);
    check_cuda_float_tensor(damping_weights, "damping_weights", 1);
    TORCH_CHECK(rhs.size(1) == 3, "rhs must have shape (V, 3)");
    TORCH_CHECK(max_iterations > 0, "max_iterations must be positive");
    TORCH_CHECK(faces.is_cuda() && faces.is_contiguous(),
                "faces must be contiguous and on CUDA");
    TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3,
                "faces must have shape (F, 3)");
    TORCH_CHECK(faces.scalar_type() == torch::kInt32
                || faces.scalar_type() == torch::kInt64,
                "faces must be int32 or int64");
    const int64_t face_count = faces.size(0);
    const int64_t vertex_count = rhs.size(0);
    TORCH_CHECK(inverse_diagonal.size(0) == vertex_count
                && damping_weights.size(0) == vertex_count,
                "vertex weights must have shape (V)");
    TORCH_CHECK(edge_1.sizes() == torch::IntArrayRef({face_count, 3})
                && edge_2.sizes() == torch::IntArrayRef({face_count, 3})
                && normals.sizes() == torch::IntArrayRef({face_count, 3}),
                "face vectors must have shape (F, 3)");
    TORCH_CHECK(double_area.size(0) == face_count
                && normal_weights.size(0) == face_count
                && face_area.size(0) == face_count,
                "face scalars must have shape (F)");
    TORCH_CHECK(gradients.size(0) == face_count
                && gradients.size(1) == 3 && gradients.size(2) == 2,
                "gradients must have shape (F, 3, 2)");
    TORCH_CHECK(sd_metric.size(0) == face_count
                && sd_metric.size(1) == 2 && sd_metric.size(2) == 2,
                "sd_metric must have shape (F, 2, 2)");
    TORCH_CHECK(rhs.device() == inverse_diagonal.device()
                && rhs.device() == faces.device()
                && rhs.device() == edge_1.device()
                && rhs.device() == edge_2.device()
                && rhs.device() == normals.device()
                && rhs.device() == double_area.device()
                && rhs.device() == normal_weights.device()
                && rhs.device() == gradients.device()
                && rhs.device() == sd_metric.device()
                && rhs.device() == face_area.device()
                && rhs.device() == damping_weights.device(),
                "all inputs must be on the same CUDA device");

    c10::cuda::CUDAGuard device_guard(rhs.device());
    auto solution = torch::zeros_like(rhs);
    auto residual = rhs.clone();
    auto preconditioned = torch::empty_like(rhs);
    auto search = torch::empty_like(rhs);
    auto matrix_search = torch::empty_like(rhs);
    const int64_t value_count = rhs.numel();
    const int blocks = static_cast<int>(
        (value_count + BLOCK_SIZE - 1) / BLOCK_SIZE
    );
    auto reduction_partial = torch::empty({blocks}, rhs.options());
    if (value_count > 0) {
        pcg_initialize_dot_kernel<<<
            blocks, BLOCK_SIZE, 0, current_stream()
        >>>(
            residual.data_ptr<float>(),
            inverse_diagonal.data_ptr<float>(),
            value_count,
            preconditioned.data_ptr<float>(),
            search.data_ptr<float>(),
            reduction_partial.data_ptr<float>()
        );
    }
    auto residual_dot = reduction_partial.sum();
    for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
        launch_hessian_and_dot(
            search, faces, edge_1, edge_2, normals, double_area,
            normal_weights, gradients, sd_metric, face_area, damping_weights,
            static_cast<float>(tikhonov), matrix_search, reduction_partial
        );
        auto denominator = reduction_partial.sum().clamp_min(1.0e-30);
        auto step = residual_dot / denominator;
        if (value_count > 0) {
            pcg_update_precondition_dot_kernel<<<
                blocks, BLOCK_SIZE, 0, current_stream()
            >>>(
                step.data_ptr<float>(),
                search.data_ptr<float>(),
                matrix_search.data_ptr<float>(),
                inverse_diagonal.data_ptr<float>(),
                value_count,
                solution.data_ptr<float>(),
                residual.data_ptr<float>(),
                preconditioned.data_ptr<float>(),
                reduction_partial.data_ptr<float>()
            );
        }
        auto new_dot = reduction_partial.sum();
        auto beta = new_dot / residual_dot.clamp_min(1.0e-30);
        if (value_count > 0) {
            pcg_update_search_kernel<<<
                blocks, BLOCK_SIZE, 0, current_stream()
            >>>(
                beta.data_ptr<float>(),
                preconditioned.data_ptr<float>(),
                value_count,
                search.data_ptr<float>()
            );
        }
        residual_dot = new_dot;
    }
    auto residual_norm = residual.norm();
    auto rhs_norm = rhs.norm().clamp_min(1.0);
    CUDA_CHECK(cudaGetLastError());
    return {solution, residual_norm, rhs_norm};
}


std::vector<torch::Tensor> unbake_gn_project_cuda(
    const torch::Tensor& current_vertices,
    const torch::Tensor& displacement,
    const torch::Tensor& faces,
    const torch::Tensor& input_normals,
    const torch::Tensor& input_areas,
    const torch::Tensor& input_area_ratio_min,
    const torch::Tensor& input_area_ratio_max,
    const torch::Tensor& input_normal_dot_min,
    double max_step_normal_degrees,
    double step_area_ratio_min,
    double step_area_ratio_max,
    double area_ratio_tolerance,
    double step_normal_dot_tolerance,
    double boundary_fraction,
    double fallback_shrink
) {
    check_cuda_float_tensor(current_vertices, "current_vertices", 2);
    check_cuda_float_tensor(displacement, "displacement", 2);
    check_cuda_float_tensor(input_normals, "input_normals", 2);
    check_cuda_float_tensor(input_areas, "input_areas", 1);
    check_cuda_float_tensor(input_area_ratio_min, "input_area_ratio_min", 1);
    check_cuda_float_tensor(input_area_ratio_max, "input_area_ratio_max", 1);
    check_cuda_float_tensor(input_normal_dot_min, "input_normal_dot_min", 1);
    TORCH_CHECK(current_vertices.size(1) == 3,
                "current_vertices must have shape (V, 3)");
    TORCH_CHECK(displacement.sizes() == current_vertices.sizes(),
                "displacement must have shape (V, 3)");
    TORCH_CHECK(faces.is_cuda() && faces.is_contiguous(),
                "faces must be contiguous and on CUDA");
    TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3,
                "faces must have shape (F, 3)");
    TORCH_CHECK(faces.scalar_type() == torch::kInt32
                || faces.scalar_type() == torch::kInt64,
                "faces must be int32 or int64");
    const int64_t face_count = faces.size(0);
    TORCH_CHECK(input_normals.sizes() == torch::IntArrayRef({face_count, 3}),
                "input_normals must have shape (F, 3)");
    TORCH_CHECK(input_areas.size(0) == face_count
                && input_area_ratio_min.size(0) == face_count
                && input_area_ratio_max.size(0) == face_count
                && input_normal_dot_min.size(0) == face_count,
                "input constraint tensors must have shape (F)");
    TORCH_CHECK(current_vertices.device() == displacement.device()
                && current_vertices.device() == faces.device()
                && current_vertices.device() == input_normals.device()
                && current_vertices.device() == input_areas.device()
                && current_vertices.device() == input_area_ratio_min.device()
                && current_vertices.device() == input_area_ratio_max.device()
                && current_vertices.device() == input_normal_dot_min.device(),
                "all inputs must be on the same CUDA device");
    TORCH_CHECK(boundary_fraction > 0.0 && boundary_fraction <= 1.0,
                "boundary_fraction must be in (0, 1]");
    TORCH_CHECK(fallback_shrink > 0.0 && fallback_shrink < 1.0,
                "fallback_shrink must be in (0, 1)");

    c10::cuda::CUDAGuard device_guard(current_vertices.device());
    auto alpha = torch::ones(
        {current_vertices.size(0)}, current_vertices.options()
    );
    auto next_alpha = torch::empty_like(alpha);
    auto int_options = current_vertices.options().dtype(torch::kInt32);
    auto projection_counts = torch::zeros({16}, int_options);
    auto fallback_counts = torch::zeros({16}, int_options);
    auto closure_counts = torch::zeros({32}, int_options);
    auto final_violation_count = torch::zeros({1}, int_options);
    auto tolerant_input_area_min =
        input_area_ratio_min - float(area_ratio_tolerance);
    auto tolerant_input_area_max =
        input_area_ratio_max + float(area_ratio_tolerance);
    const float pi = 3.14159265358979323846f;
    const float step_normal_min = cosf(
        static_cast<float>(max_step_normal_degrees) * pi / 180.0f
    ) - static_cast<float>(step_normal_dot_tolerance);
    const float step_area_min = static_cast<float>(
        step_area_ratio_min - area_ratio_tolerance
    );
    const float step_area_max = static_cast<float>(
        step_area_ratio_max + area_ratio_tolerance
    );
    if (face_count > 0) {
        const int blocks = static_cast<int>(
            (face_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        for (int round = 0; round < 16; ++round) {
            next_alpha.copy_(alpha);
            AT_DISPATCH_INDEX_TYPES(
                faces.scalar_type(), "unbake_gn_project_cuda", [&] {
                    projection_face_kernel<index_t, true><<<
                        blocks, BLOCK_SIZE, 0, current_stream()
                    >>>(
                        current_vertices.data_ptr<float>(),
                        displacement.data_ptr<float>(),
                        faces.data_ptr<index_t>(),
                        input_normals.data_ptr<float>(),
                        input_areas.data_ptr<float>(),
                        tolerant_input_area_min.data_ptr<float>(),
                        tolerant_input_area_max.data_ptr<float>(),
                        input_normal_dot_min.data_ptr<float>(),
                        alpha.data_ptr<float>(),
                        face_count,
                        step_normal_min,
                        step_area_min,
                        step_area_max,
                        static_cast<float>(boundary_fraction),
                        static_cast<float>(fallback_shrink),
                        round > 0
                            ? projection_counts.data_ptr<int>() + round - 1
                            : nullptr,
                        projection_counts.data_ptr<int>() + round,
                        next_alpha.data_ptr<float>()
                    );
                }
            );
            std::swap(alpha, next_alpha);
        }
        for (int round = 0; round < 16; ++round) {
            next_alpha.copy_(alpha);
            AT_DISPATCH_INDEX_TYPES(
                faces.scalar_type(), "unbake_gn_project_cuda_fallback", [&] {
                    projection_face_kernel<index_t, false><<<
                        blocks, BLOCK_SIZE, 0, current_stream()
                    >>>(
                        current_vertices.data_ptr<float>(),
                        displacement.data_ptr<float>(),
                        faces.data_ptr<index_t>(),
                        input_normals.data_ptr<float>(),
                        input_areas.data_ptr<float>(),
                        tolerant_input_area_min.data_ptr<float>(),
                        tolerant_input_area_max.data_ptr<float>(),
                        input_normal_dot_min.data_ptr<float>(),
                        alpha.data_ptr<float>(),
                        face_count,
                        step_normal_min,
                        step_area_min,
                        step_area_max,
                        static_cast<float>(boundary_fraction),
                        static_cast<float>(fallback_shrink),
                        round > 0
                            ? fallback_counts.data_ptr<int>() + round - 1
                            : projection_counts.data_ptr<int>() + 15,
                        fallback_counts.data_ptr<int>() + round,
                        next_alpha.data_ptr<float>()
                    );
                }
            );
            std::swap(alpha, next_alpha);
        }
        for (int round = 0; round < 32; ++round) {
            AT_DISPATCH_INDEX_TYPES(
                faces.scalar_type(), "unbake_gn_project_cuda_closure", [&] {
                    projection_freeze_violating_vertices_kernel<index_t><<<
                        blocks, BLOCK_SIZE, 0, current_stream()
                    >>>(
                        current_vertices.data_ptr<float>(),
                        displacement.data_ptr<float>(),
                        faces.data_ptr<index_t>(),
                        input_normals.data_ptr<float>(),
                        input_areas.data_ptr<float>(),
                        tolerant_input_area_min.data_ptr<float>(),
                        tolerant_input_area_max.data_ptr<float>(),
                        input_normal_dot_min.data_ptr<float>(),
                        alpha.data_ptr<float>(),
                        face_count,
                        step_normal_min,
                        step_area_min,
                        step_area_max,
                        round < 16
                            ? 0.0f
                            : static_cast<float>(fallback_shrink),
                        round > 0
                            ? closure_counts.data_ptr<int>() + round - 1
                            : fallback_counts.data_ptr<int>() + 15,
                        closure_counts.data_ptr<int>() + round,
                        next_alpha.data_ptr<float>()
                    );
                }
            );
            std::swap(alpha, next_alpha);
        }
        AT_DISPATCH_INDEX_TYPES(
            faces.scalar_type(), "unbake_gn_project_cuda_final", [&] {
                projection_count_kernel<index_t><<<
                    blocks, BLOCK_SIZE, 0, current_stream()
                >>>(
                    current_vertices.data_ptr<float>(),
                    displacement.data_ptr<float>(),
                    faces.data_ptr<index_t>(),
                    input_normals.data_ptr<float>(),
                    input_areas.data_ptr<float>(),
                    tolerant_input_area_min.data_ptr<float>(),
                    tolerant_input_area_max.data_ptr<float>(),
                    input_normal_dot_min.data_ptr<float>(),
                    alpha.data_ptr<float>(),
                    face_count,
                    step_normal_min,
                    step_area_min,
                    step_area_max,
                    final_violation_count.data_ptr<int>()
                );
            }
        );
    }
    auto candidate = torch::empty_like(current_vertices);
    const int64_t value_count = current_vertices.numel();
    if (value_count > 0) {
        const int blocks = static_cast<int>(
            (value_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        projection_candidate_kernel<<<
            blocks, BLOCK_SIZE, 0, current_stream()
        >>>(
            current_vertices.data_ptr<float>(),
            displacement.data_ptr<float>(),
            final_violation_count.data_ptr<int>(),
            value_count,
            alpha.data_ptr<float>(),
            candidate.data_ptr<float>()
        );
    }
    torch::Tensor extrema;
    if (face_count > 0) {
        const int blocks = static_cast<int>(
            (face_count + BLOCK_SIZE - 1) / BLOCK_SIZE
        );
        auto partial = torch::empty({blocks, 6}, current_vertices.options());
        AT_DISPATCH_INDEX_TYPES(
            faces.scalar_type(), "unbake_gn_project_extrema_cuda", [&] {
                projection_extrema_kernel<index_t><<<
                    blocks, BLOCK_SIZE, 0, current_stream()
                >>>(
                    current_vertices.data_ptr<float>(),
                    candidate.data_ptr<float>(),
                    faces.data_ptr<index_t>(),
                    input_normals.data_ptr<float>(),
                    input_areas.data_ptr<float>(),
                    face_count,
                    partial.data_ptr<float>()
                );
            }
        );
        auto one = torch::ones({}, current_vertices.options());
        auto step_dot_minimum = partial.select(1, 0).min();
        auto step_ratio_minimum = partial.select(1, 1).min();
        auto step_ratio_maximum = partial.select(1, 2).max();
        auto input_dot_minimum = partial.select(1, 3).min();
        auto input_ratio_minimum = partial.select(1, 4).min();
        auto input_ratio_maximum = partial.select(1, 5).max();
        extrema = torch::stack({
            torch::where(torch::isfinite(step_dot_minimum), step_dot_minimum, one),
            torch::where(torch::isfinite(step_ratio_minimum), step_ratio_minimum, one),
            torch::where(torch::isfinite(step_ratio_maximum), step_ratio_maximum, one),
            torch::where(torch::isfinite(input_dot_minimum), input_dot_minimum, one),
            torch::where(torch::isfinite(input_ratio_minimum), input_ratio_minimum, one),
            torch::where(torch::isfinite(input_ratio_maximum), input_ratio_maximum, one),
        });
    } else {
        extrema = torch::ones({6}, current_vertices.options());
    }
    CUDA_CHECK(cudaGetLastError());
    return {
        candidate, alpha, projection_counts,
        fallback_counts, final_violation_count, extrema
    };
}

}  // namespace cumesh
