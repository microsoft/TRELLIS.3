#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#include "api.h"
#include "../utils.h"


namespace {

__global__ void build_negative_neighbors_kernel(
    const int64_t node_count,
    const int32_t* __restrict__ positive_neighbors,
    int32_t* __restrict__ negative_neighbors
) {
    const int64_t node = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (node >= node_count) return;
    #pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        const int32_t neighbor = positive_neighbors[node * 3 + axis];
        if (neighbor != node) {
            negative_neighbors[neighbor * 3 + axis] = static_cast<int32_t>(node);
        }
    }
}


__global__ void initialize_primal_kernel(
    const int64_t node_count,
    const float* __restrict__ initial_primal,
    const bool has_initial,
    const bool* __restrict__ source_seeds,
    const bool* __restrict__ sink_seeds,
    float* __restrict__ primal,
    float* __restrict__ extrapolated,
    bool* __restrict__ checkpoint_labels,
    const float label_threshold
) {
    const int64_t node = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (node >= node_count) return;
    float value = has_initial
        ? fminf(fmaxf(initial_primal[node], 0.0f), 1.0f)
        : 0.5f;
    if (source_seeds[node]) value = 0.0f;
    if (sink_seeds[node]) value = 1.0f;
    primal[node] = value;
    extrapolated[node] = value;
    checkpoint_labels[node] = value > label_threshold;
}


__global__ void precompute_edge_weights_kernel(
    const int64_t node_count,
    const float* __restrict__ udf,
    const int32_t* __restrict__ positive_neighbors,
    const float minimum_edge_cost,
    float* __restrict__ edge_weights
) {
    const int64_t node = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (node >= node_count) return;
    #pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        const int64_t edge = node * 3 + axis;
        const int32_t neighbor = positive_neighbors[edge];
        edge_weights[edge] = neighbor == node
            ? 0.0f
            : minimum_edge_cost + udf[node] + udf[neighbor];
    }
}


__global__ void dual_step_kernel(
    const int64_t node_count,
    const int32_t* __restrict__ positive_neighbors,
    const float* __restrict__ edge_weights,
    const float* __restrict__ extrapolated,
    const float step_size,
    float* __restrict__ dual
) {
    const int64_t node = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (node >= node_count) return;
    #pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        const int64_t edge = node * 3 + axis;
        const int32_t neighbor = positive_neighbors[edge];
        if (neighbor == node) {
            dual[edge] = 0.0f;
            continue;
        }
        const float weight = edge_weights[edge];
        const float updated = dual[edge]
            + step_size * (extrapolated[neighbor] - extrapolated[node]);
        dual[edge] = fminf(fmaxf(updated, -weight), weight);
    }
}


__global__ void primal_step_kernel(
    const int64_t node_count,
    const int32_t* __restrict__ positive_neighbors,
    const int32_t* __restrict__ negative_neighbors,
    const bool* __restrict__ source_seeds,
    const bool* __restrict__ sink_seeds,
    const float* __restrict__ dual,
    const float* __restrict__ primal,
    const float step_size,
    float* __restrict__ next_primal,
    float* __restrict__ extrapolated
) {
    const int64_t node = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (node >= node_count) return;
    float adjoint = 0.0f;
    #pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
        const int32_t positive = positive_neighbors[node * 3 + axis];
        if (positive != node) {
            adjoint -= dual[node * 3 + axis];
        }
        const int32_t negative = negative_neighbors[node * 3 + axis];
        if (negative != node) {
            adjoint += dual[static_cast<int64_t>(negative) * 3 + axis];
        }
    }
    const float previous = primal[node];
    float value = fminf(fmaxf(previous - step_size * adjoint, 0.0f), 1.0f);
    if (source_seeds[node]) value = 0.0f;
    if (sink_seeds[node]) value = 1.0f;
    next_primal[node] = value;
    extrapolated[node] = 2.0f * value - previous;
}


__global__ void update_labels_and_count_kernel(
    const int64_t node_count,
    const float* __restrict__ primal,
    const float label_threshold,
    bool* __restrict__ checkpoint_labels,
    int32_t* __restrict__ changed_count
) {
    const int64_t node = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (node >= node_count) return;
    const bool label = primal[node] > label_threshold;
    if (label != checkpoint_labels[node]) {
        atomicAdd(changed_count, 1);
        checkpoint_labels[node] = label;
    }
}

} // namespace


std::tuple<torch::Tensor, int64_t, bool, torch::Tensor> cumesh::sparse_pdhg(
    const torch::Tensor& udf,
    const torch::Tensor& edge_weights,
    const torch::Tensor& positive_neighbors,
    const torch::Tensor& source_seeds,
    const torch::Tensor& sink_seeds,
    const torch::Tensor& initial_primal,
    float minimum_edge_cost,
    int64_t max_iterations,
    float step_size,
    int64_t check_every,
    int64_t minimum_iterations,
    int64_t stable_checks,
    int64_t max_changed_labels,
    float label_threshold
) {
    TORCH_CHECK(udf.is_cuda(), "udf must be CUDA");
    TORCH_CHECK(edge_weights.is_cuda(), "edge_weights must be CUDA");
    TORCH_CHECK(positive_neighbors.is_cuda(), "positive_neighbors must be CUDA");
    TORCH_CHECK(source_seeds.is_cuda(), "source_seeds must be CUDA");
    TORCH_CHECK(sink_seeds.is_cuda(), "sink_seeds must be CUDA");
    TORCH_CHECK(initial_primal.is_cuda(), "initial_primal must be CUDA");
    TORCH_CHECK(udf.is_contiguous(), "udf must be contiguous");
    TORCH_CHECK(edge_weights.is_contiguous(), "edge_weights must be contiguous");
    TORCH_CHECK(positive_neighbors.is_contiguous(), "positive_neighbors must be contiguous");
    TORCH_CHECK(source_seeds.is_contiguous(), "source_seeds must be contiguous");
    TORCH_CHECK(sink_seeds.is_contiguous(), "sink_seeds must be contiguous");
    TORCH_CHECK(initial_primal.is_contiguous(), "initial_primal must be contiguous");
    TORCH_CHECK(udf.scalar_type() == torch::kFloat32, "udf must be float32");
    TORCH_CHECK(edge_weights.scalar_type() == torch::kFloat32, "edge_weights must be float32");
    TORCH_CHECK(positive_neighbors.scalar_type() == torch::kInt32, "positive_neighbors must be int32");
    TORCH_CHECK(source_seeds.scalar_type() == torch::kBool, "source_seeds must be bool");
    TORCH_CHECK(sink_seeds.scalar_type() == torch::kBool, "sink_seeds must be bool");
    TORCH_CHECK(initial_primal.scalar_type() == torch::kFloat32, "initial_primal must be float32");
    TORCH_CHECK(udf.dim() == 1, "udf must have shape [N]");
    TORCH_CHECK(
        positive_neighbors.dim() == 2 && positive_neighbors.size(1) == 3,
        "positive_neighbors must have shape [N, 3]"
    );
    const int64_t node_count = udf.size(0);
    TORCH_CHECK(
        edge_weights.numel() == 0
        || (edge_weights.dim() == 2
            && edge_weights.size(0) == node_count
            && edge_weights.size(1) == 3),
        "edge_weights must be empty or have shape [N, 3]"
    );
    TORCH_CHECK(positive_neighbors.size(0) == node_count, "neighbor count must match udf");
    TORCH_CHECK(source_seeds.numel() == node_count, "source_seeds must have shape [N]");
    TORCH_CHECK(sink_seeds.numel() == node_count, "sink_seeds must have shape [N]");
    TORCH_CHECK(
        initial_primal.numel() == 0 || initial_primal.numel() == node_count,
        "initial_primal must be empty or have shape [N]"
    );
    TORCH_CHECK(node_count <= std::numeric_limits<int32_t>::max(), "sparse PDHG node count exceeds int32");
    TORCH_CHECK(max_iterations >= 0, "max_iterations must be nonnegative");
    TORCH_CHECK(check_every > 0, "check_every must be positive");
    TORCH_CHECK(minimum_iterations >= 0, "minimum_iterations must be nonnegative");
    TORCH_CHECK(stable_checks > 0, "stable_checks must be positive");
    TORCH_CHECK(max_changed_labels >= 0, "max_changed_labels must be nonnegative");
    TORCH_CHECK(label_threshold > 0.0f && label_threshold < 1.0f, "label_threshold must be in (0, 1)");
    TORCH_CHECK(minimum_edge_cost >= 0.0f, "minimum_edge_cost must be nonnegative");
    TORCH_CHECK(step_size > 0.0f, "step_size must be positive");
    TORCH_CHECK(
        udf.device() == edge_weights.device()
        && edge_weights.device() == positive_neighbors.device()
        && positive_neighbors.device() == source_seeds.device()
        && source_seeds.device() == sink_seeds.device()
        && sink_seeds.device() == initial_primal.device(),
        "all sparse PDHG tensors must share a device"
    );

    auto float_options = torch::TensorOptions()
        .dtype(torch::kFloat32)
        .device(udf.device());
    auto int_options = torch::TensorOptions()
        .dtype(torch::kInt32)
        .device(udf.device());
    if (node_count == 0) {
        return std::make_tuple(
            torch::empty({0}, float_options),
            0,
            true,
            torch::empty({0, 2}, torch::TensorOptions().dtype(torch::kInt64))
        );
    }

    auto negative_neighbors = torch::arange(node_count, int_options)
        .reshape({node_count, 1})
        .expand({node_count, 3})
        .contiguous();
    auto primal = torch::empty({node_count}, float_options);
    auto next_primal = torch::empty({node_count}, float_options);
    auto extrapolated = torch::empty({node_count}, float_options);
    auto dual = torch::zeros({node_count, 3}, float_options);
    auto computed_edge_weights = edge_weights.numel() == 0
        ? torch::empty({node_count, 3}, float_options)
        : edge_weights;
    auto checkpoint_labels = torch::empty(
        {node_count},
        torch::TensorOptions().dtype(torch::kBool).device(udf.device())
    );
    auto changed_count_device = torch::empty({1}, int_options);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 blocks((node_count + BLOCK_SIZE - 1) / BLOCK_SIZE);
    const dim3 threads(BLOCK_SIZE);

    build_negative_neighbors_kernel<<<blocks, threads, 0, stream>>>(
        node_count,
        positive_neighbors.data_ptr<int32_t>(),
        negative_neighbors.data_ptr<int32_t>()
    );
    if (edge_weights.numel() == 0) {
        precompute_edge_weights_kernel<<<blocks, threads, 0, stream>>>(
            node_count,
            udf.data_ptr<float>(),
            positive_neighbors.data_ptr<int32_t>(),
            minimum_edge_cost,
            computed_edge_weights.data_ptr<float>()
        );
    }
    initialize_primal_kernel<<<blocks, threads, 0, stream>>>(
        node_count,
        initial_primal.numel() == 0 ? nullptr : initial_primal.data_ptr<float>(),
        initial_primal.numel() != 0,
        source_seeds.data_ptr<bool>(),
        sink_seeds.data_ptr<bool>(),
        primal.data_ptr<float>(),
        extrapolated.data_ptr<float>(),
        checkpoint_labels.data_ptr<bool>(),
        label_threshold
    );
    CUDA_CHECK(cudaGetLastError());

    std::vector<int64_t> change_history;
    int64_t stable_count = 0;
    int64_t iterations_run = 0;
    bool converged = false;
    for (int64_t iteration = 0; iteration < max_iterations; ++iteration) {
        dual_step_kernel<<<blocks, threads, 0, stream>>>(
            node_count,
            positive_neighbors.data_ptr<int32_t>(),
            computed_edge_weights.data_ptr<float>(),
            extrapolated.data_ptr<float>(),
            step_size,
            dual.data_ptr<float>()
        );
        primal_step_kernel<<<blocks, threads, 0, stream>>>(
            node_count,
            positive_neighbors.data_ptr<int32_t>(),
            negative_neighbors.data_ptr<int32_t>(),
            source_seeds.data_ptr<bool>(),
            sink_seeds.data_ptr<bool>(),
            dual.data_ptr<float>(),
            primal.data_ptr<float>(),
            step_size,
            next_primal.data_ptr<float>(),
            extrapolated.data_ptr<float>()
        );
        std::swap(primal, next_primal);
        iterations_run = iteration + 1;

        if (iterations_run % check_every == 0 || iterations_run == max_iterations) {
            CUDA_CHECK(cudaMemsetAsync(
                changed_count_device.data_ptr<int32_t>(),
                0,
                sizeof(int32_t),
                stream
            ));
            update_labels_and_count_kernel<<<blocks, threads, 0, stream>>>(
                node_count,
                primal.data_ptr<float>(),
                label_threshold,
                checkpoint_labels.data_ptr<bool>(),
                changed_count_device.data_ptr<int32_t>()
            );
            CUDA_CHECK(cudaGetLastError());
            int32_t changed_count = 0;
            CUDA_CHECK(cudaMemcpyAsync(
                &changed_count,
                changed_count_device.data_ptr<int32_t>(),
                sizeof(int32_t),
                cudaMemcpyDeviceToHost,
                stream
            ));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            change_history.push_back(iterations_run);
            change_history.push_back(changed_count);
            if (
                iterations_run >= minimum_iterations
                && changed_count <= max_changed_labels
            ) {
                ++stable_count;
            } else {
                stable_count = 0;
            }
            if (stable_count >= stable_checks) {
                converged = true;
                break;
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
    auto history = torch::empty(
        {static_cast<int64_t>(change_history.size() / 2), 2},
        torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU)
    );
    if (!change_history.empty()) {
        std::memcpy(
            history.data_ptr<int64_t>(),
            change_history.data(),
            change_history.size() * sizeof(int64_t)
        );
    }
    return std::make_tuple(primal, iterations_run, converged, history);
}