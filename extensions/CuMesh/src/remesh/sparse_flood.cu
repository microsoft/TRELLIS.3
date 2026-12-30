#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <limits>
#include <tuple>

#include "api.h"
#include "../utils.h"


namespace {

__global__ void build_negative_neighbors_kernel(
    const int64_t node_count,
    const int64_t neighbor_count,
    const int32_t* __restrict__ positive_neighbors,
    int32_t* __restrict__ negative_neighbors
) {
    const int64_t node = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (node >= node_count) return;
    for (int64_t edge = 0; edge < neighbor_count; ++edge) {
        const int32_t neighbor = positive_neighbors[node * neighbor_count + edge];
        if (neighbor != node) {
            negative_neighbors[neighbor * neighbor_count + edge] = static_cast<int32_t>(node);
        }
    }
}


__global__ void initialize_frontier_kernel(
    const int64_t node_count,
    const bool* __restrict__ seeds,
    const bool* __restrict__ barrier,
    int32_t* __restrict__ distance,
    int32_t* __restrict__ frontier,
    int32_t* __restrict__ frontier_count
) {
    const int64_t node = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (node >= node_count || !seeds[node] || barrier[node]) return;
    distance[node] = 0;
    const int32_t offset = atomicAdd(frontier_count, 1);
    frontier[offset] = static_cast<int32_t>(node);
}


__device__ __forceinline__ void try_enqueue(
    const int32_t neighbor,
    const int32_t next_distance,
    const bool* __restrict__ barrier,
    int32_t* __restrict__ distance,
    int32_t* __restrict__ next_frontier,
    int32_t* __restrict__ next_count
) {
    if (barrier[neighbor]) return;
    if (atomicCAS(distance + neighbor, -1, next_distance) == -1) {
        const int32_t offset = atomicAdd(next_count, 1);
        next_frontier[offset] = neighbor;
    }
}


__global__ void expand_frontier_kernel(
    const int32_t frontier_count,
    const int32_t next_distance,
    const int64_t neighbor_count,
    const int32_t* __restrict__ positive_neighbors,
    const int32_t* __restrict__ negative_neighbors,
    const bool* __restrict__ barrier,
    int32_t* __restrict__ distance,
    const int32_t* __restrict__ frontier,
    int32_t* __restrict__ next_frontier,
    int32_t* __restrict__ next_count
) {
    const int32_t offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= frontier_count) return;
    const int32_t node = frontier[offset];
    for (int64_t edge = 0; edge < neighbor_count; ++edge) {
        const int32_t positive = positive_neighbors[
            static_cast<int64_t>(node) * neighbor_count + edge
        ];
        if (positive != node) {
            try_enqueue(
                positive, next_distance, barrier,
                distance, next_frontier, next_count
            );
        }
        const int32_t negative = negative_neighbors[
            static_cast<int64_t>(node) * neighbor_count + edge
        ];
        if (negative != node) {
            try_enqueue(
                negative, next_distance, barrier,
                distance, next_frontier, next_count
            );
        }
    }
}


std::tuple<torch::Tensor, int64_t> run_flood(
    const torch::Tensor& positive_neighbors,
    const torch::Tensor& negative_neighbors,
    const torch::Tensor& seeds,
    const torch::Tensor& barrier,
    torch::Tensor& frontier_a,
    torch::Tensor& frontier_b,
    torch::Tensor& frontier_count_device,
    cudaStream_t stream
) {
    const int64_t node_count = positive_neighbors.size(0);
    const int64_t neighbor_count = positive_neighbors.size(1);
    auto int_options = torch::TensorOptions()
        .dtype(torch::kInt32)
        .device(positive_neighbors.device());
    auto distance = torch::full({node_count}, -1, int_options);
    CUDA_CHECK(cudaMemsetAsync(
        frontier_count_device.data_ptr<int32_t>(), 0, sizeof(int32_t), stream
    ));
    initialize_frontier_kernel<<<
        (node_count + BLOCK_SIZE - 1) / BLOCK_SIZE,
        BLOCK_SIZE,
        0,
        stream
    >>>(
        node_count,
        seeds.data_ptr<bool>(),
        barrier.data_ptr<bool>(),
        distance.data_ptr<int32_t>(),
        frontier_a.data_ptr<int32_t>(),
        frontier_count_device.data_ptr<int32_t>()
    );
    CUDA_CHECK(cudaGetLastError());

    int32_t frontier_count = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &frontier_count,
        frontier_count_device.data_ptr<int32_t>(),
        sizeof(int32_t),
        cudaMemcpyDeviceToHost,
        stream
    ));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int64_t steps = 0;
    torch::Tensor* current_frontier = &frontier_a;
    torch::Tensor* next_frontier = &frontier_b;
    while (frontier_count > 0) {
        CUDA_CHECK(cudaMemsetAsync(
            frontier_count_device.data_ptr<int32_t>(), 0, sizeof(int32_t), stream
        ));
        const int32_t next_distance = static_cast<int32_t>(steps + 1);
        expand_frontier_kernel<<<
            (frontier_count + BLOCK_SIZE - 1) / BLOCK_SIZE,
            BLOCK_SIZE,
            0,
            stream
        >>>(
            frontier_count,
            next_distance,
            neighbor_count,
            positive_neighbors.data_ptr<int32_t>(),
            negative_neighbors.data_ptr<int32_t>(),
            barrier.data_ptr<bool>(),
            distance.data_ptr<int32_t>(),
            current_frontier->data_ptr<int32_t>(),
            next_frontier->data_ptr<int32_t>(),
            frontier_count_device.data_ptr<int32_t>()
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(
            &frontier_count,
            frontier_count_device.data_ptr<int32_t>(),
            sizeof(int32_t),
            cudaMemcpyDeviceToHost,
            stream
        ));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (frontier_count > 0) {
            ++steps;
        }
        std::swap(current_frontier, next_frontier);
    }
    return std::make_tuple(distance, steps);
}

} // namespace


std::tuple<torch::Tensor, torch::Tensor, int64_t, int64_t>
cumesh::sparse_competitive_flood(
    const torch::Tensor& positive_neighbors,
    const torch::Tensor& source_seeds,
    const torch::Tensor& sink_seeds,
    const torch::Tensor& barrier
) {
    TORCH_CHECK(positive_neighbors.is_cuda(), "positive_neighbors must be CUDA");
    TORCH_CHECK(source_seeds.is_cuda(), "source_seeds must be CUDA");
    TORCH_CHECK(sink_seeds.is_cuda(), "sink_seeds must be CUDA");
    TORCH_CHECK(barrier.is_cuda(), "barrier must be CUDA");
    TORCH_CHECK(positive_neighbors.is_contiguous(), "positive_neighbors must be contiguous");
    TORCH_CHECK(source_seeds.is_contiguous(), "source_seeds must be contiguous");
    TORCH_CHECK(sink_seeds.is_contiguous(), "sink_seeds must be contiguous");
    TORCH_CHECK(barrier.is_contiguous(), "barrier must be contiguous");
    TORCH_CHECK(positive_neighbors.scalar_type() == torch::kInt32, "positive_neighbors must be int32");
    TORCH_CHECK(source_seeds.scalar_type() == torch::kBool, "source_seeds must be bool");
    TORCH_CHECK(sink_seeds.scalar_type() == torch::kBool, "sink_seeds must be bool");
    TORCH_CHECK(barrier.scalar_type() == torch::kBool, "barrier must be bool");
    TORCH_CHECK(
        positive_neighbors.dim() == 2 && positive_neighbors.size(1) > 0,
        "positive_neighbors must have shape [N, K] with K > 0"
    );
    const int64_t node_count = positive_neighbors.size(0);
    const int64_t neighbor_count = positive_neighbors.size(1);
    TORCH_CHECK(source_seeds.numel() == node_count, "source_seeds must have shape [N]");
    TORCH_CHECK(sink_seeds.numel() == node_count, "sink_seeds must have shape [N]");
    TORCH_CHECK(barrier.numel() == node_count, "barrier must have shape [N]");
    TORCH_CHECK(node_count <= std::numeric_limits<int32_t>::max(), "sparse flood node count exceeds int32");
    TORCH_CHECK(
        positive_neighbors.device() == source_seeds.device()
        && source_seeds.device() == sink_seeds.device()
        && sink_seeds.device() == barrier.device(),
        "all sparse flood tensors must share a device"
    );

    auto int_options = torch::TensorOptions()
        .dtype(torch::kInt32)
        .device(positive_neighbors.device());
    if (node_count == 0) {
        auto empty = torch::empty({0}, int_options);
        return std::make_tuple(empty, empty.clone(), 0, 0);
    }

    auto negative_neighbors = torch::arange(node_count, int_options)
        .reshape({node_count, 1})
        .expand({node_count, neighbor_count})
        .contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    build_negative_neighbors_kernel<<<
        (node_count + BLOCK_SIZE - 1) / BLOCK_SIZE,
        BLOCK_SIZE,
        0,
        stream
    >>>(
        node_count,
        neighbor_count,
        positive_neighbors.data_ptr<int32_t>(),
        negative_neighbors.data_ptr<int32_t>()
    );
    CUDA_CHECK(cudaGetLastError());

    auto frontier_a = torch::empty({node_count}, int_options);
    auto frontier_b = torch::empty({node_count}, int_options);
    auto frontier_count = torch::empty({1}, int_options);
    auto [source_distance, source_steps] = run_flood(
        positive_neighbors, negative_neighbors, source_seeds, barrier,
        frontier_a, frontier_b, frontier_count, stream
    );
    auto [sink_distance, sink_steps] = run_flood(
        positive_neighbors, negative_neighbors, sink_seeds, barrier,
        frontier_a, frontier_b, frontier_count, stream
    );
    return std::make_tuple(
        source_distance,
        sink_distance,
        source_steps,
        sink_steps
    );
}