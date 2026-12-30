#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <limits>
#include <array>

#include "api.h"
#include "../utils.h"
#include "../hash/hash.cuh"


namespace {

__device__ __constant__ int8_t CORNER_OFFSETS[8][3] = {
    {0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
    {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
};

__device__ __constant__ int8_t EDGE_CORNERS[12][2] = {
    {0, 1}, {1, 2}, {2, 3}, {3, 0},
    {4, 5}, {5, 6}, {6, 7}, {7, 4},
    {0, 4}, {1, 5}, {2, 6}, {3, 7},
};


template<typename Key>
__device__ __forceinline__ bool load_cell(
    const Key* __restrict__ hashmap_keys,
    const uint32_t* __restrict__ hashmap_vals,
    const size_t hashmap_size,
    const float* __restrict__ scalar_values,
    const int x,
    const int y,
    const int z,
    const int W,
    const int H,
    const int D,
    float values[8]
) {
    if (x < 0 || y < 0 || z < 0 || x + 1 >= W || y + 1 >= H || z + 1 >= D) {
        return false;
    }
    #pragma unroll
    for (int corner = 0; corner < 8; ++corner) {
        const int xx = x + CORNER_OFFSETS[corner][0];
        const int yy = y + CORNER_OFFSETS[corner][1];
        const int zz = z + CORNER_OFFSETS[corner][2];
        const size_t flat = (static_cast<size_t>(xx) * H + yy) * D + zz;
        const uint32_t index = linear_probing_lookup(
            hashmap_keys,
            hashmap_vals,
            static_cast<Key>(flat),
            hashmap_size
        );
        if (index == std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        values[corner] = scalar_values[index];
    }
    return true;
}


__device__ __forceinline__ int case_index(
    const float values[8],
    const float iso_level
) {
    int index = 0;
    #pragma unroll
    for (int corner = 0; corner < 8; ++corner) {
        if (values[corner] < iso_level) {
            index |= 1 << corner;
        }
    }
    return index;
}


template<typename Key>
__global__ void count_triangles_kernel(
    const size_t hashmap_size,
    const size_t cell_count,
    const int W,
    const int H,
    const int D,
    const Key* __restrict__ hashmap_keys,
    const uint32_t* __restrict__ hashmap_vals,
    const int32_t* __restrict__ cell_coords,
    const float* __restrict__ scalar_values,
    const int8_t* __restrict__ triangle_table,
    const float iso_level,
    int32_t* __restrict__ triangle_counts
) {
    const size_t thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= cell_count) return;

    const int x = cell_coords[thread_id * 3 + 0];
    const int y = cell_coords[thread_id * 3 + 1];
    const int z = cell_coords[thread_id * 3 + 2];
    float values[8];
    if (!load_cell(
        hashmap_keys, hashmap_vals, hashmap_size, scalar_values,
        x, y, z, W, H, D, values
    )) {
        triangle_counts[thread_id] = 0;
        return;
    }

    const int table_offset = case_index(values, iso_level) * 16;
    int entry_count = 0;
    #pragma unroll
    for (int entry = 0; entry < 16; ++entry) {
        entry_count += triangle_table[table_offset + entry] >= 0;
    }
    triangle_counts[thread_id] = entry_count / 3;
}


__device__ __forceinline__ float3 interpolate_edge(
    const int x,
    const int y,
    const int z,
    const int edge,
    const float values[8],
    const float iso_level
) {
    int corner_a = EDGE_CORNERS[edge][0];
    int corner_b = EDGE_CORNERS[edge][1];
    const int delta_sum =
        CORNER_OFFSETS[corner_b][0] - CORNER_OFFSETS[corner_a][0]
        + CORNER_OFFSETS[corner_b][1] - CORNER_OFFSETS[corner_a][1]
        + CORNER_OFFSETS[corner_b][2] - CORNER_OFFSETS[corner_a][2];
    if (delta_sum < 0) {
        const int swap = corner_a;
        corner_a = corner_b;
        corner_b = swap;
    }
    const float value_a = values[corner_a];
    const float value_b = values[corner_b];
    const float denominator = value_b - value_a;
    float t = fabsf(denominator) > 1e-12f
        ? (iso_level - value_a) / denominator
        : 0.5f;
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return make_float3(
        x + CORNER_OFFSETS[corner_a][0]
            + t * (CORNER_OFFSETS[corner_b][0] - CORNER_OFFSETS[corner_a][0]),
        y + CORNER_OFFSETS[corner_a][1]
            + t * (CORNER_OFFSETS[corner_b][1] - CORNER_OFFSETS[corner_a][1]),
        z + CORNER_OFFSETS[corner_a][2]
            + t * (CORNER_OFFSETS[corner_b][2] - CORNER_OFFSETS[corner_a][2])
    );
}


template<typename Key>
__global__ void generate_triangles_kernel(
    const size_t hashmap_size,
    const size_t cell_count,
    const int W,
    const int H,
    const int D,
    const Key* __restrict__ hashmap_keys,
    const uint32_t* __restrict__ hashmap_vals,
    const int32_t* __restrict__ cell_coords,
    const float* __restrict__ scalar_values,
    const int8_t* __restrict__ triangle_table,
    const int32_t* __restrict__ triangle_offsets,
    const float iso_level,
    float* __restrict__ vertices,
    int32_t* __restrict__ faces
) {
    const size_t thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (thread_id >= cell_count) return;

    const int x = cell_coords[thread_id * 3 + 0];
    const int y = cell_coords[thread_id * 3 + 1];
    const int z = cell_coords[thread_id * 3 + 2];
    float values[8];
    if (!load_cell(
        hashmap_keys, hashmap_vals, hashmap_size, scalar_values,
        x, y, z, W, H, D, values
    )) {
        return;
    }

    const int table_offset = case_index(values, iso_level) * 16;
    const int triangle_begin = triangle_offsets[thread_id];
    for (int local_triangle = 0; local_triangle < 5; ++local_triangle) {
        const int entry = local_triangle * 3;
        if (triangle_table[table_offset + entry] < 0) break;
        const int triangle_index = triangle_begin + local_triangle;
        #pragma unroll
        for (int vertex = 0; vertex < 3; ++vertex) {
            const int edge = triangle_table[table_offset + entry + vertex];
            const float3 position = interpolate_edge(
                x, y, z, edge, values, iso_level
            );
            const int output_vertex = triangle_index * 3 + vertex;
            vertices[output_vertex * 3 + 0] = position.x;
            vertices[output_vertex * 3 + 1] = position.y;
            vertices[output_vertex * 3 + 2] = position.z;
            faces[triangle_index * 3 + vertex] = output_vertex;
        }
    }
}


template<typename Key>
void launch_count(
    const torch::Tensor& hashmap_keys,
    const torch::Tensor& hashmap_vals,
    const torch::Tensor& cell_coords,
    const torch::Tensor& scalar_values,
    const torch::Tensor& triangle_table,
    const int W,
    const int H,
    const int D,
    const float iso_level,
    torch::Tensor& triangle_counts,
    cudaStream_t stream
) {
    const size_t cell_count = cell_coords.size(0);
    count_triangles_kernel<<<
        (cell_count + BLOCK_SIZE - 1) / BLOCK_SIZE,
        BLOCK_SIZE,
        0,
        stream
    >>>(
        hashmap_keys.size(0), cell_count, W, H, D,
        hashmap_keys.data_ptr<Key>(),
        hashmap_vals.data_ptr<uint32_t>(),
        cell_coords.data_ptr<int32_t>(),
        scalar_values.data_ptr<float>(),
        triangle_table.data_ptr<int8_t>(),
        iso_level,
        triangle_counts.data_ptr<int32_t>()
    );
}


template<typename Key>
void launch_generate(
    const torch::Tensor& hashmap_keys,
    const torch::Tensor& hashmap_vals,
    const torch::Tensor& cell_coords,
    const torch::Tensor& scalar_values,
    const torch::Tensor& triangle_table,
    const torch::Tensor& triangle_offsets,
    const int W,
    const int H,
    const int D,
    const float iso_level,
    torch::Tensor& vertices,
    torch::Tensor& faces,
    cudaStream_t stream
) {
    const size_t cell_count = cell_coords.size(0);
    generate_triangles_kernel<<<
        (cell_count + BLOCK_SIZE - 1) / BLOCK_SIZE,
        BLOCK_SIZE,
        0,
        stream
    >>>(
        hashmap_keys.size(0), cell_count, W, H, D,
        hashmap_keys.data_ptr<Key>(),
        hashmap_vals.data_ptr<uint32_t>(),
        cell_coords.data_ptr<int32_t>(),
        scalar_values.data_ptr<float>(),
        triangle_table.data_ptr<int8_t>(),
        triangle_offsets.data_ptr<int32_t>(),
        iso_level,
        vertices.data_ptr<float>(),
        faces.data_ptr<int32_t>()
    );
}

} // namespace


std::tuple<torch::Tensor, torch::Tensor> cumesh::sparse_marching_cubes(
    const torch::Tensor& hashmap_keys,
    const torch::Tensor& hashmap_vals,
    const torch::Tensor& cell_coords,
    const torch::Tensor& scalar_values,
    const torch::Tensor& triangle_table,
    int W,
    int H,
    int D,
    float iso_level
) {
    TORCH_CHECK(hashmap_keys.is_cuda(), "hashmap_keys must be CUDA");
    TORCH_CHECK(hashmap_vals.is_cuda(), "hashmap_vals must be CUDA");
    TORCH_CHECK(cell_coords.is_cuda(), "cell_coords must be CUDA");
    TORCH_CHECK(scalar_values.is_cuda(), "scalar_values must be CUDA");
    TORCH_CHECK(triangle_table.is_cuda(), "triangle_table must be CUDA");
    TORCH_CHECK(hashmap_keys.is_contiguous(), "hashmap_keys must be contiguous");
    TORCH_CHECK(hashmap_vals.is_contiguous(), "hashmap_vals must be contiguous");
    TORCH_CHECK(cell_coords.is_contiguous(), "cell_coords must be contiguous");
    TORCH_CHECK(scalar_values.is_contiguous(), "scalar_values must be contiguous");
    TORCH_CHECK(triangle_table.is_contiguous(), "triangle_table must be contiguous");
    TORCH_CHECK(hashmap_vals.scalar_type() == torch::kUInt32, "hashmap_vals must be uint32");
    TORCH_CHECK(cell_coords.scalar_type() == torch::kInt32, "cell_coords must be int32");
    TORCH_CHECK(scalar_values.scalar_type() == torch::kFloat32, "scalar_values must be float32");
    TORCH_CHECK(triangle_table.scalar_type() == torch::kInt8, "triangle_table must be int8");
    TORCH_CHECK(cell_coords.dim() == 2 && cell_coords.size(1) == 3, "cell_coords must have shape [M, 3]");
    TORCH_CHECK(scalar_values.dim() == 1, "scalar_values must have shape [N]");
    TORCH_CHECK(triangle_table.sizes() == torch::IntArrayRef({256, 16}), "triangle_table must have shape [256, 16]");
    TORCH_CHECK(W > 1 && H > 1 && D > 1, "grid dimensions must exceed one");

    const int64_t cell_count = cell_coords.size(0);
    auto float_options = torch::TensorOptions().dtype(torch::kFloat32).device(cell_coords.device());
    auto int_options = torch::TensorOptions().dtype(torch::kInt32).device(cell_coords.device());
    if (cell_count == 0) {
        return std::make_tuple(
            torch::empty({0, 3}, float_options),
            torch::empty({0, 3}, int_options)
        );
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto triangle_counts = torch::empty({cell_count + 1}, int_options);
    auto triangle_offsets = torch::empty({cell_count + 1}, int_options);
    CUDA_CHECK(cudaMemsetAsync(
        triangle_counts.data_ptr<int32_t>() + cell_count,
        0,
        sizeof(int32_t),
        stream
    ));

    if (hashmap_keys.scalar_type() == torch::kUInt32) {
        launch_count<uint32_t>(
            hashmap_keys, hashmap_vals, cell_coords, scalar_values,
            triangle_table, W, H, D, iso_level, triangle_counts, stream
        );
    } else if (hashmap_keys.scalar_type() == torch::kUInt64) {
        launch_count<uint64_t>(
            hashmap_keys, hashmap_vals, cell_coords, scalar_values,
            triangle_table, W, H, D, iso_level, triangle_counts, stream
        );
    } else {
        TORCH_CHECK(false, "hashmap_keys must be uint32 or uint64");
    }
    CUDA_CHECK(cudaGetLastError());

    size_t temporary_bytes = 0;
    cub::DeviceScan::ExclusiveSum(
        nullptr,
        temporary_bytes,
        triangle_counts.data_ptr<int32_t>(),
        triangle_offsets.data_ptr<int32_t>(),
        cell_count + 1,
        stream
    );
    cumesh::Buffer<char> temporary;
    temporary.resize(temporary_bytes);
    cub::DeviceScan::ExclusiveSum(
        temporary.ptr,
        temporary_bytes,
        triangle_counts.data_ptr<int32_t>(),
        triangle_offsets.data_ptr<int32_t>(),
        cell_count + 1,
        stream
    );

    int32_t triangle_count = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &triangle_count,
        triangle_offsets.data_ptr<int32_t>() + cell_count,
        sizeof(int32_t),
        cudaMemcpyDeviceToHost,
        stream
    ));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    TORCH_CHECK(triangle_count >= 0, "marching-cubes triangle count overflowed int32");
    TORCH_CHECK(triangle_count <= std::numeric_limits<int32_t>::max() / 9,
                "legacy marching-cubes triangle-soup offsets exceed int32; use indexed=True");

    auto vertices = torch::empty({static_cast<int64_t>(triangle_count) * 3, 3}, float_options);
    auto faces = torch::empty({triangle_count, 3}, int_options);
    if (triangle_count == 0) {
        return std::make_tuple(vertices, faces);
    }

    if (hashmap_keys.scalar_type() == torch::kUInt32) {
        launch_generate<uint32_t>(
            hashmap_keys, hashmap_vals, cell_coords, scalar_values,
            triangle_table, triangle_offsets, W, H, D, iso_level,
            vertices, faces, stream
        );
    } else {
        launch_generate<uint64_t>(
            hashmap_keys, hashmap_vals, cell_coords, scalar_values,
            triangle_table, triangle_offsets, W, H, D, iso_level,
            vertices, faces, stream
        );
    }
    CUDA_CHECK(cudaGetLastError());
    return std::make_tuple(vertices, faces);
}


namespace {

    constexpr uint64_t EMPTY_VERTEX_KEY = std::numeric_limits<uint64_t>::max();

    // Low two bits distinguish a grid vertex from the three positive grid edges.
    // Test the *computed position*, not t: adding t to a large integer can round
    // onto an endpoint even though t is strictly between zero and one.
    __device__ __forceinline__ uint64_t indexed_vertex_key(
        int x, int y, int z, int edge, const float values[8],
        float iso_level, int H, int D
    ) {
        const float3 p = interpolate_edge(x, y, z, edge, values, iso_level);
        const int a = EDGE_CORNERS[edge][0];
        const int b = EDGE_CORNERS[edge][1];
        int lower[3] = {
            x + min(CORNER_OFFSETS[a][0], CORNER_OFFSETS[b][0]),
            y + min(CORNER_OFFSETS[a][1], CORNER_OFFSETS[b][1]),
            z + min(CORNER_OFFSETS[a][2], CORNER_OFFSETS[b][2])
        };
        const int axis = CORNER_OFFSETS[a][0] != CORNER_OFFSETS[b][0] ? 0
            : (CORNER_OFFSETS[a][1] != CORNER_OFFSETS[b][1] ? 1 : 2);
        const float coordinate = axis == 0 ? p.x : (axis == 1 ? p.y : p.z);
        uint64_t kind = axis + 1;
        if (coordinate == static_cast<float>(lower[axis])) {
            kind = 0;
        } else if (coordinate == static_cast<float>(lower[axis] + 1)) {
            ++lower[axis];
            kind = 0;
        }
        return (((static_cast<uint64_t>(lower[0]) * H + lower[1]) * D
            + lower[2]) << 2) | kind;
    }

    template<typename Key>
    __global__ void indexed_count_kernel(
        size_t cell_count, size_t scalar_capacity, int W, int H, int D,
        const Key* scalar_keys, const uint32_t* scalar_indices,
        const int32_t* cells, const float* values, const int8_t* table,
        float iso, uint8_t* cases, int64_t* counts
    ) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= cell_count) return;
        float samples[8];
        int c = 0;
        if (load_cell(scalar_keys, scalar_indices, scalar_capacity, values,
                      cells[3 * i], cells[3 * i + 1], cells[3 * i + 2],
                      W, H, D, samples)) {
            c = case_index(samples, iso);
        }
        cases[i] = c;
        int count = 0;
        for (int j = 0; j < 15; j += 3) {
            count += table[c * 16 + j] >= 0;
        }
        counts[i] = count;
    }

    __device__ __forceinline__ void insert_vertex_key(
        uint64_t key, uint64_t* keys, size_t capacity, size_t probe_limit,
        int32_t* overflow
    ) {
        size_t slot = hash(key, capacity);
        for (size_t probe = 0; probe < probe_limit; ++probe) {
            const uint64_t previous = atomicCAS(
                reinterpret_cast<unsigned long long*>(keys + slot),
                static_cast<unsigned long long>(EMPTY_VERTEX_KEY),
                static_cast<unsigned long long>(key)
            );
            if (previous == EMPTY_VERTEX_KEY || previous == key) return;
            if (++slot == capacity) slot = 0;
        }
        atomicExch(overflow, 1);
    }

    template<typename Key, bool Insert>
    __global__ void indexed_edges_kernel(
        size_t cell_count, size_t scalar_capacity, int W, int H, int D,
        const Key* scalar_keys, const uint32_t* scalar_indices,
        const int32_t* cells, const float* values, const int8_t* table,
        float iso, const uint8_t* cases, const int64_t* triangle_offsets,
        uint64_t* vertex_keys, const int64_t* vertex_ids, size_t capacity,
        size_t probe_limit, int32_t* overflow, int32_t* faces
    ) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= cell_count) return;
        const int c = cases[i];
        if (c == 0 || c == 255) return;
        const int x = cells[3 * i], y = cells[3 * i + 1], z = cells[3 * i + 2];
        float samples[8];
        if (!load_cell(scalar_keys, scalar_indices, scalar_capacity, values,
                       x, y, z, W, H, D, samples)) return;
        int edge_mask = 0;
        int32_t edge_ids[12];
        const int64_t begin = Insert ? 0 : 3 * triangle_offsets[i];
        for (int j = 0; j < 15; ++j) {
            const int edge = table[c * 16 + j];
            if (edge < 0) break;
            if (!(edge_mask & (1 << edge))) {
                const uint64_t key = indexed_vertex_key(x, y, z, edge, samples, iso, H, D);
                if constexpr (Insert) {
                    insert_vertex_key(key, vertex_keys, capacity, probe_limit, overflow);
                } else {
                    edge_ids[edge] = static_cast<int32_t>(
                        linear_probing_lookup(vertex_keys, vertex_ids, key, capacity));
                }
                edge_mask |= 1 << edge;
            }
            if constexpr (!Insert) faces[begin + j] = edge_ids[edge];
        }
    }

    struct OccupiedVertex {
        __host__ __device__ int64_t operator()(uint64_t key) const {
            return key != EMPTY_VERTEX_KEY;
        }
    };

    template<typename Key>
    __global__ void indexed_vertices_kernel(
        size_t capacity, const uint64_t* keys, const int64_t* ids,
        size_t scalar_capacity, const Key* scalar_keys,
        const uint32_t* scalar_indices, const float* values,
        float iso, int H, int D, float* vertices
    ) {
        const size_t slot = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (slot >= capacity || keys[slot] == EMPTY_VERTEX_KEY) return;
        const uint64_t key = keys[slot];
        const int kind = key & 3;
        const uint64_t flat = key >> 2;
        const int z = flat % D;
        const int y = (flat / D) % H;
        const int x = flat / D / H;
        float3 position = make_float3(x, y, z);
        if (kind) {
            const uint64_t stride = kind == 1 ? static_cast<uint64_t>(H) * D
                : (kind == 2 ? static_cast<uint64_t>(D) : 1);
            const uint32_t a = linear_probing_lookup(
                scalar_keys, scalar_indices, static_cast<Key>(flat), scalar_capacity);
            const uint32_t b = linear_probing_lookup(
                scalar_keys, scalar_indices, static_cast<Key>(flat + stride), scalar_capacity);
            float samples[8];
            samples[0] = values[a];
            samples[kind == 1 ? 1 : (kind == 2 ? 3 : 4)] = values[b];
            position = interpolate_edge(x, y, z, kind == 1 ? 0 : (kind == 2 ? 3 : 8),
                                        samples, iso);
        }
        const int64_t offset = ids[slot] * 3;
        vertices[offset] = position.x;
        vertices[offset + 1] = position.y;
        vertices[offset + 2] = position.z;
    }

    // Events are optional; normal extraction does not synchronize after emission.
    struct IndexedTimer {
        bool enabled;
        std::array<cudaEvent_t, 5> events{};
        explicit IndexedTimer(bool enabled) : enabled(enabled) {
            if (enabled) {
                for (auto& event : events) CUDA_CHECK(cudaEventCreate(&event));
            }
        }
        ~IndexedTimer() {
            for (auto event : events) if (event) cudaEventDestroy(event);
        }
        void mark(int i, cudaStream_t stream) {
            if (enabled) CUDA_CHECK(cudaEventRecord(events[i], stream));
        }
        std::vector<double> finish() {
            std::vector<double> result(4, 0.0);
            if (enabled) {
                CUDA_CHECK(cudaEventSynchronize(events[4]));
                for (int i = 0; i < 4; ++i) {
                    float ms = 0;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, events[i], events[i + 1]));
                    result[i] = ms;
                }
            }
            return result;
        }
    };

    template<typename Key>
    std::tuple<torch::Tensor, torch::Tensor, std::vector<double>> indexed_extract(
        const torch::Tensor& scalar_keys, const torch::Tensor& scalar_indices,
        const torch::Tensor& cells, const torch::Tensor& values,
        const torch::Tensor& table, int W, int H, int D, float iso, bool profile
    ) {
        const int64_t cell_count = cells.size(0);
        auto options = cells.options();
        auto vertices = torch::empty({0, 3}, options.dtype(torch::kFloat32));
        auto faces = torch::empty({0, 3}, options.dtype(torch::kInt32));
        if (!cell_count) return {vertices, faces, std::vector<double>(4, 0.0)};
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        IndexedTimer timer(profile);
        timer.mark(0, stream);
        auto cases = torch::empty({cell_count}, options.dtype(torch::kUInt8));
        auto offsets = torch::empty({cell_count + 1}, options.dtype(torch::kInt64));
        CUDA_CHECK(cudaMemsetAsync(offsets.data_ptr<int64_t>() + cell_count, 0,
                                   sizeof(int64_t), stream));
        const auto blocks = (cell_count + BLOCK_SIZE - 1) / BLOCK_SIZE;
        indexed_count_kernel<Key><<<blocks, BLOCK_SIZE, 0, stream>>>(
            cell_count, scalar_keys.numel(), W, H, D,
            scalar_keys.data_ptr<Key>(), scalar_indices.data_ptr<uint32_t>(),
            cells.data_ptr<int32_t>(), values.data_ptr<float>(), table.data_ptr<int8_t>(),
            iso, cases.data_ptr<uint8_t>(), offsets.data_ptr<int64_t>());
        CUDA_CHECK(cudaGetLastError());
        size_t temporary_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, temporary_bytes,
            offsets.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), cell_count + 1, stream));
        auto temporary = torch::empty({static_cast<int64_t>(temporary_bytes)},
                                     options.dtype(torch::kUInt8));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temporary.data_ptr(), temporary_bytes,
            offsets.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), cell_count + 1, stream));
        int64_t triangle_count = 0;
        CUDA_CHECK(cudaMemcpyAsync(&triangle_count, offsets.data_ptr<int64_t>() + cell_count,
                                  sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        temporary = torch::Tensor();
        timer.mark(1, stream);
        if (!triangle_count) {
            for (int i = 2; i < 5; ++i) timer.mark(i, stream);
            return {vertices, faces, timer.finish()};
        }
        TORCH_CHECK(triangle_count <= std::numeric_limits<int64_t>::max() / 6,
                    "marching-cubes triangle count exceeds int64 capacity");

        // Closed surfaces typically have V ~= F/2. Start at F slots, but retry
        // sparsely connected inputs rather than allocating the worst-case 6F.
        const int64_t maximum_capacity = std::max<int64_t>(128, triangle_count * 6);
        int64_t capacity = std::max<int64_t>(128, triangle_count);
        torch::Tensor keys;
        auto overflow = torch::empty({1}, options.dtype(torch::kInt32));
        while (true) {
            keys = torch::empty({capacity + 1}, options.dtype(torch::kUInt64));
            CUDA_CHECK(cudaMemsetAsync(keys.data_ptr(), 0xff, (capacity + 1) * sizeof(uint64_t), stream));
            CUDA_CHECK(cudaMemsetAsync(overflow.data_ptr(), 0, sizeof(int32_t), stream));
            const size_t probe_limit = capacity == maximum_capacity ? capacity : 128;
            indexed_edges_kernel<Key, true><<<blocks, BLOCK_SIZE, 0, stream>>>(
                cell_count, scalar_keys.numel(), W, H, D,
                scalar_keys.data_ptr<Key>(), scalar_indices.data_ptr<uint32_t>(),
                cells.data_ptr<int32_t>(), values.data_ptr<float>(), table.data_ptr<int8_t>(),
                iso, cases.data_ptr<uint8_t>(), nullptr, keys.data_ptr<uint64_t>(), nullptr,
                capacity, probe_limit, overflow.data_ptr<int32_t>(), nullptr);
            CUDA_CHECK(cudaGetLastError());
            int32_t did_overflow = 0;
            CUDA_CHECK(cudaMemcpyAsync(&did_overflow, overflow.data_ptr(), sizeof(int32_t),
                                      cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (!did_overflow) break;
            TORCH_CHECK(capacity < maximum_capacity, "marching-cubes vertex hash insertion failed");
            keys = torch::Tensor();
            capacity += std::min(capacity, maximum_capacity - capacity);
        }
        timer.mark(2, stream);
        auto ids = torch::empty({capacity + 1}, options.dtype(torch::kInt64));
        using Occupancy = cub::TransformInputIterator<int64_t, OccupiedVertex, const uint64_t*>;
        Occupancy occupied(keys.data_ptr<uint64_t>(), OccupiedVertex{});
        temporary_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, temporary_bytes, occupied,
            ids.data_ptr<int64_t>(), capacity + 1, stream));
        temporary = torch::empty({static_cast<int64_t>(temporary_bytes)}, options.dtype(torch::kUInt8));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temporary.data_ptr(), temporary_bytes, occupied,
            ids.data_ptr<int64_t>(), capacity + 1, stream));
        int64_t vertex_count = 0;
        CUDA_CHECK(cudaMemcpyAsync(&vertex_count, ids.data_ptr<int64_t>() + capacity,
                                  sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        TORCH_CHECK(vertex_count < std::numeric_limits<int32_t>::max(),
                    "indexed marching-cubes vertex count exceeds int32");
        temporary = torch::Tensor();
        timer.mark(3, stream);
        vertices = torch::empty({vertex_count, 3}, options.dtype(torch::kFloat32));
        faces = torch::empty({triangle_count, 3}, options.dtype(torch::kInt32));
        indexed_vertices_kernel<Key><<<(capacity + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
            capacity, keys.data_ptr<uint64_t>(), ids.data_ptr<int64_t>(),
            scalar_keys.numel(), scalar_keys.data_ptr<Key>(), scalar_indices.data_ptr<uint32_t>(),
            values.data_ptr<float>(), iso, H, D, vertices.data_ptr<float>());
        CUDA_CHECK(cudaGetLastError());
        indexed_edges_kernel<Key, false><<<blocks, BLOCK_SIZE, 0, stream>>>(
            cell_count, scalar_keys.numel(), W, H, D,
            scalar_keys.data_ptr<Key>(), scalar_indices.data_ptr<uint32_t>(),
            cells.data_ptr<int32_t>(), values.data_ptr<float>(), table.data_ptr<int8_t>(),
            iso, cases.data_ptr<uint8_t>(), offsets.data_ptr<int64_t>(),
            keys.data_ptr<uint64_t>(), ids.data_ptr<int64_t>(), capacity, 0, nullptr,
            faces.data_ptr<int32_t>());
        CUDA_CHECK(cudaGetLastError());
        timer.mark(4, stream);
        return {vertices, faces, timer.finish()};
    }

} // namespace


std::tuple<torch::Tensor, torch::Tensor, std::vector<double>> cumesh::sparse_marching_cubes_indexed(
    const torch::Tensor& hashmap_keys, const torch::Tensor& hashmap_vals,
    const torch::Tensor& cell_coords, const torch::Tensor& scalar_values,
    const torch::Tensor& triangle_table, int W, int H, int D, float iso_level,
    bool profile
) {
    TORCH_CHECK(cell_coords.is_cuda(), "cell_coords must be CUDA");
    const c10::cuda::CUDAGuard guard(cell_coords.device());
    for (const auto& tensor : {hashmap_keys, hashmap_vals, cell_coords, scalar_values, triangle_table}) {
        TORCH_CHECK(tensor.device() == cell_coords.device(), "all tensors must share a CUDA device");
        TORCH_CHECK(tensor.is_contiguous(), "all tensors must be contiguous");
    }
    TORCH_CHECK(hashmap_keys.dim() == 1 && hashmap_vals.dim() == 1
                && hashmap_keys.numel() == hashmap_vals.numel()
                && hashmap_keys.numel() > scalar_values.numel(),
                "scalar hash must be one-dimensional with spare capacity");
    TORCH_CHECK(hashmap_vals.scalar_type() == torch::kUInt32, "hashmap_vals must be uint32");
    TORCH_CHECK(cell_coords.scalar_type() == torch::kInt32 && cell_coords.dim() == 2
                && cell_coords.size(1) == 3, "cell_coords must be int32 [M, 3]");
    TORCH_CHECK(scalar_values.scalar_type() == torch::kFloat32 && scalar_values.dim() == 1,
                "scalar_values must be float32 [N]");
    TORCH_CHECK(scalar_values.numel() < std::numeric_limits<uint32_t>::max(),
                "scalar sample count exceeds uint32");
    TORCH_CHECK(triangle_table.scalar_type() == torch::kInt8
                && triangle_table.sizes() == torch::IntArrayRef({256, 16}),
                "triangle_table must be int8 [256, 16]");
    TORCH_CHECK(W > 1 && H > 1 && D > 1 && W <= (1 << 24) && H <= (1 << 24) && D <= (1 << 24),
                "grid dimensions must be in [2, 2**24] for exact grid coordinates");
    TORCH_CHECK(static_cast<uint64_t>(W) * H <=
                (std::numeric_limits<uint64_t>::max() / 4) / D,
                "grid volume exceeds uint64 edge-key capacity");
    if (hashmap_keys.scalar_type() == torch::kUInt32) {
        TORCH_CHECK(static_cast<uint64_t>(W) * H * D < std::numeric_limits<uint32_t>::max(),
                    "grid requires uint64 scalar keys");
        return indexed_extract<uint32_t>(hashmap_keys, hashmap_vals, cell_coords,
            scalar_values, triangle_table, W, H, D, iso_level, profile);
    }
    TORCH_CHECK(hashmap_keys.scalar_type() == torch::kUInt64, "hashmap_keys must be uint32 or uint64");
    return indexed_extract<uint64_t>(hashmap_keys, hashmap_vals, cell_coords,
        scalar_values, triangle_table, W, H, D, iso_level, profile);
}
