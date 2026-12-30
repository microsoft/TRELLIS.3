#pragma once

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>


#define BLOCK_SIZE 256


#define CUDA_CHECK(call)                                \
do {                                                    \
    const cudaError_t error_code = call;                \
    if (error_code != cudaSuccess) {                    \
        TORCH_CHECK(false,                              \
            "[CuMesh] CUDA error:\n",                   \
            "    File:       ", __FILE__, "\n",         \
            "    Line:       ", __LINE__, "\n",         \
            "    Error code: ", error_code, "\n",       \
            "    Error text: ",                         \
            cudaGetErrorString(error_code), "\n");      \
    }                                                   \
} while (0)

namespace cumesh {


/**
 * A device-agnostic typed buffer backed by a torch::Tensor of bytes.
 *
 * Storage: internally holds a 1-D `kUInt8` tensor of length
 * `capacity * sizeof(T)`. The public `ptr` is `reinterpret_cast<T*>` of
 * the underlying data, refreshed on every (re)allocation so hot paths
 * keep doing `buf.ptr[i]` with zero overhead.
 *
 * Device: the buffer lives on whichever device its tensor was allocated
 * on. `init(cap)` defaults to CUDA for back-compat with all pre-existing
 * GPU code; pass `c10::Device(c10::kCPU)` to allocate on host instead.
 * `to(device, non_blocking)` moves the storage between devices in place
 * via `Tensor::to()`.
 *
 * RAII: storage is owned by the `tensor_` member; destruction is automatic
 * via torch's caching allocator (no explicit cudaFree). Copy is deleted
 * (two Buffers must not alias the same storage through `ptr`); move is
 * defaulted (it propagates the tensor refcount).
 */
template<typename T>
struct Buffer {
    T*     ptr      = nullptr;
    size_t size     = 0;
    size_t capacity = 0;

    Buffer() noexcept = default;
    ~Buffer() noexcept = default;

    // No copying: shallow-copying `ptr` would alias storage.
    Buffer(const Buffer&)            = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept
        : ptr(other.ptr),
          size(other.size),
          capacity(other.capacity),
          tensor_(std::move(other.tensor_)) {
        other.ptr = nullptr; other.size = 0; other.capacity = 0;
    }

    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            tensor_   = std::move(other.tensor_);
            ptr       = other.ptr;
            size      = other.size;
            capacity  = other.capacity;
            other.ptr = nullptr; other.size = 0; other.capacity = 0;
        }
        return *this;
    }

    bool is_empty() const {
        return size == 0;
    }

    // Allocate `capacity` elements on `device` (default: current CUDA device).
    void init(size_t capacity, c10::Device device = c10::Device(c10::kCUDA)) {
        tensor_ = torch::empty(
            {static_cast<int64_t>(capacity * sizeof(T))},
            torch::TensorOptions().dtype(torch::kUInt8).device(device));
        ptr = reinterpret_cast<T*>(tensor_.data_ptr());
        this->capacity = capacity;
        // `size` deliberately left unchanged; mirrors prior init() behavior
        // (callers set size via resize() or explicit assignment).
    }

    void free() {
        tensor_  = torch::Tensor();
        ptr      = nullptr;
        size     = 0;
        capacity = 0;
    }

    // Returns the device the storage lives on, or CUDA if unallocated.
    c10::Device device() const {
        return tensor_.defined() ? tensor_.device()
                                 : c10::Device(c10::kCUDA);
    }

    // Move the underlying storage to `device` in place. Refreshes `ptr`.
    // No-op when already on the requested device.
    void to(c10::Device device, bool non_blocking = false) {
        if (!tensor_.defined() || tensor_.device() == device) return;
        tensor_ = tensor_.to(device, /*non_blocking=*/non_blocking);
        ptr = reinterpret_cast<T*>(tensor_.data_ptr());
    }

    // Borrow the underlying bytes as a typed view (zero-copy). Caller is
    // responsible for not aliasing writes through the view.
    torch::Tensor as_tensor(at::ScalarType dtype, c10::IntArrayRef shape) const {
        if (!tensor_.defined() || size == 0) {
            return torch::empty(shape,
                torch::TensorOptions().dtype(dtype).device(device()));
        }
        // Limit the byte view to the live region (`size`), not capacity.
        const int64_t live_bytes = static_cast<int64_t>(size * sizeof(T));
        return tensor_.narrow(0, 0, live_bytes).view(dtype).view(shape);
    }

    // Internal accessor for swap_buffers and similar low-level utilities.
    torch::Tensor& storage_tensor() { return tensor_; }
    const torch::Tensor& storage_tensor() const { return tensor_; }

    void resize(size_t size) {
        if (size > capacity) {
            const c10::Device dev = device();
            free();
            init(size, dev);
        }
        this->size = size;
    }

    void extend(size_t n) {
        const size_t new_size = n + this->size;
        if (new_size > capacity) {
            const c10::Device dev = device();
            torch::Tensor new_tensor = torch::empty(
                {static_cast<int64_t>(new_size * sizeof(T))},
                torch::TensorOptions().dtype(torch::kUInt8).device(dev));
            if (this->size > 0) {
                const int64_t live_bytes = static_cast<int64_t>(this->size * sizeof(T));
                new_tensor.narrow(0, 0, live_bytes).copy_(
                    tensor_.narrow(0, 0, live_bytes), /*non_blocking=*/true);
            }
            tensor_   = std::move(new_tensor);
            ptr       = reinterpret_cast<T*>(tensor_.data_ptr());
            capacity  = new_size;
        }
        this->size = new_size;
    }

    void zero() {
        if (size == 0) return;
        if (tensor_.is_cuda()) {
            cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
            CUDA_CHECK(cudaMemsetAsync(ptr, 0, size * sizeof(T), stream));
        } else {
            std::memset(ptr, 0, size * sizeof(T));
        }
    }

    void fill(T val) {
        if (size == 0) return;
        if (tensor_.is_cuda()) {
            cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
            std::vector<T> tmp(size, val);
            CUDA_CHECK(cudaMemcpyAsync(ptr, tmp.data(), size * sizeof(T),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
        } else {
            std::fill_n(ptr, size, val);
        }
    }

    // Adopt an existing uint8 byte tensor as backing storage (zero-copy).
    void adopt(const torch::Tensor& bytes) {
        free();
        const int64_t nb = bytes.numel();
        const size_t n = static_cast<size_t>(nb) / sizeof(T);
        tensor_ = bytes;
        ptr = reinterpret_cast<T*>(tensor_.data_ptr());
        size = n;
        capacity = n;
    }

private:
    torch::Tensor tensor_;  // 1-D kUInt8 storage; owns the allocation.
};


/**
 * Swap the contents of two buffers. Storage is byte-typed under the hood,
 * so cross-type swap just exchanges the underlying tensors and recomputes
 * the per-buffer element counts from the byte sizes.
 */
template<typename T1, typename T2>
void swap_buffers(Buffer<T1>& b1, Buffer<T2>& b2) {
    const size_t b1_capacity_bytes = b1.capacity * sizeof(T1);
    const size_t b2_capacity_bytes = b2.capacity * sizeof(T2);
    const size_t b1_size_bytes     = b1.size     * sizeof(T1);
    const size_t b2_size_bytes     = b2.size     * sizeof(T2);

    std::swap(b1.storage_tensor(), b2.storage_tensor());
    b1.ptr = b1.storage_tensor().defined()
        ? reinterpret_cast<T1*>(b1.storage_tensor().data_ptr()) : nullptr;
    b2.ptr = b2.storage_tensor().defined()
        ? reinterpret_cast<T2*>(b2.storage_tensor().data_ptr()) : nullptr;
    b1.capacity = b2_capacity_bytes / sizeof(T1);
    b2.capacity = b1_capacity_bytes / sizeof(T2);
    b1.size     = b2_size_bytes     / sizeof(T1);
    b2.size     = b1_size_bytes     / sizeof(T2);
}


} // namespace cumesh
