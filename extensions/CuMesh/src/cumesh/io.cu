#include "cumesh.h"


namespace cumesh {


template <typename T>
struct TorchTypeMapping;

template <> struct TorchTypeMapping<int> {
    static constexpr auto scalar_type = torch::kInt32;
    static constexpr int sizeof_scalar = 4;
    static constexpr int channels = 1;
};

template <> struct TorchTypeMapping<char> {
    static constexpr auto scalar_type = torch::kInt8;
    static constexpr int sizeof_scalar = 1;
    static constexpr int channels = 1;
};

template <> struct TorchTypeMapping<uint8_t> {
    static constexpr auto scalar_type = torch::kUInt8;
    static constexpr int sizeof_scalar = 1;
    static constexpr int channels = 1;
};

template <> struct TorchTypeMapping<float> {
    static constexpr auto scalar_type = torch::kFloat32;
    static constexpr int sizeof_scalar = 4;
    static constexpr int channels = 1;
};

template <> struct TorchTypeMapping<uint64_t> {
    static constexpr auto scalar_type = torch::kInt32;
    static constexpr int sizeof_scalar = 4;
    static constexpr int channels = 2;
};

template <> struct TorchTypeMapping<int2> {
    static constexpr auto scalar_type = torch::kInt32;
    static constexpr int sizeof_scalar = 4;
    static constexpr int channels = 2;
};

template <> struct TorchTypeMapping<int3> {
    static constexpr auto scalar_type = torch::kInt32;
    static constexpr int sizeof_scalar = 4;
    static constexpr int channels = 3;
};

template <> struct TorchTypeMapping<float2> {
    static constexpr auto scalar_type = torch::kFloat32;
    static constexpr int sizeof_scalar = 4;
    static constexpr int channels = 2;
};

template <> struct TorchTypeMapping<float3> {
    static constexpr auto scalar_type = torch::kFloat32;
    static constexpr int sizeof_scalar = 4;
    static constexpr int channels = 3;
};

template <> struct TorchTypeMapping<float4> {
    static constexpr auto scalar_type = torch::kFloat32;
    static constexpr int sizeof_scalar = 4;
    static constexpr int channels = 4;
};


template<typename T>
static torch::Tensor buffer_to_tensor(const Buffer<T>& buffer, c10::Device fallback_device) {
    using Mapping = TorchTypeMapping<T>;

    int64_t count = static_cast<int64_t>(buffer.size);
    std::vector<int64_t> shape;
    if (Mapping::channels == 1) {
        shape = {count}; // 1D Tensor
    } else {
        shape = {count, Mapping::channels}; // 2D Tensor [N, C]
    }

    const c10::Device dev = buffer.storage_tensor().defined() ? buffer.device() : fallback_device;
    auto options = torch::dtype(Mapping::scalar_type).device(dev);
    auto tensor = torch::empty(shape, options);

    static constexpr int dst_bytes = Mapping::sizeof_scalar * Mapping::channels;
    if (count == 0) {
        return tensor;
    }
    if (dev.type() == c10::kCPU) {
        if (sizeof(T) == dst_bytes) {
            std::memcpy(tensor.data_ptr(), buffer.ptr, count * sizeof(T));
        } else {
            const char* src = reinterpret_cast<const char*>(buffer.ptr);
            char* dst = reinterpret_cast<char*>(tensor.data_ptr());
            for (int64_t i = 0; i < count; ++i) {
                std::memcpy(dst + i * dst_bytes, src + i * sizeof(T), dst_bytes);
            }
        }
    } else {
        if (sizeof(T) == dst_bytes) {
            CUDA_CHECK(cudaMemcpy(
                tensor.data_ptr(),
                buffer.ptr,
                count * sizeof(T),
                cudaMemcpyDeviceToDevice
            ));
        } else {
            CUDA_CHECK(cudaMemcpy2D(
                tensor.data_ptr(),
                dst_bytes,
                buffer.ptr,
                sizeof(T),
                dst_bytes,
                count,
                cudaMemcpyDeviceToDevice
            ));
        }
    }

    return tensor;
}


void CuMesh::init(const torch::Tensor& vertices, const torch::Tensor& faces) {
    this->clear_cache();
    // init() is device-agnostic by design: the mesh adopts whatever device
    // its input tensors live on. CPU init lets dataloader workers build a
    // mesh + BVH off the GPU, then `.to('cuda')` for query kernels.
    TORCH_CHECK(vertices.device() == faces.device(),
                "init: vertices and faces must share a device (got ",
                vertices.device().str(), " vs ", faces.device().str(), ")");
    TORCH_CHECK(vertices.scalar_type() == torch::kFloat32,
                "init: vertices must be float32");
    TORCH_CHECK(faces.scalar_type() == torch::kInt32,
                "init: faces must be int32");
    TORCH_CHECK(vertices.dim() == 2 && vertices.size(1) == 3,
                "init: vertices must be [V, 3]");
    TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3,
                "init: faces must be [F, 3]");

    const c10::Device dev = vertices.device();
    const size_t num_vertices = static_cast<size_t>(vertices.size(0));
    const size_t num_faces    = static_cast<size_t>(faces.size(0));

    // Allocate buffers on the input device (clear_cache freed previous storage).
    this->vertices.init(num_vertices, dev);
    this->vertices.size = num_vertices;
    this->faces.init(num_faces, dev);
    this->faces.size = num_faces;

    auto v_src = vertices.contiguous();
    auto f_src = faces.contiguous();
    if (num_vertices > 0) {
        const int64_t bytes = static_cast<int64_t>(num_vertices) * static_cast<int64_t>(sizeof(float3));
        auto src_bytes = torch::from_blob(
            v_src.data_ptr(), {bytes},
            torch::TensorOptions().dtype(torch::kUInt8).device(dev));
        this->vertices.storage_tensor().narrow(0, 0, bytes).copy_(src_bytes);
    }
    if (num_faces > 0) {
        const int64_t bytes = static_cast<int64_t>(num_faces) * static_cast<int64_t>(sizeof(int3));
        auto src_bytes = torch::from_blob(
            f_src.data_ptr(), {bytes},
            torch::TensorOptions().dtype(torch::kUInt8).device(dev));
        this->faces.storage_tensor().narrow(0, 0, bytes).copy_(src_bytes);
    }
}


std::tuple<torch::Tensor, torch::Tensor> CuMesh::read() {
    auto vertices = buffer_to_tensor(this->vertices, this->device());
    auto faces = buffer_to_tensor(this->faces, this->device());
    return std::make_tuple(vertices, faces);
}


torch::Tensor CuMesh::read_face_normals() {
    auto face_normals = buffer_to_tensor(this->face_normals, this->device());
    return face_normals;
}


torch::Tensor CuMesh::read_vertex_normals() {
    auto vertex_normals = buffer_to_tensor(this->vertex_normals, this->device());
    return vertex_normals;
}


torch::Tensor CuMesh::read_edge_normals() {
    auto edge_normals = buffer_to_tensor(this->edge_normals, this->device());
    return edge_normals;
}


torch::Tensor CuMesh::read_edges() {
    auto edges = buffer_to_tensor(this->edges, this->device());
    return edges;
}


torch::Tensor CuMesh::read_boundaries() {
    auto boundaries = buffer_to_tensor(this->boundaries, this->device());
    return boundaries;
}


torch::Tensor CuMesh::read_manifold_face_adjacency() {
    auto manifold_face_adj = buffer_to_tensor(this->manifold_face_adj, this->device());
    return manifold_face_adj;
}


torch::Tensor CuMesh::read_manifold_boundary_adjacency() {
    auto manifold_bound_adj = buffer_to_tensor(this->manifold_bound_adj, this->device());
    return manifold_bound_adj;
}

  
std::tuple<int, torch::Tensor> CuMesh::read_connected_components() {
    auto conn_comp_ids_tensor = buffer_to_tensor(this->conn_comp_ids, this->device());
    return std::make_tuple(this->num_conn_comps, conn_comp_ids_tensor);
}


std::tuple<int, torch::Tensor> CuMesh::read_boundary_connected_components() {
    auto bound_conn_comp_ids_tensor = buffer_to_tensor(this->bound_conn_comp_ids, this->device());
    return std::make_tuple(this->num_bound_conn_comps, bound_conn_comp_ids_tensor);
}


std::tuple<int, torch::Tensor, torch::Tensor> CuMesh::read_boundary_loops() {
    auto loop_boundaries_tensor = buffer_to_tensor(this->loop_boundaries, this->device());
    auto loop_boundaries_offset_tensor = buffer_to_tensor(this->loop_boundaries_offset, this->device());
    return std::make_tuple(this->num_bound_loops, loop_boundaries_tensor, loop_boundaries_offset_tensor);
}


std::unordered_map<std::string, torch::Tensor> CuMesh::read_all_cache() {
    std::unordered_map<std::string, torch::Tensor> cache;
    const c10::Device dev = this->device();
    cache["face_areas"] = buffer_to_tensor(this->face_areas, dev);
    cache["face_normals"] = buffer_to_tensor(this->face_normals, dev);
    cache["vertex_normals"] = buffer_to_tensor(this->vertex_normals, dev);
    cache["edge_normals"] = buffer_to_tensor(this->edge_normals, dev);
    cache["edges"] = buffer_to_tensor(this->edges, dev);
    cache["boundaries"] = buffer_to_tensor(this->boundaries, dev);
    cache["vert_is_boundary"] = buffer_to_tensor(this->vert_is_boundary, dev);
    cache["vert_is_manifold"] = buffer_to_tensor(this->vert_is_manifold, dev);
    cache["vert2edge"] = buffer_to_tensor(this->vert2edge, dev);
    cache["vert2edge_cnt"] = buffer_to_tensor(this->vert2edge_cnt, dev);
    cache["vert2edge_offset"] = buffer_to_tensor(this->vert2edge_offset, dev);
    cache["vert2bound"] = buffer_to_tensor(this->vert2bound, dev);
    cache["vert2bound_cnt"] = buffer_to_tensor(this->vert2bound_cnt, dev);
    cache["vert2bound_offset"] = buffer_to_tensor(this->vert2bound_offset, dev);
    cache["edge2face"] = buffer_to_tensor(this->edge2face, dev);
    cache["edge2face_cnt"] = buffer_to_tensor(this->edge2face_cnt, dev);
    cache["edge2face_offset"] = buffer_to_tensor(this->edge2face_offset, dev);
    cache["face2edge"] = buffer_to_tensor(this->face2edge, dev);
    cache["vert2face"] = buffer_to_tensor(this->vert2face, dev);
    cache["vert2face_cnt"] = buffer_to_tensor(this->vert2face_cnt, dev);
    cache["vert2face_offset"] = buffer_to_tensor(this->vert2face_offset, dev);
    cache["manifold_face_adj"] = buffer_to_tensor(this->manifold_face_adj, dev);
    cache["manifold_bound_adj"] = buffer_to_tensor(this->manifold_bound_adj, dev);
    cache["conn_comp_ids"] = buffer_to_tensor(this->conn_comp_ids, dev);
    cache["bound_conn_comp_ids"] = buffer_to_tensor(this->bound_conn_comp_ids, dev);
    cache["loop_boundaries"] = buffer_to_tensor(this->loop_boundaries, dev);
    cache["loop_boundaries_offset"] = buffer_to_tensor(this->loop_boundaries_offset, dev);
    cache["vertices_map"] = buffer_to_tensor(this->vertices_map, dev);
    cache["faces_map"] = buffer_to_tensor(this->faces_map, dev);
    cache["edge_collapse_costs"] = buffer_to_tensor(this->edge_collapse_costs, dev);
    cache["propagated_costs"] = buffer_to_tensor(this->propagated_costs, dev);
    cache["atlas_chart_ids"] = buffer_to_tensor(this->atlas_chart_ids, dev);
    cache["atlas_chart_vertex_map"] = buffer_to_tensor(this->atlas_chart_vertex_map, dev);
    cache["atlas_chart_faces"] = buffer_to_tensor(this->atlas_chart_faces, dev);
    cache["atlas_chart_faces_offset"] = buffer_to_tensor(this->atlas_chart_faces_offset, dev);
    cache["atlas_chart_vertex_offset"] = buffer_to_tensor(this->atlas_chart_vertex_offset, dev);
    cache["atlas_chart_uvs"] = buffer_to_tensor(this->atlas_chart_uvs, dev);
    cache["atlas_chart_normal_cones"] = buffer_to_tensor(this->atlas_chart_normal_cones, dev);
    cache["atlas_chart_adj"] = buffer_to_tensor(this->atlas_chart_adj, dev);
    cache["atlas_chart_adj_length"] = buffer_to_tensor(this->atlas_chart_adj_length, dev);
    cache["atlas_chart_perims"] = buffer_to_tensor(this->atlas_chart_perims, dev);
    cache["atlas_chart_areas"] = buffer_to_tensor(this->atlas_chart_areas, dev);
    cache["atlas_chart2edge"] = buffer_to_tensor(this->atlas_chart2edge, dev);
    cache["atlas_chart2edge_cnt"] = buffer_to_tensor(this->atlas_chart2edge_cnt, dev);
    cache["atlas_chart2edge_offset"] = buffer_to_tensor(this->atlas_chart2edge_offset, dev);
    cache["temp_storage"] = buffer_to_tensor(this->temp_storage, dev);
    cache["cub_temp_storage"] = buffer_to_tensor(this->cub_temp_storage, dev);
    return cache;
}


} // namespace cumesh
