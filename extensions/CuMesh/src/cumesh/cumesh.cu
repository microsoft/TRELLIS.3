#include "cumesh.h"


namespace cumesh {

CuMesh::CuMesh() {}

// Member Buffer<T> fields are released by their own RAII destructors
// (see utils.h). No explicit .free() needed here.
CuMesh::~CuMesh() {}


int CuMesh::num_vertices() const {
    return vertices.size;
}

int CuMesh::num_faces() const {
    return faces.size;
}

int CuMesh::num_edges() const {
    return edges.size;
}

int CuMesh::num_boundaries() const {
    return boundaries.size;
}

int CuMesh::num_conneted_components() const {
    return num_conn_comps;
}

int CuMesh::num_boundary_conneted_components() const {
    return num_bound_conn_comps;
}

int CuMesh::num_boundary_loops() const {
    return num_bound_loops;
}

c10::Device CuMesh::device() const {
    // Single source of truth: the device of the primary `vertices` storage.
    // All other Buffer<> fields are expected to live on the same device
    // after init() / to() / load_state_dict().
    return vertices.device();
}

void CuMesh::to(c10::Device device, bool non_blocking) {
    #define CUMESH_TO_BUF(name) this->name.to(device, non_blocking);
    CUMESH_FOR_EACH_BUFFER(CUMESH_TO_BUF)
    #undef CUMESH_TO_BUF
}

namespace {

// Snapshot helper: clone of the live byte region of `buf` (or undefined
// tensor when the buffer is empty).
template<typename T>
torch::Tensor buf_to_byte_tensor(const Buffer<T>& buf) {
    if (buf.size == 0) return torch::Tensor();
    const int64_t live_bytes = static_cast<int64_t>(buf.size * sizeof(T));
    return buf.storage_tensor().narrow(0, 0, live_bytes).clone();
}

// Restore helper: shape-check the byte tensor, (re)allocate the buffer on
// the tensor's device, and copy the bytes in.
template<typename T>
void load_buf_from_bytes(Buffer<T>& buf,
                         const torch::Tensor& bytes,
                         bool non_blocking,
                         const char* name,
                         bool zero_copy = false) {
    TORCH_CHECK(bytes.dtype() == torch::kUInt8,
                "[CuMesh] load_state_dict: '", name,
                "' must be a uint8 byte tensor (got ", bytes.dtype(), ")");
    TORCH_CHECK(bytes.dim() == 1,
                "[CuMesh] load_state_dict: '", name,
                "' must be 1-D (got shape ", bytes.sizes(), ")");
    TORCH_CHECK(bytes.is_contiguous(),
                "[CuMesh] load_state_dict: '", name,
                "' must be contiguous");
    const int64_t nb = bytes.numel();
    TORCH_CHECK(nb % static_cast<int64_t>(sizeof(T)) == 0,
                "[CuMesh] load_state_dict: '", name,
                "' byte count ", nb, " is not a multiple of element size ",
                sizeof(T));
    if (zero_copy) {
        buf.adopt(bytes);
    } else {
        const size_t n = static_cast<size_t>(nb) / sizeof(T);
        const c10::Device dst_dev = bytes.device();
        buf.free();
        buf.init(n, dst_dev);
        buf.size = n;
        if (n > 0) {
            buf.storage_tensor().narrow(0, 0, nb).copy_(
                bytes, /*non_blocking=*/non_blocking);
        }
    }
}

} // namespace

std::unordered_map<std::string, torch::Tensor> CuMesh::state_dict() const {
    std::unordered_map<std::string, torch::Tensor> out;
    #define CUMESH_SAVE_BUF(name) {                                    \
        auto t = buf_to_byte_tensor(this->name);                       \
        if (t.defined()) out.emplace(#name, std::move(t));             \
    }
    CUMESH_FOR_EACH_PERSISTENT_BUFFER(CUMESH_SAVE_BUF)
    #undef CUMESH_SAVE_BUF
    return out;
}

void CuMesh::load_state_dict(
    const std::unordered_map<std::string, torch::Tensor>& state,
    bool non_blocking,
    bool zero_copy
) {
    // First pass: validate all keys are recognized so a typo doesn't
    // silently leave the mesh in a half-loaded state.
    auto is_known = [](const std::string& k) {
        #define CUMESH_KNOWN(name) if (k == #name) return true;
        CUMESH_FOR_EACH_PERSISTENT_BUFFER(CUMESH_KNOWN)
        #undef CUMESH_KNOWN
        return false;
    };
    for (const auto& kv : state) {
        TORCH_CHECK(is_known(kv.first),
                    "[CuMesh] load_state_dict: unknown key '", kv.first, "'");
    }

    // Second pass: for every persistent buffer, either load from state
    // or free if absent. Iterating the registry (not the dict) gives us
    // a stable "absent => free" policy that matches state_dict()'s
    // "skip empties" convention.
    #define CUMESH_LOAD_BUF(name) {                                       \
        auto it = state.find(#name);                                      \
        if (it == state.end()) {                                          \
            this->name.free();                                            \
        } else {                                                          \
            load_buf_from_bytes(this->name, it->second,                   \
                                non_blocking, #name, zero_copy);          \
        }                                                                 \
    }
    CUMESH_FOR_EACH_PERSISTENT_BUFFER(CUMESH_LOAD_BUF)
    #undef CUMESH_LOAD_BUF
}

void CuMesh::clear_cache() {
    face_areas.free();
    face_normals.free();
    vertex_normals.free();
    edge_normals.free();
    edges.free();
    boundaries.free();
    vert_is_boundary.free();
    vert_is_manifold.free();
    vert2edge.free();
    vert2edge_cnt.free();
    vert2edge_offset.free();
    vert2bound.free();
    vert2bound_cnt.free();
    vert2bound_offset.free();
    edge2face.free();
    edge2face_cnt.free();
    edge2face_offset.free();
    face2edge.free();
    vert2face.free();
    vert2face_cnt.free();
    vert2face_offset.free();
    manifold_face_adj.free();
    manifold_bound_adj.free();
    conn_comp_ids.free();
    bound_conn_comp_ids.free();
    loop_boundaries.free();
    loop_boundaries_offset.free();
    vertices_map.free();
    faces_map.free();
    edge_collapse_costs.free();
    propagated_costs.free();

    bvh_nodes.free();
    bvh_face_ids.free();
    bvh_triangle_verts.free();
    bvh_options = BvhOptions();
    bvh_stats_data = BvhStats();
    bvh_is_built = false;

    atlas_chart_ids.free();
    atlas_chart_vertex_map.free();
    atlas_chart_faces.free();
    atlas_chart_faces_offset.free();
    atlas_chart_vertex_offset.free();
    atlas_chart_uvs.free();

    atlas_chart_normal_cones.free();
    atlas_chart_adj.free();
    atlas_chart_adj_length.free();
    atlas_chart_perims.free();
    atlas_chart_areas.free();
    atlas_chart2edge.free();
    atlas_chart2edge_cnt.free();
    atlas_chart2edge_offset.free();

    temp_storage.free();
    cub_temp_storage.free();
}

} // namespace cumesh
