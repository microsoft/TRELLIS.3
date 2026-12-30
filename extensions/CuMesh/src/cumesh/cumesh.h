#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <tuple>
#include <string>
#include <unordered_map>

#include "../utils.h"


// ---------------------------------------------------------------------------
// Buffer registry
// ---------------------------------------------------------------------------
//
// Single source of truth for every `Buffer<>` field on `CuMesh`. Used by
// `CuMesh::to()` (move all storage between devices) and
// `CuMesh::state_dict()` / `load_state_dict()` (round-trip the persistent
// fields for serialization). When adding a new `Buffer<>` field, append
// the name to the appropriate sub-registry so it participates in device
// moves and serialization automatically.
//
// The persistent registry covers everything that must survive a save/load
// round trip. The scratch registry covers CUB / kernel workspace storage
// that is regenerated on demand and should not be serialized.
//
#define CUMESH_FOR_EACH_PERSISTENT_BUFFER(F)  \
    F(vertices)                               \
    F(faces)                                  \
    F(face_areas)                             \
    F(face_normals)                           \
    F(vertex_normals)                         \
    F(edge_normals)                           \
    F(edges)                                  \
    F(boundaries)                             \
    F(vert_is_boundary)                       \
    F(vert_is_manifold)                       \
    F(vert2edge)                              \
    F(vert2edge_cnt)                          \
    F(vert2edge_offset)                       \
    F(vert2bound)                             \
    F(vert2bound_cnt)                         \
    F(vert2bound_offset)                      \
    F(edge2face)                              \
    F(edge2face_cnt)                          \
    F(edge2face_offset)                       \
    F(face2edge)                              \
    F(vert2face)                              \
    F(vert2face_cnt)                          \
    F(vert2face_offset)                       \
    F(manifold_face_adj)                      \
    F(manifold_bound_adj)                     \
    F(conn_comp_ids)                          \
    F(bound_conn_comp_ids)                    \
    F(loop_boundaries)                        \
    F(loop_boundaries_offset)                 \
    F(vertices_map)                           \
    F(faces_map)                              \
    F(corner_attrs)                           \
    F(vertex_attrs)                           \
    F(vertex_metric)                          \
    F(edge_collapse_costs)                    \
    F(propagated_costs)                       \
    F(bvh_nodes)                              \
    F(bvh_face_ids)                           \
    F(bvh_triangle_verts)                     \
    F(atlas_chart_ids)                        \
    F(atlas_chart_vertex_map)                 \
    F(atlas_chart_faces)                      \
    F(atlas_chart_faces_offset)               \
    F(atlas_chart_vertex_offset)              \
    F(atlas_chart_uvs)                        \
    F(atlas_chart_normal_cones)               \
    F(atlas_chart_adj)                        \
    F(atlas_chart_adj_length)                 \
    F(atlas_chart_perims)                     \
    F(atlas_chart_areas)                      \
    F(atlas_chart2edge)                       \
    F(atlas_chart2edge_cnt)                   \
    F(atlas_chart2edge_offset)

#define CUMESH_FOR_EACH_SCRATCH_BUFFER(F)     \
    F(temp_storage)                           \
    F(cub_temp_storage)

#define CUMESH_FOR_EACH_BUFFER(F)             \
    CUMESH_FOR_EACH_PERSISTENT_BUFFER(F)      \
    CUMESH_FOR_EACH_SCRATCH_BUFFER(F)


namespace cumesh {

/**
 * Throws a TORCH_CHECK with a clear message when `current` does not match
 * the required device type. Used by per-op asserts at GPU/CPU entry points.
 */
inline void require_device(c10::Device current,
                           c10::DeviceType want,
                           const char* op_name) {
    if (current.type() == want) return;
    const char* want_name = (want == c10::kCUDA) ? "cuda"
                          : (want == c10::kCPU)  ? "cpu"
                                                 : c10::DeviceTypeName(want, /*lower_case=*/true).c_str();
    TORCH_CHECK(false,
                "[CuMesh] ", op_name, " requires device='", want_name,
                "' but mesh is on '", current.str(),
                "'. Call mesh.to('", want_name, "') first.");
}

} // namespace cumesh

// Convenience: assert that the calling CuMesh instance lives on a CUDA
// device. Emits the op name automatically via __func__.
#define CUMESH_REQUIRE_CUDA() \
    ::cumesh::require_device(this->device(), c10::kCUDA, __func__)
#define CUMESH_REQUIRE_CPU() \
    ::cumesh::require_device(this->device(), c10::kCPU, __func__)

namespace cumesh {

enum BvhHitType : int {
    BVH_HIT_FACE = 0,
    BVH_HIT_EDGE = 1,
    BVH_HIT_VERTEX = 2,
};

struct BvhNode {
    float3 bb_min;
    float3 bb_max;
    int start;
    int count;
    int is_leaf;
    int reserved;
};

struct BvhOptions {
    std::string builder = "median";
    int branching_factor = 4;
    int leaf_size = 8;
    int max_depth = 0;
    std::string split_axis = "variance";
    int sah_bins = 16;
    int min_prims_for_sah = 32;
    float spatial_eps = 0.0f;
    bool refit = false;
    bool verbose = false;
};

struct BvhStats {
    int num_nodes = 0;
    int num_leaves = 0;
    int num_faces = 0;
    int branching_factor = 4;
    int leaf_size = 8;
    int max_depth_observed = 0;
    double avg_leaf_depth = 0.0;
    int max_leaf_prims = 0;
    int empty_leaf_count = 0;
    int64_t node_bytes = 0;
    int64_t prim_bytes = 0;
    double build_ms = 0.0;
    int recommended_stack_size = 16;
};

class CuMesh {
public:
    Buffer<float3> vertices;
    Buffer<int3> faces;

    // Geometric properties
    Buffer<float> face_areas;
    Buffer<float3> face_normals;
    Buffer<float3> vertex_normals;
    Buffer<float3> edge_normals;

    // Connectivity
    Buffer<uint64_t> edges;
    Buffer<int> boundaries;
    Buffer<uint8_t> vert_is_boundary;
    Buffer<uint8_t> vert_is_manifold;
    Buffer<int> vert2edge;
    Buffer<int> vert2edge_cnt;
    Buffer<int> vert2edge_offset;
    Buffer<int> vert2bound;
    Buffer<int> vert2bound_cnt;
    Buffer<int> vert2bound_offset;
    Buffer<int> edge2face;
    Buffer<int> edge2face_cnt;
    Buffer<int> edge2face_offset;
    Buffer<int3> face2edge;
    Buffer<int> vert2face;
    Buffer<int> vert2face_cnt;
    Buffer<int> vert2face_offset;
    Buffer<int2> manifold_face_adj;
    Buffer<int2> manifold_bound_adj;
    Buffer<int> conn_comp_ids;
    Buffer<int> bound_conn_comp_ids;
    Buffer<int> loop_boundaries;
    Buffer<int> loop_boundaries_offset;
    int num_conn_comps;
    int num_bound_conn_comps;
    int num_bound_loops;

    // Cleanup
    Buffer<int> vertices_map;
    Buffer<int> faces_map;

    // Per-face per-corner attributes (e.g., normals, UVs). Shape (F, 3, C).
    // Persists across clear_cache() since it is user-owned data.
    Buffer<float> corner_attrs;
    int attr_channels = 0;

    // Per-vertex attributes (e.g., colors, scalar fields). Shape (V, Cv).
    // Persists across clear_cache() since it is user-owned data. Midpoint
    // rows are filled with the simple average of the two endpoint rows
    // during adaptive_subdivide.
    Buffer<float> vertex_attrs;
    int vertex_attr_channels = 0;

    // Per-vertex 3x3 SPD metric M_v = (1/deg(v)) * sum nn^T over incident
    // corner normals (the leading 3 channels of corner_attrs).
    Buffer<float> vertex_metric;

    // Simplification
    Buffer<float> edge_collapse_costs;
    Buffer<uint64_t> propagated_costs;

    // Closest-point BVH over CuMesh faces.
    Buffer<BvhNode> bvh_nodes;
    Buffer<int> bvh_face_ids;
    // Per-primitive triangle vertex coordinates in BVH-leaf access order.
    // Layout: 3 * num_prims float3s, where prim i (= bvh_face_ids[i]) has
    // its three vertex positions stored contiguously at [3*i .. 3*i+2].
    // This avoids the random faces[fid]->vertices[face.{x,y,z}] gather in
    // the closest_points kernel leaf loop (cubvh-style inlined Triangle).
    Buffer<float3> bvh_triangle_verts;
    BvhOptions bvh_options;
    BvhStats bvh_stats_data;
    bool bvh_is_built = false;

    // Atlasing
    int atlas_num_charts;
    Buffer<int> atlas_chart_ids;
    Buffer<int> atlas_chart_vertex_map;
    Buffer<int3> atlas_chart_faces;
    Buffer<int> atlas_chart_faces_offset;
    Buffer<int> atlas_chart_vertex_offset;
    Buffer<float2> atlas_chart_uvs;

    Buffer<float4> atlas_chart_normal_cones;
    Buffer<uint64_t> atlas_chart_adj;
    Buffer<float> atlas_chart_adj_length;
    Buffer<float> atlas_chart_perims;
    Buffer<float> atlas_chart_areas;
    Buffer<int> atlas_chart2edge;
    Buffer<int> atlas_chart2edge_cnt;
    Buffer<int> atlas_chart2edge_offset;

    // Temporary storage
    Buffer<char> temp_storage;
    Buffer<char> cub_temp_storage;

    CuMesh();

    ~CuMesh();

    int num_vertices() const;

    int num_faces() const;

    int num_edges() const;

    int num_boundaries() const;

    int num_conneted_components() const;

    int num_boundary_conneted_components() const;

    int num_boundary_loops() const;

    void clear_cache();

    /**
     * Return the device on which the mesh's primary storage lives. Derived
     * from `vertices.device()` so it cannot drift from the underlying
     * tensor storage.
     */
    c10::Device device() const;

    /**
     * Move every Buffer<> field to `device` in place. When `non_blocking`
     * is true the underlying tensor copies pass `non_blocking=true` so the
     * caller can overlap with subsequent work on the destination device.
     * No-op when already on the requested device.
     */
    void to(c10::Device device, bool non_blocking = false);

    /**
     * Snapshot every non-empty persistent Buffer<> as a 1-D ``kUInt8``
     * byte tensor keyed by the buffer field name. Scratch storage
     * (``temp_storage``, ``cub_temp_storage``) is excluded. The returned
     * tensors are clones detached from the buffer's internal storage so
     * subsequent mesh mutations do not modify the snapshot.
     */
    std::unordered_map<std::string, torch::Tensor> state_dict() const;

    /**
     * Restore persistent buffers from a state dict produced by
     * ``state_dict()``. Each tensor must be a 1-D ``kUInt8`` byte buffer
     * whose length is a multiple of the target buffer's element size.
     * Buffers not present in ``state`` are freed. Unknown keys raise.
     * Loaded buffers live on whichever device their input tensor lives
     * on; call ``to()`` afterwards to consolidate.
     */
    void load_state_dict(
        const std::unordered_map<std::string, torch::Tensor>& state,
        bool non_blocking = false,
        bool zero_copy = false);

    /**
     * Initialize mesh
     * 
     * @param vertices The vertex positions as an [V, 3] tensor.
     * @param faces The triangle faces as an [F, 3] tensor.
     */
    void init(const torch::Tensor& vertices, const torch::Tensor& faces);

    /**
     * Get the mesh.
     *
     * @return A tuple of the vertex positions and the triangle faces.
     */
    std::tuple<torch::Tensor, torch::Tensor> read();

    /**
     * Get the face normals.
     * 
     * @return The face normals as an [F, 3] tensor.
     */
    torch::Tensor read_face_normals();

    /**
     * Get the normals of the vertices.
     * 
     * @return The vertex normals as an [V, 3] tensor.
     */
    torch::Tensor read_vertex_normals();

    /**
     * Get the normals of the edges.
     *
     * @return The edge normals as an [E, 3] tensor.
     */
    torch::Tensor read_edge_normals();
    
    /**
     * Get the edges of the mesh.
     * 
     * @return The edges as an [E, 2] tensor.
     */
    torch::Tensor read_edges();

    /**
     * Get the boundaries of the mesh.
     * 
     * @return The boundaries as an [B] tensor.
     *         Each element is the index of a boundary edge.
     */
    torch::Tensor read_boundaries();

    /**
     * Get the manifold faces adjacency.
     * 
     * @return The manifold faces adjacency as an [M, 2] tensor.
     */
    torch::Tensor read_manifold_face_adjacency();

    /**
     * Get the manifold boundary adjacency.
     * 
     * @return The manifold boundary adjacency as an [M, 2] tensor.
     */
    torch::Tensor read_manifold_boundary_adjacency();

    /**
     * Get the connected components of the mesh.
     *
     * @return A tuple of:
     * - The number of connected components.
     * - The connected components ids as an [F] tensor.
     */
    std::tuple<int, torch::Tensor> read_connected_components();

    /**
     * Get the connected components of the mesh boundaries.
     *
     * @return A tuple of:
     * - The number of boundary connected components.
     * - The boundary connected components ids as an [B] tensor.
     */
    std::tuple<int, torch::Tensor> read_boundary_connected_components();

    /**
     * Get the boundary loops of the mesh.
     *
     * @return A tuple of:
     * - The number of boundary loops.
     * - The boundary loops as an [L] tensor.
     * - The boundary loops offsets as an [L+1] tensor.
     */
    std::tuple<int, torch::Tensor, torch::Tensor> read_boundary_loops();

    /**
     * Get all cached data.
     * 
     * @return A dictionary of all cached data.
     */
    std::unordered_map<std::string, torch::Tensor> read_all_cache();
    

    // Geometric functions

    /**
     * Compute face areas.
     * This function refreshes:
     * - face_areas
     */
    void compute_face_areas();

    /**
     * Compute face normals.
     * This function refreshes:
     * - face_normals
     */
    void compute_face_normals();

    /**
     * Compute vertex normals.
     * This function requires:
     * - vert2face
     * - vert2face_offset
     * This function refreshes:
     * - vertex_normals
     */
    void compute_vertex_normals();

    /**
     * Compute edge normals (Bærentzen-Aanæs edge pseudonormal:
     * sum of incident face unit normals, normalised).
     * This function requires:
     * - face_normals (auto-computed if empty)
     * - edge2face, edge2face_offset (auto-computed if empty)
     * This function refreshes:
     * - edge_normals
     */
    void compute_edge_normals();

    /**
     * Evaluate the cotangent Laplacian of the current vertex positions.
     * ``normalization`` is ``"row"`` for a dimensionless weighted-neighbor
     * displacement or ``"area"`` for the barycentric-mass FEM operator.
     */
    torch::Tensor cotangent_laplacian(
        const std::string& normalization = "row",
        bool preserve_boundary = false,
        float cotangent_limit = 100.0f
    );

    /** Apply row-normalized cotangent Laplacian smoothing in place. */
    void cotangent_smooth(
        int iterations = 1,
        float step_size = 0.5f,
        bool preserve_boundary = true,
        float cotangent_limit = 100.0f
    );

    /** Apply Taubin lambda/mu cotangent smoothing in place. */
    void taubin_smooth(
        int iterations = 10,
        float lambda = 0.5f,
        float mu = -0.53f,
        bool preserve_boundary = true,
        float cotangent_limit = 100.0f
    );

    /**
     * Apply backward-Euler area-normalized cotangent flow in place.
     * Each step solves (M + time_step*K) X_new = M*X_old with a
     * matrix-free Jacobi-preconditioned conjugate-gradient iteration.
     */
    void implicit_cotangent_smooth(
        float time_step,
        int iterations = 1,
        int cg_max_iterations = 200,
        float cg_tolerance = 1e-5f,
        bool preserve_boundary = true,
        float cotangent_limit = 100.0f
    );


    // BVH closest-point functions

    /**
     * Build the embedded face BVH used by closest_points().
     */
    void build_bvh(
        const std::string& builder = "median",
        int branching_factor = 4,
        int leaf_size = 8,
        int max_depth = 0,
        const std::string& split_axis = "variance",
        int sah_bins = 16,
        int min_prims_for_sah = 32,
        float spatial_eps = 0.0f,
        bool refit = false,
        bool verbose = false
    );

    /**
     * Return scalar BVH build statistics.
     */
    std::unordered_map<std::string, double> bvh_stats() const;

    /**
     * Query closest points. Returns distances, closest points,
     * barycentric coordinates, hit types, topology hit indices, and face ids.
     */
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
               torch::Tensor, torch::Tensor, torch::Tensor>
    closest_points(
        const torch::Tensor& points,
        bool return_distance = true,
        bool return_point = true,
        bool return_barycentric = true,
        bool return_hit = true,
        const std::string& stack_policy = "auto",
        int stack_size = 0,
        int max_static_stack = 128,
        float hit_eps = 1e-6f,
        float initial_max_distance = 0.0f,
        const std::string& tie_break = "vertex_edge_face_then_min_id",
        const std::string& norm = "l2"
    );

    /**
     * Query the independently closest referenced vertex and mesh edge.
     * Returns vertex distances/points/ids followed by edge distances/points/ids.
     */
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor,
               torch::Tensor, torch::Tensor, torch::Tensor>
    closest_vertices_and_edges(
        const torch::Tensor& points,
        const std::string& stack_policy = "auto",
        int stack_size = 0,
        int max_static_stack = 128,
        float tie_eps = 1e-6f
    );

    /**
     * CPU flexible-dual-grid extraction using the embedded face BVH for
     * per-voxel Linf/AABB candidate pruning. Returns voxel coordinates,
     * solved dual vertices, and per-voxel edge-intersection flags.
     */
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
    flexible_dual_grid_cpu(
        const torch::Tensor& voxel_size,
        const torch::Tensor& grid_range,
        float face_weight = 1.0f,
        float boundary_weight = 1.0f,
        float regularization_weight = 0.1f,
        bool timing = false
    );

    /**
    * CUDA flexible-dual-grid extraction over an explicit target voxel list,
    * using the CSR candidate path internally.
    * grid_origin is the world-space position of voxel coordinate (0,0,0);
    * QEM accumulation and constrained solves are performed in a
    * target-voxel-centered local frame for numerical stability.
     */
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
    flexible_dual_grid_cuda_raw(
        const torch::Tensor& target_coords,
        const torch::Tensor& voxel_size,
        const torch::Tensor& grid_range,
        const torch::Tensor& grid_origin,
        float face_weight = 1.0f,
        float boundary_weight = 1.0f,
        float regularization_weight = 0.1f,
        bool timing = false,
        int stack_size = 0,
        int max_static_stack = 128
    );

    // Connectivity functions

    /**
     * Get the vertex to face adjacency.
     * This function refreshes:
     * - vert2face
     * - vert2face_cnt
     * - vert2face_offset
     */
    void get_vertex_face_adjacency();

    /**
     * Get the edges of the mesh.
     * This function refreshes:
     * - edges
     * - edge2face_cnt
     */
    void get_edges();
    void get_edges_cpu();

    /**
     * Get the edges of the mesh.
     * This function requires:
     * - edges
     * - edge2face_cnt
     * - vert2face
     * - vert2face_offset
     * This function refreshes:
     * - edge2face
     * - edge2face_offset
     * - face2edge
     */
    void get_edge_face_adjacency();

    /**
     * Get the vertex to edge adjacency.
     * This function requires:
     * - edges
     * This function refreshes:
     * - vert2edge
     * - vert2edge_cnt
     * - vert2edge_offset
     */
    void get_vertex_edge_adjacency();

    /**
     * Get boundary information.
     * This function requires:
     * - edges
     * - edge2face_cnt
     * This function refreshes:
     * - boundaries
     * - vert_is_boundary
     */
    void get_boundary_info();

    /**
     * Get the vertex to boundary adjacency.
     * This function requires:
     * - edges
     * - boundaries
     * This function refreshes:
     * - vert2bound
     * - vert2bound_cnt
     * - vert2bound_offset
     */
    void get_vertex_boundary_adjacency();

    /**
     * Get edge is manifold information.
     * This function requires:
     * - vert2edge
     * - vert2edge_offset
     * - edge2face_cnt
     * This function refreshes:
     * - vert_is_manifold
     */
    void get_vertex_is_manifold();

    /**
     * Get the face adjacency for manifold edges.
     * This function requires:
     * - edge2face
     * - edge2face_offset
     * This function refreshes:
     * - manifold_face_adj
     */
    void get_manifold_face_adjacency();

    /**
     * Get the face adjacency for manifold boundaries.
     * This function requires:
     * - vert_is_manifold
     * - vert2bound
     * - vert2bound_offset
     * This function refreshes:
     * - manifold_bound_adj
     */
    void get_manifold_boundary_adjacency();

    /**
     * Get the connected components of the mesh.
     * This function requires:
     * - manifold_face_adj
     * This function refreshes:
     * - conn_comp_ids
     */
    void get_connected_components();

    /**
     * Get the boundary connected components of the mesh.
     * This function requires:
     * - manifold_bound_adj
     * This function refreshes:
     * - bound_conn_comp_ids
     */
    void get_boundary_connected_components();

    /**
     * Get the boundary loops of the mesh.
     * This function requires:
     * - vert2bound
     * - vert2bound_offset
     * - vert_is_boundary
     * - bound_conn_comp_ids
     * This function refreshes:
     * - loop_boundaries
     * - loop_boundaries_offset
     */
    void get_boundary_loops();


    // Cleanup functions
    
    /**
     * Remove faces.
     */
    void remove_faces(torch::Tensor& face_mask);
    void _remove_faces(uint8_t* face_mask);

    /**
     * Remove unreferenced vertices.
     */
    void remove_unreferenced_vertices();

    /**
     * Remove duplicate faces.
     */
    void remove_duplicate_faces();

    /**
     * Remove degenerate faces.
     */
    void remove_degenerate_faces(float abs_thresh, float rel_thresh);

    /**
     * Fill holes.
     * This function requires:
     * - loop_boundaries
     * - loop_boundaries_offset
     * 
     * @param max_hole_perimeter The maximum perimeter of a hole to be filled.
     */
    void fill_holes(float max_hole_perimeter);

    /**
     * Repair Non-manifold edges by splitting edges.
     * This function requires:
     * - manifold_face_adj
     * This function refreshes:
     * - vertices
     * - faces
     * This function destroys:
     * - All connectivity information
     */
    void repair_non_manifold_edges();

    /**
     * Remove faces on non-manifold edges.
     * For each non-manifold edge (shared by >2 faces), only keep the first 2 faces.
     * This repairs non-manifold edges by deleting faces instead of splitting vertices.
     * This function requires:
     * - edge2face
     * - edge2face_offset
     * - edge2face_cnt
     * This function refreshes:
     * - vertices
     * - faces
     * This function destroys:
     * - All connectivity information
     */
    void remove_non_manifold_faces();

    /**
     * Remove small connected components.
     * This function requires:
     * - conn_comp_ids
     * This function refreshes:
     * - vertices
     * - faces
     * This function destroys:
     * - All connectivity information
     * 
     * @param min_area The minimum area of the connected components to be kept.
     */
    void remove_small_connected_components(float min_area);

    /**
     * Unify face orientations.
     * This function requires:
     * - manifold_face_adj
     * This function refreshes:
     * - faces
     */
    void unify_face_orientations();
    

    // Simplification functions

    /**
     * Run the edge collapse algorithm.
     * This function refreshes:
     * - vertices
     * - faces
     * This function destroys:
     * - All connectivity information
     * 
     * @param lambda_edge_length The weight for edge length term.
     * @param lambda_skinny The weight for skinny term.
     * @param threshold The threshold for edge collapse cost.
     * @param normalize_by_area If true, divide the QEM term of each
     *                          edge's collapse cost by its 1-ring area
     *                          (deduplicated sum of incident face areas
     *                          around both endpoints), turning it into a
     *                          dimensionless local curvature^2 measure.
     *                          The edge-length and skinny terms keep
     *                          their absolute length^2 units. Default is
     *                          false (purely absolute QEM error).
     * @return A tuple of the number of vertices and the number of faces after simplification.
     */
    std::tuple<int, int> simplify_step(float lambda_edge_length, float lambda_skinny, float threshold, bool normalize_by_area=false, bool timing=false);


    // Atlasing functions

   /**
     * Compute charts for atlasing.
     * This function requires:
     * - manifold_face_adj
     * This function refreshes:
     * - atlas_face_chart_ids
     * - atlas_chart_vertex_map
     * - atlas_chart_faces
     * - atlas_chart_faces_offset
     *
     *  @param  threshold_cone_half_angle_rad The threshold for the cone half angle in radians.
     *  @param  refine_iterations             The number of refinement iterations.
     *  @param  global_iterations             The number of global iterations.
     *  @param  smooth_strength               The strength of the smoothing.
     *  @param  area_penalty_weight           Coefficient for chart size penalty. Cost += Area * weight.
     *                                        Prevents charts from becoming too large if > 0, 
     *                                        or encourages larger charts if < 0 (though usually used to penalize size variance).
     *  @param  perimeter_area_ratio_weight   Coefficient for shape irregularity (long-strip) penalty. 
     *                                        Cost += (Perimeter / Area) * weight.
     *                                        Higher values penalize long strips and encourage circular/compact shapes.
     */
    void compute_charts(
        float threshold_cone_half_angle_rad, 
        int refine_iterations, 
        int global_iterations, 
        float smooth_strength,
        float area_penalty_weight,
        float perimeter_area_ratio_weight
    );

    /**
     * Read the atlas charts.
     *
     * @return A tuple of:
     * - The number of charts.
     * - The chart ids as an [F] tensor.
     * - The chart vertex map as an [V] tensor.
     * - The chart faces as an [F, 3] tensor.
     * - The chart vertices offset as an [C+1] tensor.
     * - The chart faces offset as an [C+1] tensor.
     */
    std::tuple<int, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> read_atlas_charts();

    // ---------- Per-corner attributes & ellipsoid vertex metric ----------

    /**
     * Set per-face per-corner attributes (e.g., normals + UVs concatenated).
     *
     * @param attrs Tensor of shape (F, 3, C), float32, CUDA. Must match the
     *              current number of faces.
     */
    void set_corner_attrs(const torch::Tensor& attrs);

    /**
     * Read per-face per-corner attributes.
     *
     * @return Tensor of shape (F, 3, C), float32, CUDA.
     */
    torch::Tensor read_corner_attrs();

    /**
     * Number of attribute channels currently stored.
     */
    int num_attr_channels() const { return attr_channels; }

    /**
     * Set per-vertex attributes.
     *
     * @param attrs Tensor of shape (V, Cv), float32, CUDA. Must match the
     *              current number of vertices.
     */
    void set_vertex_attrs(const torch::Tensor& attrs);

    /**
     * Read per-vertex attributes.
     *
     * @return Tensor of shape (V, Cv), float32, CUDA.
     */
    torch::Tensor read_vertex_attrs();

    /**
     * Number of per-vertex attribute channels currently stored.
     */
    int num_vertex_attr_channels() const { return vertex_attr_channels; }

    /**
     * Compute per-vertex local geometry channels used by the unbake /
     * displacement pipeline:
     *
     *   1. ``shape`` (V, 3, 3) SPD ``M_v`` with ``lambda_max == 1``.
     *      Built as ``Sum_c w_shape * n n^T`` from incident corner
     *      normals (leading 3 channels of ``corner_attrs``), then
     *      normalised by its largest eigenvalue. ``w_shape`` is the
     *      interior corner angle (radians) if ``weight_by_angle = true``,
     *      otherwise 1. Its image equals the subspace spanned by the
     *      incident corner normals (rank 1 / 2 / 3 for smooth /
     *      hard-edge / corner vertices), making it a natural
     *      displacement basis ``delta_v = M_v t_v`` whose step magnitude
     *      is ``O(|t_v|)``.
     *   2. ``star_area`` (V,) Sum of incident face areas.
     *   3. ``min_face_area`` (V,) Min of incident face areas.
     *   4. ``min_edge_length`` (V,) Min over edges incident to ``v``
     *      (i.e. the two fan-edges of each incident face; the edge
     *      opposite to ``v`` is not counted).
     *
     * Areas and edge lengths are evaluated on the currently-stored
     * vertex positions, so calling this on a "reference" mesh yields
     * reference areas / lengths suitable for use as quadrature weights
     * or trust-region bounds.
     *
     * This function requires:
     *  - vert2face, vert2face_offset
     *  - corner_attrs (with at least 3 channels)
     *
     * @param weight_by_angle  Use the interior corner angle as the shape
     *                         weight (default true).
     * @return tuple of (shape, star_area, min_face_area,
     *         min_edge_length); all float32 CUDA.
     */
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
    compute_vertex_metric(bool weight_by_angle = true);

    /**
     * Evaluate the per-face PN-Triangle patches at barycentric coordinates.
     *
     * The leading three channels of ``corner_attrs`` are interpreted as
     * per-face per-corner normals. Position uses the cubic PN patch, including
     * its interior control point; normal uses the quadratic PN normal patch.
     * Evaluation is face-local and intentionally does not apply the shared-edge
     * seam reconciliation used by ``adaptive_subdivide``.
     *
     * @param face_ids Query face IDs, int32/int64 CUDA tensor of shape [Q].
     * @param uvw Barycentric weights, float32 CUDA tensor of shape [Q, 3].
     * @return Tuple of evaluated positions and unit normals, both [Q, 3].
     */
    std::tuple<torch::Tensor, torch::Tensor> evaluate_pn(
        const torch::Tensor& face_ids,
        const torch::Tensor& uvw
    );

    // ---------- Adaptive edge-split subdivision ----------

    /**
     * Adaptive edge-split subdivision.
     *
     * Every mesh edge whose length exceeds ``edge_thresh`` is split at its
     * midpoint. Depending on how many of the 3 edges of a triangle are
     * split, the triangle is replaced by 1 / 2 / 3 / 4 sub-triangles. For
     * the 2-split case the inner quadrilateral is cut along its shorter
     * diagonal.
     *
     * Midpoint vertex positions are simple averages of the two endpoints.
     * Per-corner attributes for midpoint corners are averaged from the two
     * adjacent face-corner attributes WITHIN THE SAME FACE only --- this
     * preserves hard-edge / UV-seam discontinuities across faces.
     *
     * The mesh is updated in-place; all cached connectivity (edges,
     * vert2face, etc.) is cleared. ``corner_attrs`` and ``vertex_attrs``
     * are automatically re-emitted if they were set. New midpoint vertex
     * attribute rows are the simple average of the two endpoint rows.
     *
     * This function requires:
     *  - edges, edge2face_cnt
     *  - face2edge (will be built if missing)
     *
     * When ``pn_triangle = true``, midpoint positions are placed on the
     * PN-Triangle (Vlachos 2001) cubic-Bezier edge curve evaluated at
     * t = 0.5 instead of the straight-line midpoint:
     *
     *   m_f = 0.5 (P_i + P_j)
     *         + (1/8) ( proj_perp(d, N_i) - proj_perp(d, N_j) )
     *
     * where d = P_j - P_i, proj_perp(v, n) = v - (v.n) n, and N_i, N_j
     * are the corner normals at the two endpoints in face f.
     *
     * Each shared edge gets one midpoint vertex, resolved as follows:
     *   - boundary (1 face): use that face's m_f.
     *   - interior / seam (2 faces): closed-form least-squares
     *     intersection of the two tangent planes (m_A, n_A), (m_B, n_B)
     *     closest to 0.5 (m_A + m_B), with magnitude / near-parallel
     *     fallback to the midpoint (mirrors ``_seam_fix`` from
     *     pn_subdivide.py). Soft edges produce identical sides and
     *     reduce to the midpoint, recovering the analytic PN curve.
     *   - non-manifold (>=3 faces): arithmetic mean of all m_f.
     *
     * Requires ``corner_attrs`` to be set with at least 3 channels;
     * the leading 3 channels are treated as (possibly non-unit)
     * corner normals and are renormalised on read.
     *
     * @param edge_thresh Edge-length threshold above which edges split.
     * @param pn_triangle If true, use PN-Triangle midpoint placement
     *                    (requires corner_attrs with C >= 3).
     * @return A pair (n_added_vertices, n_added_faces). Either may be 0
     *         (no further subdivision needed) if no edge exceeds the
     *         threshold.
     */
    std::tuple<int64_t, int64_t> adaptive_subdivide(
        float edge_thresh,
        bool pn_triangle = false
    );
};

} // namespace cumesh
