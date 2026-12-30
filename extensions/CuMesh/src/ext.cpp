#include <torch/extension.h>
#include "hash/api.h"
#include "cumesh/cumesh.h"
#include "cumesh/fast_holes.h"
#include "cumesh/unbake_gn.h"
#include "remesh/api.h"


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    cumesh::bind_topology(m);
    m.def(
        "unbake_gn_face_terms_cuda",
        &cumesh::unbake_gn_face_terms_cuda,
        py::arg("vertices"),
        py::arg("faces"),
        py::arg("target_normals"),
        py::arg("face_weights"),
        py::arg("l1_epsilon")
    );
    m.def(
        "unbake_gn_sd_metric_cuda",
        &cumesh::unbake_gn_sd_metric_cuda,
        py::arg("current"),
        py::arg("gradients"),
        py::arg("valid"),
        py::arg("weight")
    );
    m.def(
        "unbake_gn_gradient_face_terms_cuda",
        &cumesh::unbake_gn_gradient_face_terms_cuda,
        py::arg("vertices"),
        py::arg("reference_vertices"),
        py::arg("faces"),
        py::arg("target_normals"),
        py::arg("face_weights"),
        py::arg("gradients"),
        py::arg("sd_valid"),
        py::arg("face_area"),
        py::arg("damping_weights"),
        py::arg("l1_epsilon"),
        py::arg("sd_weight")
    );
    m.def(
        "unbake_gn_energy_from_frame_cuda",
        &cumesh::unbake_gn_energy_from_frame_cuda,
        py::arg("vertices"),
        py::arg("reference_vertices"),
        py::arg("faces"),
        py::arg("target_normals"),
        py::arg("face_weights"),
        py::arg("reference_frame"),
        py::arg("reference_valid"),
        py::arg("face_area"),
        py::arg("damping_weights"),
        py::arg("l1_epsilon")
    );
    m.def(
        "unbake_gn_hessian_apply_cuda",
        &cumesh::unbake_gn_hessian_apply_cuda,
        py::arg("direction"),
        py::arg("faces"),
        py::arg("edge_1"),
        py::arg("edge_2"),
        py::arg("normals"),
        py::arg("double_area"),
        py::arg("normal_weights"),
        py::arg("gradients"),
        py::arg("sd_metric"),
        py::arg("face_area"),
        py::arg("damping_weights"),
        py::arg("tikhonov")
    );
    m.def(
        "unbake_gn_jacobi_cuda",
        &cumesh::unbake_gn_jacobi_cuda,
        py::arg("faces"),
        py::arg("edge_1"),
        py::arg("edge_2"),
        py::arg("double_area"),
        py::arg("normal_weights"),
        py::arg("gradients"),
        py::arg("sd_metric"),
        py::arg("face_area"),
        py::arg("damping_weights"),
        py::arg("tikhonov")
    );
    m.def(
        "unbake_gn_pcg_cuda",
        &cumesh::unbake_gn_pcg_cuda,
        py::arg("rhs"),
        py::arg("inverse_diagonal"),
        py::arg("faces"),
        py::arg("edge_1"),
        py::arg("edge_2"),
        py::arg("normals"),
        py::arg("double_area"),
        py::arg("normal_weights"),
        py::arg("gradients"),
        py::arg("sd_metric"),
        py::arg("face_area"),
        py::arg("damping_weights"),
        py::arg("tikhonov"),
        py::arg("max_iterations")
    );
    m.def(
        "unbake_gn_pcg32_cuda",
        &cumesh::unbake_gn_pcg_cuda,
        py::arg("rhs"),
        py::arg("inverse_diagonal"),
        py::arg("faces"),
        py::arg("edge_1"),
        py::arg("edge_2"),
        py::arg("normals"),
        py::arg("double_area"),
        py::arg("normal_weights"),
        py::arg("gradients"),
        py::arg("sd_metric"),
        py::arg("face_area"),
        py::arg("damping_weights"),
        py::arg("tikhonov"),
        py::arg("max_iterations") = 32
    );
    m.def(
        "unbake_gn_project_cuda",
        &cumesh::unbake_gn_project_cuda,
        py::arg("current_vertices"),
        py::arg("displacement"),
        py::arg("faces"),
        py::arg("input_normals"),
        py::arg("input_areas"),
        py::arg("input_area_ratio_min"),
        py::arg("input_area_ratio_max"),
        py::arg("input_normal_dot_min"),
        py::arg("max_step_normal_degrees"),
        py::arg("step_area_ratio_min"),
        py::arg("step_area_ratio_max"),
        py::arg("area_ratio_tolerance"),
        py::arg("step_normal_dot_tolerance"),
        py::arg("boundary_fraction"),
        py::arg("fallback_shrink")
    );

    // Hash functions
    m.def("hashmap_insert_cuda", &cumesh::hashmap_insert_cuda);
    m.def("hashmap_lookup_cuda", &cumesh::hashmap_lookup_cuda);
    m.def("hashmap_insert_3d_cuda", &cumesh::hashmap_insert_3d_cuda);
    m.def("hashmap_lookup_3d_cuda", &cumesh::hashmap_lookup_3d_cuda);
    m.def("hashmap_insert_3d_idx_as_val_cuda", &cumesh::hashmap_insert_3d_idx_as_val_cuda);

    // Schema version for CuMesh state serialization. Bump when the on-disk
    // layout (registry fields, scalar names, BvhOptions/BvhStats layout)
    // changes in an incompatible way; the Python wrapper round-trips this
    // through pickle and refuses to load mismatched payloads.
    m.attr("CUMESH_STATE_SCHEMA_VERSION") = py::int_(1);

    py::class_<cumesh::BvhOptions>(m, "BvhOptions")
        .def(py::init<>())
        .def_readwrite("builder", &cumesh::BvhOptions::builder)
        .def_readwrite("branching_factor", &cumesh::BvhOptions::branching_factor)
        .def_readwrite("leaf_size", &cumesh::BvhOptions::leaf_size)
        .def_readwrite("max_depth", &cumesh::BvhOptions::max_depth)
        .def_readwrite("split_axis", &cumesh::BvhOptions::split_axis)
        .def_readwrite("sah_bins", &cumesh::BvhOptions::sah_bins)
        .def_readwrite("min_prims_for_sah", &cumesh::BvhOptions::min_prims_for_sah)
        .def_readwrite("spatial_eps", &cumesh::BvhOptions::spatial_eps)
        .def_readwrite("refit", &cumesh::BvhOptions::refit)
        .def_readwrite("verbose", &cumesh::BvhOptions::verbose);

    py::class_<cumesh::BvhStats>(m, "BvhStats")
        .def(py::init<>())
        .def_readwrite("num_nodes", &cumesh::BvhStats::num_nodes)
        .def_readwrite("num_leaves", &cumesh::BvhStats::num_leaves)
        .def_readwrite("num_faces", &cumesh::BvhStats::num_faces)
        .def_readwrite("branching_factor", &cumesh::BvhStats::branching_factor)
        .def_readwrite("leaf_size", &cumesh::BvhStats::leaf_size)
        .def_readwrite("max_depth_observed", &cumesh::BvhStats::max_depth_observed)
        .def_readwrite("avg_leaf_depth", &cumesh::BvhStats::avg_leaf_depth)
        .def_readwrite("max_leaf_prims", &cumesh::BvhStats::max_leaf_prims)
        .def_readwrite("empty_leaf_count", &cumesh::BvhStats::empty_leaf_count)
        .def_readwrite("node_bytes", &cumesh::BvhStats::node_bytes)
        .def_readwrite("prim_bytes", &cumesh::BvhStats::prim_bytes)
        .def_readwrite("build_ms", &cumesh::BvhStats::build_ms)
        .def_readwrite("recommended_stack_size", &cumesh::BvhStats::recommended_stack_size);

    /* CUMESH */
    py::class_<cumesh::CuMesh>(m, "CuMesh")
        .def(py::init<>())
        .def("num_vertices", &cumesh::CuMesh::num_vertices)
        .def("num_faces", &cumesh::CuMesh::num_faces)
        .def("num_edges", &cumesh::CuMesh::num_edges)
        .def("num_boundaries", &cumesh::CuMesh::num_boundaries)
        .def("num_conneted_components", &cumesh::CuMesh::num_conneted_components)
        .def("num_boundary_conneted_components", &cumesh::CuMesh::num_boundary_conneted_components)
        .def("num_boundary_loops", &cumesh::CuMesh::num_boundary_loops)
        .def("clear_cache", &cumesh::CuMesh::clear_cache)
        .def("device", &cumesh::CuMesh::device)
        .def("to", &cumesh::CuMesh::to,
             py::arg("device"), py::arg("non_blocking") = false)
        .def("state_dict", &cumesh::CuMesh::state_dict)
        .def("load_state_dict", &cumesh::CuMesh::load_state_dict,
             py::arg("state"), py::arg("non_blocking") = false,
             py::arg("zero_copy") = false)
        // Scalar fields that round-trip via Python __getstate__/__setstate__.
        .def_readwrite("attr_channels", &cumesh::CuMesh::attr_channels)
        .def_readwrite("vertex_attr_channels", &cumesh::CuMesh::vertex_attr_channels)
        .def_readwrite("num_conn_comps", &cumesh::CuMesh::num_conn_comps)
        .def_readwrite("num_bound_conn_comps", &cumesh::CuMesh::num_bound_conn_comps)
        .def_readwrite("num_bound_loops", &cumesh::CuMesh::num_bound_loops)
        .def_readwrite("bvh_is_built", &cumesh::CuMesh::bvh_is_built)
        .def_readwrite("bvh_options", &cumesh::CuMesh::bvh_options)
        .def_readwrite("bvh_stats_data", &cumesh::CuMesh::bvh_stats_data)
        .def_readwrite("atlas_num_charts", &cumesh::CuMesh::atlas_num_charts)
        .def("init", &cumesh::CuMesh::init)
        .def("read", &cumesh::CuMesh::read)
        .def("read_face_normals", &cumesh::CuMesh::read_face_normals)
        .def("read_vertex_normals", &cumesh::CuMesh::read_vertex_normals)
        .def("read_edge_normals", &cumesh::CuMesh::read_edge_normals)
        .def("read_edges", &cumesh::CuMesh::read_edges)
        .def("read_boundaries", &cumesh::CuMesh::read_boundaries)
        .def("read_manifold_face_adjacency", &cumesh::CuMesh::read_manifold_face_adjacency)
        .def("read_manifold_boundary_adjacency", &cumesh::CuMesh::read_manifold_boundary_adjacency)
        .def("read_connected_components", &cumesh::CuMesh::read_connected_components)
        .def("read_boundary_connected_components", &cumesh::CuMesh::read_boundary_connected_components)
        .def("read_boundary_loops", &cumesh::CuMesh::read_boundary_loops)
        .def("read_all_cache", &cumesh::CuMesh::read_all_cache)
        .def("compute_face_normals", &cumesh::CuMesh::compute_face_normals)
        .def("compute_vertex_normals", &cumesh::CuMesh::compute_vertex_normals)
        .def("compute_edge_normals", &cumesh::CuMesh::compute_edge_normals)
        .def("cotangent_laplacian", &cumesh::CuMesh::cotangent_laplacian,
            py::arg("normalization") = "row",
            py::arg("preserve_boundary") = false,
            py::arg("cotangent_limit") = 100.0f)
        .def("cotangent_smooth", &cumesh::CuMesh::cotangent_smooth,
            py::arg("iterations") = 1,
            py::arg("step_size") = 0.5f,
            py::arg("preserve_boundary") = true,
            py::arg("cotangent_limit") = 100.0f)
        .def("taubin_smooth", &cumesh::CuMesh::taubin_smooth,
            py::arg("iterations") = 10,
            py::arg("lambda_") = 0.5f,
            py::arg("mu") = -0.53f,
            py::arg("preserve_boundary") = true,
            py::arg("cotangent_limit") = 100.0f)
        .def("implicit_cotangent_smooth", &cumesh::CuMesh::implicit_cotangent_smooth,
            py::arg("time_step"),
            py::arg("iterations") = 1,
            py::arg("cg_max_iterations") = 200,
            py::arg("cg_tolerance") = 1e-5f,
            py::arg("preserve_boundary") = true,
            py::arg("cotangent_limit") = 100.0f)
        .def("build_bvh", &cumesh::CuMesh::build_bvh)
        .def("bvh_stats", &cumesh::CuMesh::bvh_stats)
        .def("closest_points", &cumesh::CuMesh::closest_points)
           .def("closest_vertices_and_edges", &cumesh::CuMesh::closest_vertices_and_edges,
               py::arg("points"),
               py::arg("stack_policy") = "auto",
               py::arg("stack_size") = 0,
               py::arg("max_static_stack") = 128,
               py::arg("tie_eps") = 1e-6f)
        .def("flexible_dual_grid_cpu", &cumesh::CuMesh::flexible_dual_grid_cpu,
               py::arg("voxel_size"),
               py::arg("grid_range"),
               py::arg("face_weight") = 1.0f,
               py::arg("boundary_weight") = 1.0f,
               py::arg("regularization_weight") = 0.1f,
               py::arg("timing") = false,
               py::call_guard<py::gil_scoped_release>())
        .def("flexible_dual_grid_cuda_raw", &cumesh::CuMesh::flexible_dual_grid_cuda_raw,
               py::arg("target_coords"),
               py::arg("voxel_size"),
               py::arg("grid_range"),
               py::arg("grid_origin"),
               py::arg("face_weight") = 1.0f,
               py::arg("boundary_weight") = 1.0f,
               py::arg("regularization_weight") = 0.1f,
               py::arg("timing") = false,
               py::arg("stack_size") = 0,
               py::arg("max_static_stack") = 128,
               py::call_guard<py::gil_scoped_release>())
        .def("get_vertex_face_adjacency", &cumesh::CuMesh::get_vertex_face_adjacency)
        .def("get_edges", &cumesh::CuMesh::get_edges)
        .def("get_edges_cpu", &cumesh::CuMesh::get_edges_cpu)
        .def("get_edge_face_adjacency", &cumesh::CuMesh::get_edge_face_adjacency)
        .def("get_vertex_edge_adjacency", &cumesh::CuMesh::get_vertex_edge_adjacency)
        .def("get_boundary_info", &cumesh::CuMesh::get_boundary_info)
        .def("get_vertex_boundary_adjacency", &cumesh::CuMesh::get_vertex_boundary_adjacency)
        .def("get_vertex_is_manifold", &cumesh::CuMesh::get_vertex_is_manifold)
        .def("get_manifold_face_adjacency", &cumesh::CuMesh::get_manifold_face_adjacency)
        .def("get_manifold_boundary_adjacency", &cumesh::CuMesh::get_manifold_boundary_adjacency)
        .def("get_connected_components", &cumesh::CuMesh::get_connected_components)
        .def("get_boundary_connected_components", &cumesh::CuMesh::get_boundary_connected_components)
        .def("get_boundary_loops", &cumesh::CuMesh::get_boundary_loops)
        .def("remove_faces", &cumesh::CuMesh::remove_faces)
        .def("remove_unreferenced_vertices", &cumesh::CuMesh::remove_unreferenced_vertices)
        .def("remove_duplicate_faces", &cumesh::CuMesh::remove_duplicate_faces)
        .def("remove_degenerate_faces", &cumesh::CuMesh::remove_degenerate_faces)
        .def("fill_holes", &cumesh::CuMesh::fill_holes)
        .def("fill_holes_fast", &cumesh::fill_holes_fast)
        .def("repair_non_manifold_edges", &cumesh::CuMesh::repair_non_manifold_edges)
        .def("remove_non_manifold_faces", &cumesh::CuMesh::remove_non_manifold_faces)
        .def("remove_small_connected_components", &cumesh::CuMesh::remove_small_connected_components)
        .def("unify_face_orientations", &cumesh::CuMesh::unify_face_orientations)
        .def("simplify_step", &cumesh::CuMesh::simplify_step)
        .def("compute_charts", &cumesh::CuMesh::compute_charts)
        .def("read_atlas_charts", &cumesh::CuMesh::read_atlas_charts)
        .def("set_corner_attrs", &cumesh::CuMesh::set_corner_attrs)
        .def("read_corner_attrs", &cumesh::CuMesh::read_corner_attrs)
        .def("num_attr_channels", &cumesh::CuMesh::num_attr_channels)
        .def("set_vertex_attrs", &cumesh::CuMesh::set_vertex_attrs)
        .def("read_vertex_attrs", &cumesh::CuMesh::read_vertex_attrs)
        .def("num_vertex_attr_channels", &cumesh::CuMesh::num_vertex_attr_channels)
        .def("compute_vertex_metric", &cumesh::CuMesh::compute_vertex_metric,
             py::arg("weight_by_angle") = true)
           .def("evaluate_pn", &cumesh::CuMesh::evaluate_pn,
               py::arg("face_ids"),
               py::arg("uvw"))
        .def("adaptive_subdivide", &cumesh::CuMesh::adaptive_subdivide,
             py::arg("edge_thresh"),
             py::arg("pn_triangle") = false);

    // Remeshing functions
    m.def("get_sparse_voxel_grid_active_vertices", &cumesh::get_sparse_voxel_grid_active_vertices);
    m.def("simple_dual_contour", &cumesh::simple_dual_contour);
    m.def(
        "sparse_marching_cubes",
        &cumesh::sparse_marching_cubes,
        py::arg("hashmap_keys"),
        py::arg("hashmap_vals"),
        py::arg("cell_coords"),
        py::arg("scalar_values"),
        py::arg("triangle_table"),
        py::arg("W"),
        py::arg("H"),
        py::arg("D"),
        py::arg("iso_level") = 0.0f
    );
    m.def(
        "sparse_marching_cubes_indexed",
        &cumesh::sparse_marching_cubes_indexed,
        py::arg("hashmap_keys"),
        py::arg("hashmap_vals"),
        py::arg("cell_coords"),
        py::arg("scalar_values"),
        py::arg("triangle_table"),
        py::arg("W"),
        py::arg("H"),
        py::arg("D"),
        py::arg("iso_level") = 0.0f,
        py::arg("profile") = false
    );
    m.def(
        "sparse_competitive_flood",
        &cumesh::sparse_competitive_flood,
        py::arg("positive_neighbors"),
        py::arg("source_seeds"),
        py::arg("sink_seeds"),
        py::arg("barrier")
    );
    m.def(
        "sparse_pdhg",
        &cumesh::sparse_pdhg,
        py::arg("udf"),
        py::arg("edge_weights"),
        py::arg("positive_neighbors"),
        py::arg("source_seeds"),
        py::arg("sink_seeds"),
        py::arg("initial_primal"),
        py::arg("minimum_edge_cost"),
        py::arg("max_iterations"),
        py::arg("step_size"),
        py::arg("check_every"),
        py::arg("minimum_iterations"),
        py::arg("stable_checks"),
        py::arg("max_changed_labels"),
        py::arg("label_threshold") = 0.5f
    );
}