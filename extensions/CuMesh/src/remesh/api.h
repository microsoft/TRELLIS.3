/*
 * Hashmap
 *
 * Copyright (C) 2025, Jianfeng XIANG <belljig@outlook.com>
 * All rights reserved.
 *
 * Licensed under The MIT License [see LICENSE for details]
 *
 * Written by Jianfeng XIANG
 */

#pragma once
#include <torch/extension.h>


#define BLOCK_SIZE 256


namespace cumesh {

void bind_topology(pybind11::module_& module);

/**
 * Get the active vetices of a sparse voxel grid
 * 
 * @param hashmap_keys  [N] uint32/uint64 tensor containing the hashmap keys
 * @param hashmap_vals  [N] uint32 tensor containing the hashmap values as voxel indices
 * @param coords        [M, 3] int32 tensor containing the coordinates of the active voxels
 * @param W             the number of width dimensions
 * @param H             the number of height dimensions
 * @param D             the number of depth dimensions
 *  
 * @return              [L, 3] int32 tensor containing the active vertices
 */
torch::Tensor get_sparse_voxel_grid_active_vertices(
    torch::Tensor& hashmap_keys,
    torch::Tensor& hashmap_vals,
    const torch::Tensor& coords,
    const int W,
    const int H,
    const int D
);


/**
 * Isosurfacing a volume defined on vertices of a sparse voxel grid using a simple dual contouring algorithm.
 * Dual vertices are computed by mean of edge intersections.
 * 
 * @param hashmap_keys  [Nvert] uint32/uint64 hashmap of the vertices keys
 * @param hashmap_vals  [Nvert] uint32 tensor containing the hashmap values as vertex indices
 * @param coords        [Mvox, 3] int32 tensor containing the coordinates of the active voxels
 * @param udf           [Mvert] float tensor containing the UDF/SDF values at the vertices
 * @param W             the number of width dimensions
 * @param H             the number of height dimensions
 * @param D             the number of depth dimensions
 *
 * @return              [L, 3] float tensor containing the active vertices (Dual Vertices)
                        [L, 3] int32 tensor containing the intersected edges (1: intersected, 0: not intersected)
 */
std::tuple<torch::Tensor, torch::Tensor> simple_dual_contour(
    const torch::Tensor& hashmap_keys,
    const torch::Tensor& hashmap_vals,
    const torch::Tensor& coords,
    const torch::Tensor& udf,
    int W,
    int H,
    int D
);


/**
 * Extract an isosurface from sparse scalar samples using classic marching cubes.
 * Candidate cells with any missing corner are skipped. Output vertices are
 * cell-local and may contain duplicates across neighboring cells.
 *
 * @param hashmap_keys  Hashmap containing sparse sample coordinate keys.
 * @param hashmap_vals  Hashmap values indexing scalar_values.
 * @param cell_coords   [M, 3] int32 candidate cell minimum corners.
 * @param scalar_values [N] float32 scalar samples.
 * @param triangle_table [256, 16] int8 classic marching-cubes edge table.
 * @param W,H,D         Sparse sample grid dimensions.
 * @param iso_level     Extracted scalar level.
 *
 * @return [V, 3] float32 grid-space vertices and [F, 3] int32 faces.
 */
std::tuple<torch::Tensor, torch::Tensor> sparse_marching_cubes(
    const torch::Tensor& hashmap_keys,
    const torch::Tensor& hashmap_vals,
    const torch::Tensor& cell_coords,
    const torch::Tensor& scalar_values,
    const torch::Tensor& triangle_table,
    int W,
    int H,
    int D,
    float iso_level
);

// Indexed extraction uses uint64 edge/endpoint keys and int64 prefix offsets.
// Optional CUDA-event times: count_scan, insert_keys, compact_keys, emit_mesh (ms).
std::tuple<torch::Tensor, torch::Tensor, std::vector<double>> sparse_marching_cubes_indexed(
    const torch::Tensor& hashmap_keys,
    const torch::Tensor& hashmap_vals,
    const torch::Tensor& cell_coords,
    const torch::Tensor& scalar_values,
    const torch::Tensor& triangle_table,
    int W,
    int H,
    int D,
    float iso_level,
    bool profile
);


/**
 * Compute exact unweighted geodesic distances from source and sink seeds on an
 * undirected sparse six-neighbor graph. ``positive_neighbors`` stores the
 * +x/+y/+z neighbor index for each node, with self indices for missing edges.
 * Barrier nodes are not traversed.
 *
 * @return source distances, sink distances, source BFS steps, sink BFS steps.
 */
std::tuple<torch::Tensor, torch::Tensor, int64_t, int64_t> sparse_competitive_flood(
    const torch::Tensor& positive_neighbors,
    const torch::Tensor& source_seeds,
    const torch::Tensor& sink_seeds,
    const torch::Tensor& barrier
);


/**
 * Run PDHG for sparse weighted TV. Edge weights are precomputed once. Discrete
 * labels are checked periodically for early stopping. The graph is represented
 * by int32 +x/+y/+z neighbors with self indices for missing edges.
 */
std::tuple<torch::Tensor, int64_t, bool, torch::Tensor> sparse_pdhg(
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
);


} // namespace cumesh