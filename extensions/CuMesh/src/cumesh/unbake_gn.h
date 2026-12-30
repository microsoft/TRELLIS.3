#pragma once

#include <torch/extension.h>
#include <vector>


namespace cumesh {

std::vector<torch::Tensor> unbake_gn_face_terms_cuda(
    const torch::Tensor& vertices,
    const torch::Tensor& faces,
    const torch::Tensor& target_normals,
    const torch::Tensor& face_weights,
    double l1_epsilon
);

torch::Tensor unbake_gn_sd_metric_cuda(
    const torch::Tensor& current,
    const torch::Tensor& gradients,
    const torch::Tensor& valid,
    double weight
);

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
);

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
);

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
);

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
);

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
);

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
);

}  // namespace cumesh
