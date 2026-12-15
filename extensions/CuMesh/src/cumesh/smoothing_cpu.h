#pragma once

namespace cumesh {

class CuMesh;

namespace detail {

void cotangent_smooth_cpu(
    CuMesh& mesh,
    int iterations,
    float step_size,
    bool preserve_boundary,
    float cotangent_limit
);

void taubin_smooth_cpu(
    CuMesh& mesh,
    int iterations,
    float lambda,
    float mu,
    bool preserve_boundary,
    float cotangent_limit
);

void implicit_cotangent_smooth_cpu(
    CuMesh& mesh,
    float time_step,
    int iterations,
    int cg_max_iterations,
    float cg_tolerance,
    bool preserve_boundary,
    float cotangent_limit
);

} // namespace detail
} // namespace cumesh
