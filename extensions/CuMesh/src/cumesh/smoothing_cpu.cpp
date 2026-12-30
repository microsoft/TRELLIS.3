#include "smoothing_cpu.h"

#include "cumesh.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace cumesh {
namespace detail {
namespace {

struct CpuVec3 {
    float x;
    float y;
    float z;
};

struct CpuSmoothingTopology {
    std::vector<int> vert2face;
    std::vector<int> vert2face_offset;
    std::vector<uint8_t> vert_is_boundary;
};

inline CpuVec3 add(const CpuVec3& a, const CpuVec3& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline CpuVec3 subtract(const CpuVec3& a, const CpuVec3& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline CpuVec3 multiply(const CpuVec3& value, float scale) {
    return {value.x * scale, value.y * scale, value.z * scale};
}

inline CpuVec3 divide(const CpuVec3& value, float scale) {
    return {value.x / scale, value.y / scale, value.z / scale};
}

inline float dot(const CpuVec3& a, const CpuVec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline CpuVec3 cross(const CpuVec3& a, const CpuVec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

inline float norm(const CpuVec3& value) {
    return std::sqrt(dot(value, value));
}

inline float clamped_cotangent(
    const CpuVec3& u,
    const CpuVec3& v,
    float twice_area,
    float cotangent_limit
) {
    if (twice_area <= 1e-20f) return 0.0f;
    return std::fmin(
        std::fmax(dot(u, v) / twice_area, 0.0f),
        cotangent_limit
    );
}

inline uint64_t edge_key(int vertex_a, int vertex_b) {
    const uint32_t low = static_cast<uint32_t>(std::min(vertex_a, vertex_b));
    const uint32_t high = static_cast<uint32_t>(std::max(vertex_a, vertex_b));
    return (static_cast<uint64_t>(low) << 32) | high;
}

CpuSmoothingTopology build_topology(
    const int3* faces,
    int num_faces,
    int num_vertices,
    bool preserve_boundary
) {
    CpuSmoothingTopology topology;
    topology.vert2face_offset.assign(num_vertices + 1, 0);
    for (int face_id = 0; face_id < num_faces; ++face_id) {
        const int3 face = faces[face_id];
        ++topology.vert2face_offset[face.x + 1];
        ++topology.vert2face_offset[face.y + 1];
        ++topology.vert2face_offset[face.z + 1];
    }
    for (int vertex_id = 0; vertex_id < num_vertices; ++vertex_id) {
        topology.vert2face_offset[vertex_id + 1] +=
            topology.vert2face_offset[vertex_id];
    }

    topology.vert2face.resize(static_cast<size_t>(num_faces) * 3);
    std::vector<int> cursor = topology.vert2face_offset;
    for (int face_id = 0; face_id < num_faces; ++face_id) {
        const int3 face = faces[face_id];
        topology.vert2face[cursor[face.x]++] = face_id;
        topology.vert2face[cursor[face.y]++] = face_id;
        topology.vert2face[cursor[face.z]++] = face_id;
    }

    if (!preserve_boundary) return topology;

    topology.vert_is_boundary.assign(num_vertices, 0);
    std::vector<uint64_t> edges(static_cast<size_t>(num_faces) * 3);
    #pragma omp parallel for schedule(static)
    for (int face_id = 0; face_id < num_faces; ++face_id) {
        const int3 face = faces[face_id];
        const size_t base = static_cast<size_t>(face_id) * 3;
        edges[base] = edge_key(face.x, face.y);
        edges[base + 1] = edge_key(face.y, face.z);
        edges[base + 2] = edge_key(face.z, face.x);
    }
    std::sort(edges.begin(), edges.end());
    for (size_t begin = 0; begin < edges.size();) {
        size_t end = begin + 1;
        while (end < edges.size() && edges[end] == edges[begin]) ++end;
        if (end - begin == 1) {
            const uint64_t edge = edges[begin];
            topology.vert_is_boundary[static_cast<uint32_t>(edge >> 32)] = 1;
            topology.vert_is_boundary[static_cast<uint32_t>(edge)] = 1;
        }
        begin = end;
    }
    return topology;
}

std::vector<CpuVec3> read_vertices(const CuMesh& mesh) {
    std::vector<CpuVec3> vertices(mesh.vertices.size);
    #pragma omp parallel for schedule(static)
    for (int64_t vertex_id = 0;
         vertex_id < static_cast<int64_t>(mesh.vertices.size);
         ++vertex_id) {
        const float3 value = mesh.vertices.ptr[vertex_id];
        vertices[vertex_id] = {value.x, value.y, value.z};
    }
    return vertices;
}

void write_vertices(CuMesh& mesh, const std::vector<CpuVec3>& vertices) {
    #pragma omp parallel for schedule(static)
    for (int64_t vertex_id = 0;
         vertex_id < static_cast<int64_t>(vertices.size());
         ++vertex_id) {
        const CpuVec3 value = vertices[vertex_id];
        mesh.vertices.ptr[vertex_id] = {value.x, value.y, value.z};
    }
}

inline void face_neighbors(
    int vertex_id,
    const int3& face,
    int& neighbor_a,
    int& neighbor_b
) {
    if (face.x == vertex_id) {
        neighbor_a = face.y;
        neighbor_b = face.z;
    } else if (face.y == vertex_id) {
        neighbor_a = face.z;
        neighbor_b = face.x;
    } else {
        neighbor_a = face.x;
        neighbor_b = face.y;
    }
}

inline void face_stencil(
    int vertex_id,
    const int3& face,
    const CpuVec3& cotangents,
    int& neighbor_a,
    int& neighbor_b,
    float& weight_a,
    float& weight_b
) {
    if (face.x == vertex_id) {
        neighbor_a = face.y;
        neighbor_b = face.z;
        weight_a = cotangents.z;
        weight_b = cotangents.y;
    } else if (face.y == vertex_id) {
        neighbor_a = face.z;
        neighbor_b = face.x;
        weight_a = cotangents.x;
        weight_b = cotangents.z;
    } else {
        neighbor_a = face.x;
        neighbor_b = face.y;
        weight_a = cotangents.y;
        weight_b = cotangents.x;
    }
}

void apply_cotangent_step(
    const std::vector<CpuVec3>& vertices,
    const int3* faces,
    const CpuSmoothingTopology& topology,
    bool preserve_boundary,
    float cotangent_limit,
    float step_size,
    std::vector<CpuVec3>& output
) {
    const int num_vertices = static_cast<int>(vertices.size());
    #pragma omp parallel for schedule(static)
    for (int vertex_id = 0; vertex_id < num_vertices; ++vertex_id) {
        const CpuVec3 center = vertices[vertex_id];
        if (preserve_boundary && topology.vert_is_boundary[vertex_id]) {
            output[vertex_id] = center;
            continue;
        }

        CpuVec3 weighted_delta{0.0f, 0.0f, 0.0f};
        float weight_sum = 0.0f;
        const int begin = topology.vert2face_offset[vertex_id];
        const int end = topology.vert2face_offset[vertex_id + 1];
        for (int adjacency_id = begin; adjacency_id < end; ++adjacency_id) {
            const int3 face = faces[topology.vert2face[adjacency_id]];
            int neighbor_a;
            int neighbor_b;
            face_neighbors(vertex_id, face, neighbor_a, neighbor_b);

            const CpuVec3 edge_a = subtract(vertices[neighbor_a], center);
            const CpuVec3 edge_b = subtract(vertices[neighbor_b], center);
            const float twice_area = norm(cross(edge_a, edge_b));
            if (twice_area <= 1e-20f) continue;

            const float weight_a = clamped_cotangent(
                subtract(edge_a, edge_b), multiply(edge_b, -1.0f),
                twice_area, cotangent_limit);
            const float weight_b = clamped_cotangent(
                subtract(edge_b, edge_a), multiply(edge_a, -1.0f),
                twice_area, cotangent_limit);
            weighted_delta = add(
                weighted_delta,
                add(multiply(edge_a, weight_a), multiply(edge_b, weight_b))
            );
            weight_sum += weight_a + weight_b;
        }

        CpuVec3 updated = center;
        if (weight_sum > 1e-20f && std::isfinite(weight_sum)) {
            updated = add(
                updated,
                multiply(weighted_delta, step_size / weight_sum)
            );
        }
        output[vertex_id] = updated;
    }
}

void explicit_smooth_cpu(
    CuMesh& mesh,
    int iterations,
    const std::vector<float>& steps,
    bool preserve_boundary,
    float cotangent_limit
) {
    const int num_vertices = static_cast<int>(mesh.vertices.size);
    const int num_faces = static_cast<int>(mesh.faces.size);
    const CpuSmoothingTopology topology = build_topology(
        mesh.faces.ptr, num_faces, num_vertices, preserve_boundary);
    std::vector<CpuVec3> vertices = read_vertices(mesh);
    std::vector<CpuVec3> output(num_vertices);
    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (float step : steps) {
            apply_cotangent_step(
                vertices,
                mesh.faces.ptr,
                topology,
                preserve_boundary,
                cotangent_limit,
                step,
                output
            );
            vertices.swap(output);
        }
    }
    write_vertices(mesh, vertices);
}

double vector_dot(
    const std::vector<CpuVec3>& a,
    const std::vector<CpuVec3>& b
) {
    double result = 0.0;
    #pragma omp parallel for reduction(+:result) schedule(static)
    for (int64_t index = 0; index < static_cast<int64_t>(a.size()); ++index) {
        result += static_cast<double>(a[index].x) * b[index].x
                + static_cast<double>(a[index].y) * b[index].y
                + static_cast<double>(a[index].z) * b[index].z;
    }
    return result;
}

} // namespace

void cotangent_smooth_cpu(
    CuMesh& mesh,
    int iterations,
    float step_size,
    bool preserve_boundary,
    float cotangent_limit
) {
    explicit_smooth_cpu(
        mesh,
        iterations,
        {step_size},
        preserve_boundary,
        cotangent_limit
    );
}

void taubin_smooth_cpu(
    CuMesh& mesh,
    int iterations,
    float lambda,
    float mu,
    bool preserve_boundary,
    float cotangent_limit
) {
    explicit_smooth_cpu(
        mesh,
        iterations,
        {lambda, mu},
        preserve_boundary,
        cotangent_limit
    );
}

void implicit_cotangent_smooth_cpu(
    CuMesh& mesh,
    float time_step,
    int iterations,
    int cg_max_iterations,
    float cg_tolerance,
    bool preserve_boundary,
    float cotangent_limit
) {
    const int num_vertices = static_cast<int>(mesh.vertices.size);
    const int num_faces = static_cast<int>(mesh.faces.size);
    const CpuSmoothingTopology topology = build_topology(
        mesh.faces.ptr, num_faces, num_vertices, preserve_boundary);
    std::vector<CpuVec3> vertices = read_vertices(mesh);
    std::vector<CpuVec3> face_cotangents(num_faces);
    std::vector<float> face_twice_areas(num_faces);
    std::vector<float> diagonal(num_vertices);
    std::vector<CpuVec3> correction(num_vertices);
    std::vector<CpuVec3> residual(num_vertices);
    std::vector<CpuVec3> preconditioned_residual(num_vertices);
    std::vector<CpuVec3> direction(num_vertices);
    std::vector<CpuVec3> matrix_direction(num_vertices);
    std::vector<CpuVec3> updated_vertices(num_vertices);
    const double tolerance_squared =
        static_cast<double>(cg_tolerance) * cg_tolerance;

    for (int iteration = 0; iteration < iterations; ++iteration) {
        #pragma omp parallel for schedule(static)
        for (int face_id = 0; face_id < num_faces; ++face_id) {
            const int3 face = mesh.faces.ptr[face_id];
            const CpuVec3 p0 = vertices[face.x];
            const CpuVec3 p1 = vertices[face.y];
            const CpuVec3 p2 = vertices[face.z];
            const CpuVec3 edge01 = subtract(p1, p0);
            const CpuVec3 edge02 = subtract(p2, p0);
            const float twice_area = norm(cross(edge01, edge02));
            face_twice_areas[face_id] = twice_area;
            if (twice_area <= 1e-20f) {
                face_cotangents[face_id] = {0.0f, 0.0f, 0.0f};
                continue;
            }
            face_cotangents[face_id] = {
                clamped_cotangent(
                    subtract(p1, p0), subtract(p2, p0),
                    twice_area, cotangent_limit),
                clamped_cotangent(
                    subtract(p0, p1), subtract(p2, p1),
                    twice_area, cotangent_limit),
                clamped_cotangent(
                    subtract(p0, p2), subtract(p1, p2),
                    twice_area, cotangent_limit),
            };
        }

        #pragma omp parallel for schedule(static)
        for (int vertex_id = 0; vertex_id < num_vertices; ++vertex_id) {
            correction[vertex_id] = {0.0f, 0.0f, 0.0f};
            if (preserve_boundary && topology.vert_is_boundary[vertex_id]) {
                diagonal[vertex_id] = 1.0f;
                residual[vertex_id] = {0.0f, 0.0f, 0.0f};
                preconditioned_residual[vertex_id] = {0.0f, 0.0f, 0.0f};
                direction[vertex_id] = {0.0f, 0.0f, 0.0f};
                continue;
            }

            const CpuVec3 center = vertices[vertex_id];
            CpuVec3 weighted_delta{0.0f, 0.0f, 0.0f};
            float weight_sum = 0.0f;
            float double_mass = 0.0f;
            const int begin = topology.vert2face_offset[vertex_id];
            const int end = topology.vert2face_offset[vertex_id + 1];
            for (int adjacency_id = begin; adjacency_id < end; ++adjacency_id) {
                const int face_id = topology.vert2face[adjacency_id];
                const int3 face = mesh.faces.ptr[face_id];
                int neighbor_a;
                int neighbor_b;
                float weight_a;
                float weight_b;
                face_stencil(
                    vertex_id,
                    face,
                    face_cotangents[face_id],
                    neighbor_a,
                    neighbor_b,
                    weight_a,
                    weight_b
                );
                weighted_delta = add(
                    weighted_delta,
                    add(
                        multiply(subtract(vertices[neighbor_a], center), weight_a),
                        multiply(subtract(vertices[neighbor_b], center), weight_b)
                    )
                );
                weight_sum += weight_a + weight_b;
                double_mass += face_twice_areas[face_id] / 3.0f;
            }

            const float matrix_diagonal =
                double_mass + time_step * weight_sum;
            if (matrix_diagonal <= 1e-20f ||
                !std::isfinite(matrix_diagonal)) {
                diagonal[vertex_id] = 1.0f;
                residual[vertex_id] = {0.0f, 0.0f, 0.0f};
                preconditioned_residual[vertex_id] = {0.0f, 0.0f, 0.0f};
                direction[vertex_id] = {0.0f, 0.0f, 0.0f};
                continue;
            }

            const CpuVec3 rhs = multiply(weighted_delta, time_step);
            const CpuVec3 preconditioned = divide(rhs, matrix_diagonal);
            diagonal[vertex_id] = matrix_diagonal;
            residual[vertex_id] = rhs;
            preconditioned_residual[vertex_id] = preconditioned;
            direction[vertex_id] = preconditioned;
        }

        double rho = vector_dot(residual, preconditioned_residual);
        const double initial_rho = rho;
        if (initial_rho > 0.0 && std::isfinite(initial_rho)) {
            for (int cg_iteration = 0;
                 cg_iteration < cg_max_iterations;
                 ++cg_iteration) {
                #pragma omp parallel for schedule(static)
                for (int vertex_id = 0; vertex_id < num_vertices; ++vertex_id) {
                    if (preserve_boundary &&
                        topology.vert_is_boundary[vertex_id]) {
                        matrix_direction[vertex_id] = {0.0f, 0.0f, 0.0f};
                        continue;
                    }
                    CpuVec3 value = multiply(
                        direction[vertex_id], diagonal[vertex_id]);
                    CpuVec3 weighted_neighbors{0.0f, 0.0f, 0.0f};
                    const int begin = topology.vert2face_offset[vertex_id];
                    const int end = topology.vert2face_offset[vertex_id + 1];
                    for (int adjacency_id = begin;
                         adjacency_id < end;
                         ++adjacency_id) {
                        const int face_id = topology.vert2face[adjacency_id];
                        const int3 face = mesh.faces.ptr[face_id];
                        int neighbor_a;
                        int neighbor_b;
                        float weight_a;
                        float weight_b;
                        face_stencil(
                            vertex_id,
                            face,
                            face_cotangents[face_id],
                            neighbor_a,
                            neighbor_b,
                            weight_a,
                            weight_b
                        );
                        weighted_neighbors = add(
                            weighted_neighbors,
                            add(
                                multiply(direction[neighbor_a], weight_a),
                                multiply(direction[neighbor_b], weight_b)
                            )
                        );
                    }
                    matrix_direction[vertex_id] = subtract(
                        value,
                        multiply(weighted_neighbors, time_step)
                    );
                }

                const double denominator = vector_dot(
                    direction, matrix_direction);
                if (!(denominator > 0.0) || !std::isfinite(denominator)) break;
                const float alpha = static_cast<float>(rho / denominator);
                #pragma omp parallel for schedule(static)
                for (int vertex_id = 0; vertex_id < num_vertices; ++vertex_id) {
                    correction[vertex_id] = add(
                        correction[vertex_id],
                        multiply(direction[vertex_id], alpha)
                    );
                    residual[vertex_id] = subtract(
                        residual[vertex_id],
                        multiply(matrix_direction[vertex_id], alpha)
                    );
                    preconditioned_residual[vertex_id] = divide(
                        residual[vertex_id], diagonal[vertex_id]);
                }

                const double new_rho = vector_dot(
                    residual, preconditioned_residual);
                if (!std::isfinite(new_rho)) break;
                if (new_rho <= tolerance_squared * initial_rho) {
                    rho = new_rho;
                    break;
                }
                const float beta = static_cast<float>(new_rho / rho);
                #pragma omp parallel for schedule(static)
                for (int vertex_id = 0; vertex_id < num_vertices; ++vertex_id) {
                    direction[vertex_id] = add(
                        preconditioned_residual[vertex_id],
                        multiply(direction[vertex_id], beta)
                    );
                }
                rho = new_rho;
            }
        }

        #pragma omp parallel for schedule(static)
        for (int vertex_id = 0; vertex_id < num_vertices; ++vertex_id) {
            updated_vertices[vertex_id] = add(
                vertices[vertex_id], correction[vertex_id]);
        }
        vertices.swap(updated_vertices);
    }

    write_vertices(mesh, vertices);
}

} // namespace detail
} // namespace cumesh
