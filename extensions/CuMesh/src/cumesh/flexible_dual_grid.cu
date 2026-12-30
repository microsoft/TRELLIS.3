#include "cumesh.h"
#include "../shared.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include <cub/cub.cuh>

namespace cumesh {

namespace {

struct FdgCoord {
    int x, y, z;

    int& operator[](int axis) { return (&x)[axis]; }
    const int& operator[](int axis) const { return (&x)[axis]; }
};

struct FdgCoordHash {
    size_t operator()(const FdgCoord& v) const {
        const size_t p1 = 73856093;
        const size_t p2 = 19349663;
        const size_t p3 = 83492791;
        return size_t(v.x) * p1 ^ size_t(v.y) * p2 ^ size_t(v.z) * p3;
    }
};

struct FdgCoordEq {
    bool operator()(const FdgCoord& a, const FdgCoord& b) const {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }
};

struct FdgBool3 {
    bool x = false;
    bool y = false;
    bool z = false;
};

struct FdgVec2 {
    float x;
    float y;
};

struct FdgVec2d {
    double x;
    double y;
};

struct FdgVec3d {
    double x;
    double y;
    double z;

    double& operator[](int axis) { return (&x)[axis]; }
    const double& operator[](int axis) const { return (&x)[axis]; }
};

struct FdgQem {
    float e[10];

    FdgQem() { zero(); }

    void zero() {
        for (float& v : e) v = 0.0f;
    }

    void add(const FdgQem& q, float scale = 1.0f) {
        for (int i = 0; i < 10; ++i) e[i] += scale * q.e[i];
    }

    void add_outer(float a, float b, float c, float d, float scale = 1.0f) {
        e[0] += scale * a * a;
        e[1] += scale * a * b;
        e[2] += scale * a * c;
        e[3] += scale * a * d;
        e[4] += scale * b * b;
        e[5] += scale * b * c;
        e[6] += scale * b * d;
        e[7] += scale * c * c;
        e[8] += scale * c * d;
        e[9] += scale * d * d;
    }

    float get(int r, int c) const {
        if (r > c) std::swap(r, c);
        if (r == 0 && c == 0) return e[0];
        if (r == 0 && c == 1) return e[1];
        if (r == 0 && c == 2) return e[2];
        if (r == 0 && c == 3) return e[3];
        if (r == 1 && c == 1) return e[4];
        if (r == 1 && c == 2) return e[5];
        if (r == 1 && c == 3) return e[6];
        if (r == 2 && c == 2) return e[7];
        if (r == 2 && c == 3) return e[8];
        return e[9];
    }

    float evaluate(const float3& p) const {
        const float x = p.x;
        const float y = p.y;
        const float z = p.z;
        return e[0] * x * x
             + 2.0f * e[1] * x * y
             + 2.0f * e[2] * x * z
             + 2.0f * e[3] * x
             + e[4] * y * y
             + 2.0f * e[5] * y * z
             + 2.0f * e[6] * y
             + e[7] * z * z
             + 2.0f * e[8] * z
             + e[9];
    }
};

static inline float& axis_ref(float3& v, int axis) {
    return (&v.x)[axis];
}

static inline const float& axis_ref(const float3& v, int axis) {
    return (&v.x)[axis];
}

static inline int& axis_ref(int3& v, int axis) {
    return (&v.x)[axis];
}

static inline const int& axis_ref(const int3& v, int axis) {
    return (&v.x)[axis];
}

static inline FdgCoord make_coord(const int3& v) {
    return FdgCoord{v.x, v.y, v.z};
}

static inline float3 add3h(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

static inline float3 sub3h(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

static inline float3 mul3h(const float3& a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

static inline float dot3h(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

static inline float3 cross3h(const float3& a, const float3& b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

static inline float norm3h(const float3& a) {
    return std::sqrt(dot3h(a, a));
}

static inline float dot2h(const FdgVec2& a, const FdgVec2& b) {
    return a.x * b.x + a.y * b.y;
}

static inline float2 max2_zero(const FdgVec2& a) {
    return make_float2(std::max(a.x, 0.0f), std::max(a.y, 0.0f));
}

static inline float dot2_float2(const FdgVec2& a, const float2& b) {
    return a.x * b.x + a.y * b.y;
}

static inline float3 min3h(const float3& a, const float3& b) {
    return make_float3(std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z));
}

static inline float3 max3h(const float3& a, const float3& b) {
    return make_float3(std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z));
}

static inline float max_voxel_size(const float3& v) {
    return std::max(v.x, std::max(v.y, v.z));
}

static inline bool inside_closed(const float3& p, const float min_corner[3], const float max_corner[3]) {
    return p.x >= min_corner[0] && p.x <= max_corner[0]
        && p.y >= min_corner[1] && p.y <= max_corner[1]
        && p.z >= min_corner[2] && p.z <= max_corner[2];
}

static bool solve_symmetric_pinv_2x2(const float A[2][2], const float b[2], float x[2]) {
    const double a = A[0][0];
    const double off = 0.5 * (double(A[0][1]) + double(A[1][0]));
    const double d = A[1][1];
    const double tr = 0.5 * (a + d);
    const double diff = 0.5 * (a - d);
    const double rad = std::hypot(diff, off);
    const double lambda[2] = {tr + rad, tr - rad};
    const double tol = std::max(1e-12, std::abs(lambda[0]) * 1e-10);
    double out[2] = {0.0, 0.0};
    bool used = false;
    for (int i = 0; i < 2; ++i) {
        if (std::abs(lambda[i]) <= tol) continue;
        double vx, vy;
        if (std::abs(off) > 1e-20 || std::abs(lambda[i] - a) > 1e-20) {
            vx = off;
            vy = lambda[i] - a;
        } else {
            vx = (i == 0) ? 1.0 : 0.0;
            vy = (i == 0) ? 0.0 : 1.0;
        }
        const double n = std::hypot(vx, vy);
        if (n <= 0.0) continue;
        vx /= n;
        vy /= n;
        const double coeff = (vx * b[0] + vy * b[1]) / lambda[i];
        out[0] += coeff * vx;
        out[1] += coeff * vy;
        used = true;
    }
    x[0] = static_cast<float>(out[0]);
    x[1] = static_cast<float>(out[1]);
    return used && std::isfinite(x[0]) && std::isfinite(x[1]);
}

static bool solve_symmetric_pinv_3x3(const float A_in[3][3], const float b[3], float x[3]) {
    double A[3][3];
    double V[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            A[r][c] = 0.5 * (double(A_in[r][c]) + double(A_in[c][r]));
        }
    }
    for (int iter = 0; iter < 32; ++iter) {
        int p = 0;
        int q = 1;
        double best = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > best) { p = 0; q = 2; best = std::abs(A[0][2]); }
        if (std::abs(A[1][2]) > best) { p = 1; q = 2; best = std::abs(A[1][2]); }
        if (best < 1e-14) break;
        const double app = A[p][p];
        const double aqq = A[q][q];
        const double apq = A[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0.0;
        A[q][p] = 0.0;
        for (int k = 0; k < 3; ++k) {
            if (k == p || k == q) continue;
            const double akp = A[k][p];
            const double akq = A[k][q];
            A[k][p] = c * akp - s * akq;
            A[p][k] = A[k][p];
            A[k][q] = s * akp + c * akq;
            A[q][k] = A[k][q];
        }
        for (int k = 0; k < 3; ++k) {
            const double vkp = V[k][p];
            const double vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
        }
    }

    const double max_lambda = std::max(std::abs(A[0][0]), std::max(std::abs(A[1][1]), std::abs(A[2][2])));
    const double tol = std::max(1e-12, max_lambda * 1e-10);
    double out[3] = {0.0, 0.0, 0.0};
    bool used = false;
    for (int i = 0; i < 3; ++i) {
        const double lambda = A[i][i];
        if (std::abs(lambda) <= tol) continue;
        const double proj = V[0][i] * b[0] + V[1][i] * b[1] + V[2][i] * b[2];
        const double coeff = proj / lambda;
        out[0] += coeff * V[0][i];
        out[1] += coeff * V[1][i];
        out[2] += coeff * V[2][i];
        used = true;
    }
    x[0] = static_cast<float>(out[0]);
    x[1] = static_cast<float>(out[1]);
    x[2] = static_cast<float>(out[2]);
    return used && std::isfinite(x[0]) && std::isfinite(x[1]) && std::isfinite(x[2]);
}

static void consider_qem_point(const FdgQem& q, const float3& p, float& best, float3& best_p) {
    const float err = q.evaluate(p);
    if (std::isfinite(err) && err < best) {
        best = err;
        best_p = p;
    }
}

static float3 solve_constrained_qem(const FdgQem& q, const int3& coord, const float3& voxel_size) {
    float min_corner[3] = {
        coord.x * voxel_size.x,
        coord.y * voxel_size.y,
        coord.z * voxel_size.z,
    };
    float max_corner[3] = {
        (coord.x + 1) * voxel_size.x,
        (coord.y + 1) * voxel_size.y,
        (coord.z + 1) * voxel_size.z,
    };

    float A3[3][3] = {
        {q.get(0, 0), q.get(0, 1), q.get(0, 2)},
        {q.get(1, 0), q.get(1, 1), q.get(1, 2)},
        {q.get(2, 0), q.get(2, 1), q.get(2, 2)},
    };
    float b3[3] = {-q.get(0, 3), -q.get(1, 3), -q.get(2, 3)};
    float x3[3];
    if (solve_symmetric_pinv_3x3(A3, b3, x3)) {
        const float3 p = make_float3(x3[0], x3[1], x3[2]);
        if (inside_closed(p, min_corner, max_corner)) return p;
    }

    float best = std::numeric_limits<float>::infinity();
    float3 best_p = make_float3(min_corner[0], min_corner[1], min_corner[2]);

    for (int fixed_axis = 0; fixed_axis < 3; ++fixed_axis) {
        const int ax1 = (fixed_axis + 1) % 3;
        const int ax2 = (fixed_axis + 2) % 3;
        float A2[2][2] = {
            {q.get(ax1, ax1), q.get(ax1, ax2)},
            {q.get(ax2, ax1), q.get(ax2, ax2)},
        };
        for (int side = 0; side < 2; ++side) {
            const float fixed_value = side == 0 ? min_corner[fixed_axis] : max_corner[fixed_axis];
            float b2[2] = {
                -(q.get(ax1, fixed_axis) * fixed_value + q.get(ax1, 3)),
                -(q.get(ax2, fixed_axis) * fixed_value + q.get(ax2, 3)),
            };
            float x2[2];
            if (!solve_symmetric_pinv_2x2(A2, b2, x2)) continue;
            if (x2[0] < min_corner[ax1] || x2[0] > max_corner[ax1]) continue;
            if (x2[1] < min_corner[ax2] || x2[1] > max_corner[ax2]) continue;
            float3 p;
            axis_ref(p, fixed_axis) = fixed_value;
            axis_ref(p, ax1) = x2[0];
            axis_ref(p, ax2) = x2[1];
            consider_qem_point(q, p, best, best_p);
        }
    }

    for (int free_axis = 0; free_axis < 3; ++free_axis) {
        const int ax1 = (free_axis + 1) % 3;
        const int ax2 = (free_axis + 2) % 3;
        const float a = q.get(free_axis, free_axis);
        if (std::fabs(a) < 1e-12f) continue;
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                const float v1 = s1 == 0 ? min_corner[ax1] : max_corner[ax1];
                const float v2 = s2 == 0 ? min_corner[ax2] : max_corner[ax2];
                const float x = -(q.get(free_axis, ax1) * v1
                                + q.get(free_axis, ax2) * v2
                                + q.get(free_axis, 3)) / a;
                if (x < min_corner[free_axis] || x > max_corner[free_axis]) continue;
                float3 p;
                axis_ref(p, free_axis) = x;
                axis_ref(p, ax1) = v1;
                axis_ref(p, ax2) = v2;
                consider_qem_point(q, p, best, best_p);
            }
        }
    }

    for (int sx = 0; sx < 2; ++sx) {
        for (int sy = 0; sy < 2; ++sy) {
            for (int sz = 0; sz < 2; ++sz) {
                const float3 p = make_float3(
                    sx ? min_corner[0] : max_corner[0],
                    sy ? min_corner[1] : max_corner[1],
                    sz ? min_corner[2] : max_corner[2]);
                consider_qem_point(q, p, best, best_p);
            }
        }
    }
    return best_p;
}

static bool plane_qem_for_triangle(const float3& a, const float3& b, const float3& c, FdgQem& out) {
    const float3 e0 = sub3h(b, a);
    const float3 e1 = sub3h(c, b);
    const float3 n_raw = cross3h(e0, e1);
    const float len = norm3h(n_raw);
    if (!(len > 1e-20f)) return false;
    const float3 n = mul3h(n_raw, 1.0f / len);
    const float d = -dot3h(n, a);
    out.zero();
    out.add_outer(n.x, n.y, n.z, d);
    return true;
}

static void add_regularization(FdgQem& q, const float3& p, float scale) {
    q.e[0] += scale;
    q.e[3] += -scale * p.x;
    q.e[4] += scale;
    q.e[6] += -scale * p.y;
    q.e[7] += scale;
    q.e[8] += -scale * p.z;
    q.e[9] += scale * dot3h(p, p);
}

static void add_boundary_qem(FdgQem& q, const float3& v0, const float3& unit_dir, float scale) {
    const float dx = unit_dir.x;
    const float dy = unit_dir.y;
    const float dz = unit_dir.z;
    const float A00 = 1.0f - dx * dx;
    const float A01 = -dx * dy;
    const float A02 = -dx * dz;
    const float A11 = 1.0f - dy * dy;
    const float A12 = -dy * dz;
    const float A22 = 1.0f - dz * dz;
    const float b0 = -(A00 * v0.x + A01 * v0.y + A02 * v0.z);
    const float b1 = -(A01 * v0.x + A11 * v0.y + A12 * v0.z);
    const float b2 = -(A02 * v0.x + A12 * v0.y + A22 * v0.z);
    const float c = v0.x * (A00 * v0.x + A01 * v0.y + A02 * v0.z)
                  + v0.y * (A01 * v0.x + A11 * v0.y + A12 * v0.z)
                  + v0.z * (A02 * v0.x + A12 * v0.y + A22 * v0.z);
    q.e[0] += scale * A00;
    q.e[1] += scale * A01;
    q.e[2] += scale * A02;
    q.e[3] += scale * b0;
    q.e[4] += scale * A11;
    q.e[5] += scale * A12;
    q.e[6] += scale * b1;
    q.e[7] += scale * A22;
    q.e[8] += scale * b2;
    q.e[9] += scale * c;
}

static bool triangle_voxel_overlap_reference(
    const float3& p,
    const float3& voxel_size,
    const float3& v0,
    const float3& v1,
    const float3& v2
) {
    const float3 e0 = sub3h(v1, v0);
    const float3 e1 = sub3h(v2, v1);
    const float3 e2 = sub3h(v0, v2);
    const float3 n_raw = cross3h(e0, e1);
    const float n_len = norm3h(n_raw);
    if (!(n_len > 1e-20f)) return false;
    const float3 n = mul3h(n_raw, 1.0f / n_len);

    const float3 c = make_float3(
        n.x > 0.0f ? voxel_size.x : 0.0f,
        n.y > 0.0f ? voxel_size.y : 0.0f,
        n.z > 0.0f ? voxel_size.z : 0.0f);
    const float d1 = dot3h(n, sub3h(c, v0));
    const float d2 = dot3h(n, sub3h(sub3h(voxel_size, c), v0));
    const float n_dot_p = dot3h(n, p);
    if (((n_dot_p + d1) * (n_dot_p + d2)) > 0.0f) return false;

    const int mul_xy = (n.z < 0.0f) ? -1 : 1;
    const FdgVec2 n_xy_e0{float(-mul_xy) * e0.y, float(mul_xy) * e0.x};
    const FdgVec2 n_xy_e1{float(-mul_xy) * e1.y, float(mul_xy) * e1.x};
    const FdgVec2 n_xy_e2{float(-mul_xy) * e2.y, float(mul_xy) * e2.x};
    const FdgVec2 vs_xy{voxel_size.x, voxel_size.y};
    const float d_xy_e0 = -dot2h(n_xy_e0, FdgVec2{v0.x, v0.y})
                        + dot2h(FdgVec2{std::max(n_xy_e0.x, 0.0f), std::max(n_xy_e0.y, 0.0f)}, vs_xy);
    const float d_xy_e1 = -dot2h(n_xy_e1, FdgVec2{v1.x, v1.y})
                        + dot2h(FdgVec2{std::max(n_xy_e1.x, 0.0f), std::max(n_xy_e1.y, 0.0f)}, vs_xy);
    const float d_xy_e2 = -dot2h(n_xy_e2, FdgVec2{v2.x, v2.y})
                        + dot2h(FdgVec2{std::max(n_xy_e2.x, 0.0f), std::max(n_xy_e2.y, 0.0f)}, vs_xy);

    const FdgVec2 p_xy{p.x, p.y};
    if (dot2h(n_xy_e0, p_xy) + d_xy_e0 < 0.0f) return false;
    if (dot2h(n_xy_e1, p_xy) + d_xy_e1 < 0.0f) return false;
    if (dot2h(n_xy_e2, p_xy) + d_xy_e2 < 0.0f) return false;

    const int mul_yz = (n.x < 0.0f) ? -1 : 1;
    const FdgVec2 n_yz_e0{float(-mul_yz) * e0.z, float(mul_yz) * e0.y};
    const FdgVec2 n_yz_e1{float(-mul_yz) * e1.z, float(mul_yz) * e1.y};
    const FdgVec2 n_yz_e2{float(-mul_yz) * e2.z, float(mul_yz) * e2.y};
    const FdgVec2 vs_yz{voxel_size.y, voxel_size.z};
    const float d_yz_e0 = -dot2h(n_yz_e0, FdgVec2{v0.y, v0.z})
                        + dot2h(FdgVec2{std::max(n_yz_e0.x, 0.0f), std::max(n_yz_e0.y, 0.0f)}, vs_yz);
    const float d_yz_e1 = -dot2h(n_yz_e1, FdgVec2{v1.y, v1.z})
                        + dot2h(FdgVec2{std::max(n_yz_e1.x, 0.0f), std::max(n_yz_e1.y, 0.0f)}, vs_yz);
    const float d_yz_e2 = -dot2h(n_yz_e2, FdgVec2{v2.y, v2.z})
                        + dot2h(FdgVec2{std::max(n_yz_e2.x, 0.0f), std::max(n_yz_e2.y, 0.0f)}, vs_yz);
    const FdgVec2 p_yz{p.y, p.z};
    if (dot2h(n_yz_e0, p_yz) + d_yz_e0 < 0.0f) return false;
    if (dot2h(n_yz_e1, p_yz) + d_yz_e1 < 0.0f) return false;
    if (dot2h(n_yz_e2, p_yz) + d_yz_e2 < 0.0f) return false;

    const int mul_zx = (n.y < 0.0f) ? -1 : 1;
    const FdgVec2 n_zx_e0{float(-mul_zx) * e0.x, float(mul_zx) * e0.z};
    const FdgVec2 n_zx_e1{float(-mul_zx) * e1.x, float(mul_zx) * e1.z};
    const FdgVec2 n_zx_e2{float(-mul_zx) * e2.x, float(mul_zx) * e2.z};
    const FdgVec2 vs_zx{voxel_size.z, voxel_size.x};
    const float d_zx_e0 = -dot2h(n_zx_e0, FdgVec2{v0.z, v0.x})
                        + dot2h(FdgVec2{std::max(n_zx_e0.x, 0.0f), std::max(n_zx_e0.y, 0.0f)}, vs_zx);
    const float d_zx_e1 = -dot2h(n_zx_e1, FdgVec2{v1.z, v1.x})
                        + dot2h(FdgVec2{std::max(n_zx_e1.x, 0.0f), std::max(n_zx_e1.y, 0.0f)}, vs_zx);
    const float d_zx_e2 = -dot2h(n_zx_e2, FdgVec2{v2.z, v2.x})
                        + dot2h(FdgVec2{std::max(n_zx_e2.x, 0.0f), std::max(n_zx_e2.y, 0.0f)}, vs_zx);
    const FdgVec2 p_zx{p.z, p.x};
    if (dot2h(n_zx_e0, p_zx) + d_zx_e0 < 0.0f) return false;
    if (dot2h(n_zx_e1, p_zx) + d_zx_e1 < 0.0f) return false;
    if (dot2h(n_zx_e2, p_zx) + d_zx_e2 < 0.0f) return false;

    return true;
}

static double lerp_scalar(double a, double b, double t, double val_a, double val_b) {
    if (a == b) return val_a;
    const double alpha = (t - a) / (b - a);
    return (1.0 - alpha) * val_a + alpha * val_b;
}

static FdgVec2d lerp_vec2d(double a, double b, double t, const FdgVec2d& val_a, const FdgVec2d& val_b) {
    return FdgVec2d{
        lerp_scalar(a, b, t, val_a.x, val_b.x),
        lerp_scalar(a, b, t, val_a.y, val_b.y),
    };
}

static uint64_t edge_key(int a, int b) {
    const uint32_t lo = static_cast<uint32_t>(std::min(a, b));
    const uint32_t hi = static_cast<uint32_t>(std::max(a, b));
    return (uint64_t(lo) << 32) | uint64_t(hi);
}

static std::unordered_map<uint64_t, int> build_edge_counts(const int3* faces, int num_faces) {
    std::unordered_map<uint64_t, int> edge_count;
    edge_count.reserve(static_cast<size_t>(num_faces) * 3);
    for (int fid = 0; fid < num_faces; ++fid) {
        const int3 f = faces[fid];
        const int vids[3] = {f.x, f.y, f.z};
        for (int i = 0; i < 3; ++i) {
            edge_count[edge_key(vids[i], vids[(i + 1) % 3])] += 1;
        }
    }
    return edge_count;
}

static void set_intersected_axis(FdgBool3& flags, int axis) {
    if (axis == 0) flags.x = true;
    if (axis == 1) flags.y = true;
    if (axis == 2) flags.z = true;
}

static void reference_intersect_qef(
    const float3* vertices,
    const int3* faces,
    int num_faces,
    const float3& voxel_size,
    const int3& grid_min,
    const int3& grid_max,
    std::unordered_map<FdgCoord, size_t, FdgCoordHash, FdgCoordEq>& hash_table,
    std::vector<int3>& voxels,
    std::vector<float3>& means,
    std::vector<float>& cnt,
    std::vector<FdgBool3>& intersected,
    std::vector<FdgQem>& qefs
) {
    auto add_hit = [&](const FdgCoord& coord, const float3& hit, int axis, bool owns_flag, const FdgQem& tri_q) {
        auto it = hash_table.find(coord);
        if (it == hash_table.end()) {
            const size_t idx = voxels.size();
            hash_table.emplace(coord, idx);
            voxels.push_back(make_int3(coord.x, coord.y, coord.z));
            means.push_back(hit);
            cnt.push_back(1.0f);
            FdgBool3 flags;
            if (owns_flag) set_intersected_axis(flags, axis);
            intersected.push_back(flags);
            qefs.push_back(tri_q);
        } else {
            const size_t idx = it->second;
            means[idx] = add3h(means[idx], hit);
            cnt[idx] += 1.0f;
            if (owns_flag) set_intersected_axis(intersected[idx], axis);
            qefs[idx].add(tri_q);
        }
    };

    for (int fid = 0; fid < num_faces; ++fid) {
        const int3 f = faces[fid];
        const float3 v0 = vertices[f.x];
        const float3 v1 = vertices[f.y];
        const float3 v2 = vertices[f.z];
        FdgQem tri_q;
        if (!plane_qem_for_triangle(v0, v1, v2, tri_q)) continue;

        auto scan_line_fill = [&](int axis) {
            const int ax0 = (axis + 1) % 3;
            const int ax1 = (axis + 2) % 3;
            std::array<FdgVec3d, 3> t = {
                FdgVec3d{axis_ref(v0, ax0), axis_ref(v0, ax1), axis_ref(v0, axis)},
                FdgVec3d{axis_ref(v1, ax0), axis_ref(v1, ax1), axis_ref(v1, axis)},
                FdgVec3d{axis_ref(v2, ax0), axis_ref(v2, ax1), axis_ref(v2, axis)},
            };
            std::sort(t.begin(), t.end(), [](const FdgVec3d& a, const FdgVec3d& b) {
                return a.y < b.y;
            });

            const int start = std::clamp(int(t[0].y / axis_ref(voxel_size, ax1)), axis_ref(grid_min, ax1), axis_ref(grid_max, ax1) - 1);
            const int mid = std::clamp(int(t[1].y / axis_ref(voxel_size, ax1)), axis_ref(grid_min, ax1), axis_ref(grid_max, ax1) - 1);
            const int end = std::clamp(int(t[2].y / axis_ref(voxel_size, ax1)), axis_ref(grid_min, ax1), axis_ref(grid_max, ax1) - 1);

            auto scan_line_half = [&](int row_start, int row_end, const FdgVec3d& ta, const FdgVec3d& tb, const FdgVec3d& tc) {
                for (int y_idx = row_start; y_idx < row_end; ++y_idx) {
                    const double y = (y_idx + 1) * axis_ref(voxel_size, ax1);
                    FdgVec2d p3 = lerp_vec2d(ta.y, tb.y, y, FdgVec2d{ta.x, ta.z}, FdgVec2d{tb.x, tb.z});
                    FdgVec2d p4 = lerp_vec2d(ta.y, tc.y, y, FdgVec2d{ta.x, ta.z}, FdgVec2d{tc.x, tc.z});
                    if (p3.x > p4.x) std::swap(p3, p4);
                    const int line_start = std::clamp(int(p3.x / axis_ref(voxel_size, ax0)), axis_ref(grid_min, ax0), axis_ref(grid_max, ax0) - 1);
                    const int line_end = std::clamp(int(p4.x / axis_ref(voxel_size, ax0)), axis_ref(grid_min, ax0), axis_ref(grid_max, ax0) - 1);
                    for (int x_idx = line_start; x_idx < line_end; ++x_idx) {
                        const double x = (x_idx + 1) * axis_ref(voxel_size, ax0);
                        const double z = lerp_scalar(p3.x, p4.x, x, p3.y, p4.y);
                        const int z_idx = int(z / axis_ref(voxel_size, axis));
                        if (z_idx < axis_ref(grid_min, axis) || z_idx >= axis_ref(grid_max, axis)) continue;
                        for (int dx = 0; dx < 2; ++dx) {
                            for (int dy = 0; dy < 2; ++dy) {
                                FdgCoord coord;
                                coord[ax0] = x_idx + dx;
                                coord[ax1] = y_idx + dy;
                                coord[axis] = z_idx;
                                float3 hit;
                                axis_ref(hit, ax0) = static_cast<float>(x);
                                axis_ref(hit, ax1) = static_cast<float>(y);
                                axis_ref(hit, axis) = static_cast<float>(z);
                                add_hit(coord, hit, axis, dx == 0 && dy == 0, tri_q);
                            }
                        }
                    }
                }
            };

            scan_line_half(start, mid, t[0], t[1], t[2]);
            scan_line_half(mid, end, t[2], t[1], t[0]);
        };

        scan_line_fill(0);
        scan_line_fill(1);
        scan_line_fill(2);
    }
}

static void reference_face_qef(
    const float3* vertices,
    const int3* faces,
    int num_faces,
    const float3& voxel_size,
    const int3& grid_min,
    const int3& grid_max,
    const std::unordered_map<FdgCoord, size_t, FdgCoordHash, FdgCoordEq>& hash_table,
    std::vector<FdgQem>& qefs
) {
    for (int fid = 0; fid < num_faces; ++fid) {
        const int3 f = faces[fid];
        const float3 v0 = vertices[f.x];
        const float3 v1 = vertices[f.y];
        const float3 v2 = vertices[f.z];
        FdgQem tri_q;
        if (!plane_qem_for_triangle(v0, v1, v2, tri_q)) continue;

        const float3 bb_min_f = make_float3(
            std::min(v0.x, std::min(v1.x, v2.x)) / voxel_size.x,
            std::min(v0.y, std::min(v1.y, v2.y)) / voxel_size.y,
            std::min(v0.z, std::min(v1.z, v2.z)) / voxel_size.z);
        const float3 bb_max_f = make_float3(
            std::max(v0.x, std::max(v1.x, v2.x)) / voxel_size.x,
            std::max(v0.y, std::max(v1.y, v2.y)) / voxel_size.y,
            std::max(v0.z, std::max(v1.z, v2.z)) / voxel_size.z);
        const int3 bb_min = make_int3(
            std::max(int(bb_min_f.x), grid_min.x),
            std::max(int(bb_min_f.y), grid_min.y),
            std::max(int(bb_min_f.z), grid_min.z));
        const int3 bb_max = make_int3(
            std::min(int(bb_max_f.x + 1.0f), grid_max.x),
            std::min(int(bb_max_f.y + 1.0f), grid_max.y),
            std::min(int(bb_max_f.z + 1.0f), grid_max.z));

        for (int z = bb_min.z; z < bb_max.z; ++z) {
            for (int y = bb_min.y; y < bb_max.y; ++y) {
                for (int x = bb_min.x; x < bb_max.x; ++x) {
                    const float3 p = make_float3(x * voxel_size.x, y * voxel_size.y, z * voxel_size.z);
                    if (!triangle_voxel_overlap_reference(p, voxel_size, v0, v1, v2)) continue;
                    const auto it = hash_table.find(FdgCoord{x, y, z});
                    if (it != hash_table.end()) qefs[it->second].add(tri_q);
                }
            }
        }
    }
}

static void reference_boundary_qef(
    const float3* vertices,
    const int3* faces,
    int num_faces,
    const float3& voxel_size,
    const int3& grid_min,
    const int3& grid_max,
    float boundary_weight,
    const std::unordered_map<uint64_t, int>& edge_count,
    const std::unordered_map<FdgCoord, size_t, FdgCoordHash, FdgCoordEq>& hash_table,
    std::vector<FdgQem>& qefs
) {
    if (boundary_weight <= 0.0f) return;
    (void)faces;
    (void)num_faces;

    for (const auto& kv : edge_count) {
        if (kv.second != 1) continue;
        const int v0_id = static_cast<int>(kv.first >> 32);
        const int v1_id = static_cast<int>(kv.first & 0xffffffffu);
        const float3 v0 = vertices[v0_id];
        const float3 v1 = vertices[v1_id];
        const float3 d = sub3h(v1, v0);
        const double segment_length = std::sqrt(double(dot3h(d, d)));
        if (segment_length < 1e-6) continue;
        const float3 unit_dir = mul3h(d, float(1.0 / segment_length));

        FdgQem edge_q;
        add_boundary_qem(edge_q, v0, unit_dir, boundary_weight);

        int3 current = make_int3(
            int(std::floor(v0.x / voxel_size.x)),
            int(std::floor(v0.y / voxel_size.y)),
            int(std::floor(v0.z / voxel_size.z)));
        const int3 step = make_int3(
            unit_dir.x > 0.0f ? 1 : -1,
            unit_dir.y > 0.0f ? 1 : -1,
            unit_dir.z > 0.0f ? 1 : -1);
        double t_max[3];
        double t_delta[3];
        for (int axis = 0; axis < 3; ++axis) {
            const double dir_axis = axis_ref(unit_dir, axis);
            if (dir_axis == 0.0) {
                t_max[axis] = std::numeric_limits<double>::infinity();
                t_delta[axis] = std::numeric_limits<double>::infinity();
            } else {
                const float border = axis_ref(voxel_size, axis)
                    * (axis_ref(current, axis) + (axis_ref(step, axis) > 0 ? 1 : 0));
                t_max[axis] = (border - axis_ref(v0, axis)) / dir_axis;
                t_delta[axis] = axis_ref(voxel_size, axis) / std::abs(dir_axis);
            }
        }

        auto add_current = [&]() {
            if (current.x < grid_min.x || current.x >= grid_max.x
             || current.y < grid_min.y || current.y >= grid_max.y
             || current.z < grid_min.z || current.z >= grid_max.z) return;
            const auto it = hash_table.find(make_coord(current));
            if (it != hash_table.end()) qefs[it->second].add(edge_q);
        };

        add_current();
        while (true) {
            int axis;
            if (t_max[0] < t_max[1]) {
                axis = (t_max[0] < t_max[2]) ? 0 : 2;
            } else {
                axis = (t_max[1] < t_max[2]) ? 1 : 2;
            }
            if (t_max[axis] > segment_length) break;
            axis_ref(current, axis) += axis_ref(step, axis);
            t_max[axis] += t_delta[axis];
            add_current();
        }
    }
}

struct DeviceFdgQem {
    float e[10];
};

__device__ __forceinline__ float& d_axis(float3& v, int axis) {
    return (&v.x)[axis];
}

__device__ __forceinline__ const float& d_axis(const float3& v, int axis) {
    return (&v.x)[axis];
}

__device__ __forceinline__ int& d_axis(int3& v, int axis) {
    return (&v.x)[axis];
}

__device__ __forceinline__ const int& d_axis(const int3& v, int axis) {
    return (&v.x)[axis];
}

__device__ __forceinline__ float3 d_add3(const float3& a, const float3& b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 d_sub3(const float3& a, const float3& b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 d_mul3(const float3& a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float d_dot3(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 d_cross3(const float3& a, const float3& b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float d_norm3(const float3& a) {
    return sqrtf(d_dot3(a, a));
}

__device__ __forceinline__ bool d_sat_axis_overlap_cube(
    const float3& axis,
    const float3& v0,
    const float3& v1,
    const float3& v2,
    float half_extent,
    float eps
) {
    const float axis_len_sq = d_dot3(axis, axis);
    if (axis_len_sq <= 1e-30f) return true;
    const float p0 = d_dot3(v0, axis);
    const float p1 = d_dot3(v1, axis);
    const float p2 = d_dot3(v2, axis);
    const float mn = fminf(p0, fminf(p1, p2));
    const float mx = fmaxf(p0, fmaxf(p1, p2));
    const float r = half_extent * (fabsf(axis.x) + fabsf(axis.y) + fabsf(axis.z));
    return !(mn > r + eps || mx < -r - eps);
}

__device__ __forceinline__ float3 d_cross_edge_box_axis(const float3& edge, int axis) {
    if (axis == 0) return make_float3(0.0f, edge.z, -edge.y);
    if (axis == 1) return make_float3(-edge.z, 0.0f, edge.x);
    return make_float3(edge.y, -edge.x, 0.0f);
}

__device__ __forceinline__ bool d_triangle_linf_cube_overlap(
    const float3& center,
    float half_extent,
    const float3& a,
    const float3& b,
    const float3& c
) {
    const float eps = fmaxf(1e-6f, half_extent * 1e-4f);
    const float h = half_extent + eps;
    const float3 v0 = d_sub3(a, center);
    const float3 v1 = d_sub3(b, center);
    const float3 v2 = d_sub3(c, center);

    const float min_x = fminf(v0.x, fminf(v1.x, v2.x));
    const float max_x = fmaxf(v0.x, fmaxf(v1.x, v2.x));
    if (min_x > h || max_x < -h) return false;
    const float min_y = fminf(v0.y, fminf(v1.y, v2.y));
    const float max_y = fmaxf(v0.y, fmaxf(v1.y, v2.y));
    if (min_y > h || max_y < -h) return false;
    const float min_z = fminf(v0.z, fminf(v1.z, v2.z));
    const float max_z = fmaxf(v0.z, fmaxf(v1.z, v2.z));
    if (min_z > h || max_z < -h) return false;

    const float3 e0 = d_sub3(v1, v0);
    const float3 e1 = d_sub3(v2, v1);
    const float3 e2 = d_sub3(v0, v2);
    const float3 normal = d_cross3(e0, e1);
    if (!d_sat_axis_overlap_cube(normal, v0, v1, v2, half_extent, eps)) return false;

    const float3 edges[3] = {e0, e1, e2};
    #pragma unroll
    for (int edge_id = 0; edge_id < 3; ++edge_id) {
        #pragma unroll
        for (int axis = 0; axis < 3; ++axis) {
            const float3 sat_axis = d_cross_edge_box_axis(edges[edge_id], axis);
            if (!d_sat_axis_overlap_cube(sat_axis, v0, v1, v2, half_extent, eps)) return false;
        }
    }
    return true;
}

__device__ __forceinline__ float d_qem_get(const DeviceFdgQem& q, int r, int c) {
    if (r > c) {
        const int t = r;
        r = c;
        c = t;
    }
    if (r == 0 && c == 0) return q.e[0];
    if (r == 0 && c == 1) return q.e[1];
    if (r == 0 && c == 2) return q.e[2];
    if (r == 0 && c == 3) return q.e[3];
    if (r == 1 && c == 1) return q.e[4];
    if (r == 1 && c == 2) return q.e[5];
    if (r == 1 && c == 3) return q.e[6];
    if (r == 2 && c == 2) return q.e[7];
    if (r == 2 && c == 3) return q.e[8];
    return q.e[9];
}

__device__ __forceinline__ void d_qem_zero(DeviceFdgQem& q) {
    #pragma unroll
    for (int i = 0; i < 10; ++i) q.e[i] = 0.0f;
}

__device__ __forceinline__ void d_qem_add(DeviceFdgQem& q, const DeviceFdgQem& other) {
    #pragma unroll
    for (int i = 0; i < 10; ++i) q.e[i] += other.e[i];
}

__device__ __forceinline__ void d_qem_add_outer(DeviceFdgQem& q, float a, float b, float c, float d) {
    q.e[0] += a * a;
    q.e[1] += a * b;
    q.e[2] += a * c;
    q.e[3] += a * d;
    q.e[4] += b * b;
    q.e[5] += b * c;
    q.e[6] += b * d;
    q.e[7] += c * c;
    q.e[8] += c * d;
    q.e[9] += d * d;
}

__device__ __forceinline__ void d_qem_add_boundary(
    DeviceFdgQem& q,
    const float3& v0,
    const float3& unit_dir,
    float scale
) {
    const float dx = unit_dir.x;
    const float dy = unit_dir.y;
    const float dz = unit_dir.z;
    const float A00 = 1.0f - dx * dx;
    const float A01 = -dx * dy;
    const float A02 = -dx * dz;
    const float A11 = 1.0f - dy * dy;
    const float A12 = -dy * dz;
    const float A22 = 1.0f - dz * dz;
    const float b0 = -(A00 * v0.x + A01 * v0.y + A02 * v0.z);
    const float b1 = -(A01 * v0.x + A11 * v0.y + A12 * v0.z);
    const float b2 = -(A02 * v0.x + A12 * v0.y + A22 * v0.z);
    const float c = v0.x * (A00 * v0.x + A01 * v0.y + A02 * v0.z)
                  + v0.y * (A01 * v0.x + A11 * v0.y + A12 * v0.z)
                  + v0.z * (A02 * v0.x + A12 * v0.y + A22 * v0.z);
    q.e[0] += scale * A00;
    q.e[1] += scale * A01;
    q.e[2] += scale * A02;
    q.e[3] += scale * b0;
    q.e[4] += scale * A11;
    q.e[5] += scale * A12;
    q.e[6] += scale * b1;
    q.e[7] += scale * A22;
    q.e[8] += scale * b2;
    q.e[9] += scale * c;
}

__device__ __forceinline__ bool d_plane_qem_from_grid_plane(
    const float4& plane,
    const float3& box_center_grid,
    DeviceFdgQem& out
) {
    if (!isfinite(plane.w)) return false;
    const float d_centered = plane.w
        + plane.x * box_center_grid.x
        + plane.y * box_center_grid.y
        + plane.z * box_center_grid.z;
    d_qem_zero(out);
    d_qem_add_outer(out, plane.x, plane.y, plane.z, d_centered);
    return true;
}

__device__ __forceinline__ float d_qem_eval(const DeviceFdgQem& q, const float3& p) {
    const float x = p.x;
    const float y = p.y;
    const float z = p.z;
    return q.e[0] * x * x
         + 2.0f * q.e[1] * x * y
         + 2.0f * q.e[2] * x * z
         + 2.0f * q.e[3] * x
         + q.e[4] * y * y
         + 2.0f * q.e[5] * y * z
         + 2.0f * q.e[6] * y
         + q.e[7] * z * z
         + 2.0f * q.e[8] * z
         + q.e[9];
}

__device__ __forceinline__ void d_qem_add_regularization(DeviceFdgQem& q, const float3& p, float scale) {
    q.e[0] += scale;
    q.e[3] += -scale * p.x;
    q.e[4] += scale;
    q.e[6] += -scale * p.y;
    q.e[7] += scale;
    q.e[8] += -scale * p.z;
    q.e[9] += scale * d_dot3(p, p);
}

__device__ __forceinline__ bool d_inside_closed(const float3& p, const float min_corner[3], const float max_corner[3]) {
    return p.x >= min_corner[0] && p.x <= max_corner[0]
        && p.y >= min_corner[1] && p.y <= max_corner[1]
        && p.z >= min_corner[2] && p.z <= max_corner[2];
}

__device__ __forceinline__ bool d_solve_pinv_2x2(const float A[2][2], const float b[2], float x[2]) {
    const double a = A[0][0];
    const double off = 0.5 * (double(A[0][1]) + double(A[1][0]));
    const double d = A[1][1];
    const double tr = 0.5 * (a + d);
    const double diff = 0.5 * (a - d);
    const double rad = hypot(diff, off);
    const double lambda0 = tr + rad;
    const double lambda1 = tr - rad;
    const double tol = fmax(1e-12, fabs(lambda0) * 1e-10);
    double out0 = 0.0;
    double out1 = 0.0;
    bool used = false;
    for (int i = 0; i < 2; ++i) {
        const double lambda = (i == 0) ? lambda0 : lambda1;
        if (fabs(lambda) <= tol) continue;
        double vx, vy;
        if (fabs(off) > 1e-20 || fabs(lambda - a) > 1e-20) {
            vx = off;
            vy = lambda - a;
        } else {
            vx = (i == 0) ? 1.0 : 0.0;
            vy = (i == 0) ? 0.0 : 1.0;
        }
        const double n = hypot(vx, vy);
        if (n <= 0.0) continue;
        vx /= n;
        vy /= n;
        const double coeff = (vx * b[0] + vy * b[1]) / lambda;
        out0 += coeff * vx;
        out1 += coeff * vy;
        used = true;
    }
    x[0] = static_cast<float>(out0);
    x[1] = static_cast<float>(out1);
    return used && isfinite(x[0]) && isfinite(x[1]);
}

__device__ __forceinline__ bool d_solve_pinv_3x3(const float A_in[3][3], const float b[3], float x[3]) {
    double A[3][3];
    double V[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            A[r][c] = 0.5 * (double(A_in[r][c]) + double(A_in[c][r]));
        }
    }
    for (int iter = 0; iter < 32; ++iter) {
        int p = 0;
        int q = 1;
        double best = fabs(A[0][1]);
        if (fabs(A[0][2]) > best) { p = 0; q = 2; best = fabs(A[0][2]); }
        if (fabs(A[1][2]) > best) { p = 1; q = 2; best = fabs(A[1][2]); }
        if (best < 1e-14) break;
        const double app = A[p][p];
        const double aqq = A[q][q];
        const double apq = A[p][q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
        const double cc = 1.0 / sqrt(1.0 + t * t);
        const double ss = t * cc;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0.0;
        A[q][p] = 0.0;
        for (int k = 0; k < 3; ++k) {
            if (k == p || k == q) continue;
            const double akp = A[k][p];
            const double akq = A[k][q];
            A[k][p] = cc * akp - ss * akq;
            A[p][k] = A[k][p];
            A[k][q] = ss * akp + cc * akq;
            A[q][k] = A[k][q];
        }
        for (int k = 0; k < 3; ++k) {
            const double vkp = V[k][p];
            const double vkq = V[k][q];
            V[k][p] = cc * vkp - ss * vkq;
            V[k][q] = ss * vkp + cc * vkq;
        }
    }
    const double max_lambda = fmax(fabs(A[0][0]), fmax(fabs(A[1][1]), fabs(A[2][2])));
    const double tol = fmax(1e-12, max_lambda * 1e-10);
    double out[3] = {0.0, 0.0, 0.0};
    bool used = false;
    for (int i = 0; i < 3; ++i) {
        const double lambda = A[i][i];
        if (fabs(lambda) <= tol) continue;
        const double proj = V[0][i] * b[0] + V[1][i] * b[1] + V[2][i] * b[2];
        const double coeff = proj / lambda;
        out[0] += coeff * V[0][i];
        out[1] += coeff * V[1][i];
        out[2] += coeff * V[2][i];
        used = true;
    }
    x[0] = static_cast<float>(out[0]);
    x[1] = static_cast<float>(out[1]);
    x[2] = static_cast<float>(out[2]);
    return used && isfinite(x[0]) && isfinite(x[1]) && isfinite(x[2]);
}

__device__ __forceinline__ void d_consider_qem_point(
    const DeviceFdgQem& q,
    const float3& p,
    float& best,
    float3& best_p
) {
    const float err = d_qem_eval(q, p);
    if (isfinite(err) && err < best) {
        best = err;
        best_p = p;
    }
}

__device__ __forceinline__ float3 d_solve_constrained_qem(
    const DeviceFdgQem& q,
    const float3& box_min,
    const float3& box_max
) {
    float min_corner[3] = {
        box_min.x,
        box_min.y,
        box_min.z,
    };
    float max_corner[3] = {
        box_max.x,
        box_max.y,
        box_max.z,
    };
    float A3[3][3] = {
        {d_qem_get(q, 0, 0), d_qem_get(q, 0, 1), d_qem_get(q, 0, 2)},
        {d_qem_get(q, 1, 0), d_qem_get(q, 1, 1), d_qem_get(q, 1, 2)},
        {d_qem_get(q, 2, 0), d_qem_get(q, 2, 1), d_qem_get(q, 2, 2)},
    };
    float b3[3] = {-d_qem_get(q, 0, 3), -d_qem_get(q, 1, 3), -d_qem_get(q, 2, 3)};
    float x3[3];
    if (d_solve_pinv_3x3(A3, b3, x3)) {
        const float3 p = make_float3(x3[0], x3[1], x3[2]);
        if (d_inside_closed(p, min_corner, max_corner)) return p;
    }

    float best = INFINITY;
    float3 best_p = make_float3(min_corner[0], min_corner[1], min_corner[2]);
    for (int fixed_axis = 0; fixed_axis < 3; ++fixed_axis) {
        const int ax1 = (fixed_axis + 1) % 3;
        const int ax2 = (fixed_axis + 2) % 3;
        float A2[2][2] = {
            {d_qem_get(q, ax1, ax1), d_qem_get(q, ax1, ax2)},
            {d_qem_get(q, ax2, ax1), d_qem_get(q, ax2, ax2)},
        };
        for (int side = 0; side < 2; ++side) {
            const float fixed_value = side == 0 ? min_corner[fixed_axis] : max_corner[fixed_axis];
            float b2[2] = {
                -(d_qem_get(q, ax1, fixed_axis) * fixed_value + d_qem_get(q, ax1, 3)),
                -(d_qem_get(q, ax2, fixed_axis) * fixed_value + d_qem_get(q, ax2, 3)),
            };
            float x2[2];
            if (!d_solve_pinv_2x2(A2, b2, x2)) continue;
            if (x2[0] < min_corner[ax1] || x2[0] > max_corner[ax1]) continue;
            if (x2[1] < min_corner[ax2] || x2[1] > max_corner[ax2]) continue;
            float3 p;
            d_axis(p, fixed_axis) = fixed_value;
            d_axis(p, ax1) = x2[0];
            d_axis(p, ax2) = x2[1];
            d_consider_qem_point(q, p, best, best_p);
        }
    }
    for (int free_axis = 0; free_axis < 3; ++free_axis) {
        const int ax1 = (free_axis + 1) % 3;
        const int ax2 = (free_axis + 2) % 3;
        const float aa = d_qem_get(q, free_axis, free_axis);
        if (fabsf(aa) < 1e-12f) continue;
        for (int s1 = 0; s1 < 2; ++s1) {
            for (int s2 = 0; s2 < 2; ++s2) {
                const float v1 = s1 == 0 ? min_corner[ax1] : max_corner[ax1];
                const float v2 = s2 == 0 ? min_corner[ax2] : max_corner[ax2];
                const float x = -(d_qem_get(q, free_axis, ax1) * v1
                                + d_qem_get(q, free_axis, ax2) * v2
                                + d_qem_get(q, free_axis, 3)) / aa;
                if (x < min_corner[free_axis] || x > max_corner[free_axis]) continue;
                float3 p;
                d_axis(p, free_axis) = x;
                d_axis(p, ax1) = v1;
                d_axis(p, ax2) = v2;
                d_consider_qem_point(q, p, best, best_p);
            }
        }
    }
    for (int sx = 0; sx < 2; ++sx) {
        for (int sy = 0; sy < 2; ++sy) {
            for (int sz = 0; sz < 2; ++sz) {
                const float3 p = make_float3(
                    sx ? min_corner[0] : max_corner[0],
                    sy ? min_corner[1] : max_corner[1],
                    sz ? min_corner[2] : max_corner[2]);
                d_consider_qem_point(q, p, best, best_p);
            }
        }
    }
    return best_p;
}

__device__ __forceinline__ bool d_aabb_overlap(
    const float3& a_min,
    const float3& a_max,
    const float3& b_min,
    const float3& b_max,
    float eps
) {
    return !(a_min.x > b_max.x + eps || a_max.x < b_min.x - eps
          || a_min.y > b_max.y + eps || a_max.y < b_min.y - eps
          || a_min.z > b_max.z + eps || a_max.z < b_min.z - eps);
}

__device__ __forceinline__ bool d_segment_box_overlap(
    const float3& p0,
    const float3& p1,
    const float3& box_min,
    const float3& box_max,
    float eps
) {
    const float3 dir = d_sub3(p1, p0);
    float t_min = 0.0f;
    float t_max = 1.0f;
    for (int axis = 0; axis < 3; ++axis) {
        const float p = d_axis(p0, axis);
        const float d = d_axis(dir, axis);
        const float lo = d_axis(box_min, axis) - eps;
        const float hi = d_axis(box_max, axis) + eps;
        if (fabsf(d) <= 1e-30f) {
            if (p < lo || p > hi) return false;
        } else {
            float t0 = (lo - p) / d;
            float t1 = (hi - p) / d;
            if (t0 > t1) {
                const float tmp = t0;
                t0 = t1;
                t1 = tmp;
            }
            t_min = fmaxf(t_min, t0);
            t_max = fminf(t_max, t1);
            if (t_min > t_max) return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool d_ss_projected_edge_overlap(
    float edge_u,
    float edge_v,
    float vert_u,
    float vert_v,
    float box_min_u,
    float box_min_v,
    float box_size_u,
    float box_size_v,
    int winding_sign
) {
    const float normal_u = -float(winding_sign) * edge_v;
    const float normal_v =  float(winding_sign) * edge_u;
    const float support = (normal_u > 0.0f ? normal_u * box_size_u : 0.0f)
                        + (normal_v > 0.0f ? normal_v * box_size_v : 0.0f);
    return normal_u * (box_min_u - vert_u) + normal_v * (box_min_v - vert_v) + support >= 0.0f;
}

__device__ __forceinline__ bool d_triangle_voxel_overlap_reference_fast(
    const float3& p,
    const float3& voxel_size,
    const float3& v0,
    const float3& v1,
    const float3& v2
) {
    const float3 e0 = d_sub3(v1, v0);
    const float3 e1 = d_sub3(v2, v1);
    const float3 e2 = d_sub3(v0, v2);
    const float3 n = d_cross3(e0, e1);
    if (!(d_dot3(n, n) > 1e-40f)) return false;

    const float3 corner = make_float3(
        n.x > 0.0f ? voxel_size.x : 0.0f,
        n.y > 0.0f ? voxel_size.y : 0.0f,
        n.z > 0.0f ? voxel_size.z : 0.0f);
    const float d1 = d_dot3(n, d_sub3(corner, v0));
    const float d2 = d_dot3(n, d_sub3(d_sub3(voxel_size, corner), v0));
    const float n_dot_p = d_dot3(n, p);
    const float s1 = n_dot_p + d1;
    const float s2 = n_dot_p + d2;
    if ((s1 > 0.0f && s2 > 0.0f) || (s1 < 0.0f && s2 < 0.0f)) return false;

    const int mul_xy = (n.z < 0.0f) ? -1 : 1;
    if (!d_ss_projected_edge_overlap(e0.x, e0.y, v0.x, v0.y, p.x, p.y, voxel_size.x, voxel_size.y, mul_xy)) return false;
    if (!d_ss_projected_edge_overlap(e1.x, e1.y, v1.x, v1.y, p.x, p.y, voxel_size.x, voxel_size.y, mul_xy)) return false;
    if (!d_ss_projected_edge_overlap(e2.x, e2.y, v2.x, v2.y, p.x, p.y, voxel_size.x, voxel_size.y, mul_xy)) return false;

    const int mul_yz = (n.x < 0.0f) ? -1 : 1;
    if (!d_ss_projected_edge_overlap(e0.y, e0.z, v0.y, v0.z, p.y, p.z, voxel_size.y, voxel_size.z, mul_yz)) return false;
    if (!d_ss_projected_edge_overlap(e1.y, e1.z, v1.y, v1.z, p.y, p.z, voxel_size.y, voxel_size.z, mul_yz)) return false;
    if (!d_ss_projected_edge_overlap(e2.y, e2.z, v2.y, v2.z, p.y, p.z, voxel_size.y, voxel_size.z, mul_yz)) return false;

    const int mul_zx = (n.y < 0.0f) ? -1 : 1;
    if (!d_ss_projected_edge_overlap(e0.z, e0.x, v0.z, v0.x, p.z, p.x, voxel_size.z, voxel_size.x, mul_zx)) return false;
    if (!d_ss_projected_edge_overlap(e1.z, e1.x, v1.z, v1.x, p.z, p.x, voxel_size.z, voxel_size.x, mul_zx)) return false;
    if (!d_ss_projected_edge_overlap(e2.z, e2.x, v2.z, v2.x, p.z, p.x, voxel_size.z, voxel_size.x, mul_zx)) return false;
    return true;
}

__device__ __forceinline__ bool d_edge_is_interior_for_grid(
    const int3& coord,
    int axis,
    int off0,
    int off1,
    const int3& grid_min,
    const int3& grid_max
) {
    const int ax0 = (axis + 1) % 3;
    const int ax1 = (axis + 2) % 3;
    const int g0 = d_axis(coord, ax0) + off0;
    const int g1 = d_axis(coord, ax1) + off1;
    return g0 > d_axis(grid_min, ax0) && g0 < d_axis(grid_max, ax0)
        && g1 > d_axis(grid_min, ax1) && g1 < d_axis(grid_max, ax1);
}

__device__ __forceinline__ double d_lerp_scalar(double a, double b, double t, double val_a, double val_b) {
    if (a == b) return val_a;
    const double alpha = (t - a) / (b - a);
    return (1.0 - alpha) * val_a + alpha * val_b;
}

__device__ __forceinline__ int d_centered_grid_index(double local_value, int coord_axis, float voxel_axis) {
    return int(local_value / double(voxel_axis) + double(coord_axis) + 0.5);
}

__device__ __forceinline__ bool d_coord_in_reference_face_bbox_centered(
    const int3& coord,
    const float3& voxel_size,
    const int3& grid_min,
    const int3& grid_max,
    const float3& v0,
    const float3& v1,
    const float3& v2
) {
    int3 bb_min;
    int3 bb_max;
    for (int axis = 0; axis < 3; ++axis) {
        const float mn = fminf(d_axis(v0, axis), fminf(d_axis(v1, axis), d_axis(v2, axis)));
        const float mx = fmaxf(d_axis(v0, axis), fmaxf(d_axis(v1, axis), d_axis(v2, axis)));
        d_axis(bb_min, axis) = max(d_centered_grid_index(double(mn), d_axis(coord, axis), d_axis(voxel_size, axis)), d_axis(grid_min, axis));
        d_axis(bb_max, axis) = min(int(double(mx) / double(d_axis(voxel_size, axis)) + double(d_axis(coord, axis)) + 1.5), d_axis(grid_max, axis));
    }
    return coord.x >= bb_min.x && coord.x < bb_max.x
        && coord.y >= bb_min.y && coord.y < bb_max.y
        && coord.z >= bb_min.z && coord.z < bb_max.z;
}

struct DeviceCenteredScanline {
    int axis;
    int ax0;
    int ax1;
    int start;
    int mid;
    int end;
    double tx[3];
    double ty[3];
    double tz[3];
};

__device__ __forceinline__ DeviceCenteredScanline d_prepare_centered_scanline(
    const int3& coord,
    int axis,
    const float3& voxel_size,
    const int3& grid_min,
    const int3& grid_max,
    const float3& v0,
    const float3& v1,
    const float3& v2
) {
    DeviceCenteredScanline s;
    s.axis = axis;
    s.ax0 = (axis + 1) % 3;
    s.ax1 = (axis + 2) % 3;
    s.tx[0] = d_axis(v0, s.ax0); s.tx[1] = d_axis(v1, s.ax0); s.tx[2] = d_axis(v2, s.ax0);
    s.ty[0] = d_axis(v0, s.ax1); s.ty[1] = d_axis(v1, s.ax1); s.ty[2] = d_axis(v2, s.ax1);
    s.tz[0] = d_axis(v0, axis);  s.tz[1] = d_axis(v1, axis);  s.tz[2] = d_axis(v2, axis);
    for (int i = 0; i < 2; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (s.ty[i] > s.ty[j]) {
                const double sx = s.tx[i]; s.tx[i] = s.tx[j]; s.tx[j] = sx;
                const double sy = s.ty[i]; s.ty[i] = s.ty[j]; s.ty[j] = sy;
                const double sz = s.tz[i]; s.tz[i] = s.tz[j]; s.tz[j] = sz;
            }
        }
    }
    s.start = min(max(d_centered_grid_index(s.ty[0], d_axis(coord, s.ax1), d_axis(voxel_size, s.ax1)), d_axis(grid_min, s.ax1)), d_axis(grid_max, s.ax1) - 1);
    s.mid = min(max(d_centered_grid_index(s.ty[1], d_axis(coord, s.ax1), d_axis(voxel_size, s.ax1)), d_axis(grid_min, s.ax1)), d_axis(grid_max, s.ax1) - 1);
    s.end = min(max(d_centered_grid_index(s.ty[2], d_axis(coord, s.ax1), d_axis(voxel_size, s.ax1)), d_axis(grid_min, s.ax1)), d_axis(grid_max, s.ax1) - 1);
    return s;
}

__device__ __forceinline__ int d_scanline_half_edge_hits2_centered(
    int row_start,
    int row_end,
    int ia,
    int ib,
    int ic,
    int target_y,
    int target_z,
    int target_x0,
    int target_x1,
    int valid_mask,
    const DeviceCenteredScanline& s,
    const int3& coord,
    const float3& voxel_size,
    const int3& grid_min,
    const int3& grid_max,
    float3& hit0,
    float3& hit1
) {
    if (valid_mask == 0 || target_y < row_start || target_y >= row_end) return 0;
    const double y = (double(target_y) + 1.0 - (double(d_axis(coord, s.ax1)) + 0.5)) * double(d_axis(voxel_size, s.ax1));
    double p3x = d_lerp_scalar(s.ty[ia], s.ty[ib], y, s.tx[ia], s.tx[ib]);
    double p3z = d_lerp_scalar(s.ty[ia], s.ty[ib], y, s.tz[ia], s.tz[ib]);
    double p4x = d_lerp_scalar(s.ty[ia], s.ty[ic], y, s.tx[ia], s.tx[ic]);
    double p4z = d_lerp_scalar(s.ty[ia], s.ty[ic], y, s.tz[ia], s.tz[ic]);
    if (p3x > p4x) {
        const double tmp_x = p3x;
        const double tmp_z = p3z;
        p3x = p4x;
        p3z = p4z;
        p4x = tmp_x;
        p4z = tmp_z;
    }
    const int line_start = min(max(d_centered_grid_index(p3x, d_axis(coord, s.ax0), d_axis(voxel_size, s.ax0)), d_axis(grid_min, s.ax0)), d_axis(grid_max, s.ax0) - 1);
    const int line_end = min(max(d_centered_grid_index(p4x, d_axis(coord, s.ax0), d_axis(voxel_size, s.ax0)), d_axis(grid_min, s.ax0)), d_axis(grid_max, s.ax0) - 1);

    int out_mask = 0;
    if ((valid_mask & 1) && target_x0 >= line_start && target_x0 < line_end) {
        const double x = (double(target_x0) + 1.0 - (double(d_axis(coord, s.ax0)) + 0.5)) * double(d_axis(voxel_size, s.ax0));
        const double z = d_lerp_scalar(p3x, p4x, x, p3z, p4z);
        const int z_idx = d_centered_grid_index(z, d_axis(coord, s.axis), d_axis(voxel_size, s.axis));
        if (z_idx == target_z && z_idx >= d_axis(grid_min, s.axis) && z_idx < d_axis(grid_max, s.axis)) {
            d_axis(hit0, s.ax0) = static_cast<float>(x);
            d_axis(hit0, s.ax1) = static_cast<float>(y);
            d_axis(hit0, s.axis) = static_cast<float>(z);
            out_mask |= 1;
        }
    }
    if ((valid_mask & 2) && target_x1 >= line_start && target_x1 < line_end) {
        const double x = (double(target_x1) + 1.0 - (double(d_axis(coord, s.ax0)) + 0.5)) * double(d_axis(voxel_size, s.ax0));
        const double z = d_lerp_scalar(p3x, p4x, x, p3z, p4z);
        const int z_idx = d_centered_grid_index(z, d_axis(coord, s.axis), d_axis(voxel_size, s.axis));
        if (z_idx == target_z && z_idx >= d_axis(grid_min, s.axis) && z_idx < d_axis(grid_max, s.axis)) {
            d_axis(hit1, s.ax0) = static_cast<float>(x);
            d_axis(hit1, s.ax1) = static_cast<float>(y);
            d_axis(hit1, s.axis) = static_cast<float>(z);
            out_mask |= 2;
        }
    }
    return out_mask;
}

__device__ __forceinline__ int d_reference_scanline_edge_hits4_prepared(
    const DeviceCenteredScanline& s,
    const int3& coord,
    const float3& voxel_size,
    const int3& grid_min,
    const int3& grid_max,
    float3 hits[4]
) {
    int hit_mask = 0;
    const int target_z = d_axis(coord, s.axis);
    const int target_x0 = d_axis(coord, s.ax0) - 1;
    const int target_x1 = d_axis(coord, s.ax0);
    for (int off1 = 0; off1 < 2; ++off1) {
        const int target_y = d_axis(coord, s.ax1) + off1 - 1;
        int valid_mask = 0;
        if (d_edge_is_interior_for_grid(coord, s.axis, 0, off1, grid_min, grid_max)) valid_mask |= 1;
        if (d_edge_is_interior_for_grid(coord, s.axis, 1, off1, grid_min, grid_max)) valid_mask |= 2;
        float3 hit0;
        float3 hit1;
        int row_mask = d_scanline_half_edge_hits2_centered(
            s.start, s.mid, 0, 1, 2, target_y, target_z, target_x0, target_x1,
            valid_mask, s, coord, voxel_size, grid_min, grid_max, hit0, hit1);
        const int remaining_mask = valid_mask & (~row_mask);
        if (remaining_mask != 0) {
            row_mask |= d_scanline_half_edge_hits2_centered(
                s.mid, s.end, 2, 1, 0, target_y, target_z, target_x0, target_x1,
                remaining_mask, s, coord, voxel_size, grid_min, grid_max, hit0, hit1);
        }
        if (row_mask & 1) {
            hits[2 * off1 + 0] = hit0;
            hit_mask |= 1 << (2 * off1 + 0);
        }
        if (row_mask & 2) {
            hits[2 * off1 + 1] = hit1;
            hit_mask |= 1 << (2 * off1 + 1);
        }
    }
    return hit_mask;
}

__device__ __forceinline__ double d_orient2d(double ax, double ay, double bx, double by, double cx, double cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

__device__ __forceinline__ int d_reference_bary_edge_hits4_prepared(
    const DeviceCenteredScanline& s,
    const int3& coord,
    const float3& voxel_size,
    const int3& grid_min,
    const int3& grid_max,
    float3 hits[4]
) {
    const double x0 = s.tx[0], y0 = s.ty[0], z0 = s.tz[0];
    const double x1 = s.tx[1], y1 = s.ty[1], z1 = s.tz[1];
    const double x2 = s.tx[2], y2 = s.ty[2], z2 = s.tz[2];
    double area = d_orient2d(x0, y0, x1, y1, x2, y2);
    const double abs_area = fabs(area);
    if (!(abs_area > 1e-24)) {
        return d_reference_scanline_edge_hits4_prepared(s, coord, voxel_size, grid_min, grid_max, hits);
    }
    const double orient_sign = area >= 0.0 ? 1.0 : -1.0;
    area *= orient_sign;
    const double eps = fmax(1e-14, area * 1e-9);

    int hit_mask = 0;
    for (int off1 = 0; off1 < 2; ++off1) {
        const int target_y = d_axis(coord, s.ax1) + off1 - 1;
        if (target_y < d_axis(grid_min, s.ax1) || target_y >= d_axis(grid_max, s.ax1)) continue;
        const double py = (double(target_y) + 1.0 - (double(d_axis(coord, s.ax1)) + 0.5)) * double(d_axis(voxel_size, s.ax1));
        for (int off0 = 0; off0 < 2; ++off0) {
            if (!d_edge_is_interior_for_grid(coord, s.axis, off0, off1, grid_min, grid_max)) continue;
            const int target_x = d_axis(coord, s.ax0) + off0 - 1;
            if (target_x < d_axis(grid_min, s.ax0) || target_x >= d_axis(grid_max, s.ax0)) continue;
            const double px = (double(target_x) + 1.0 - (double(d_axis(coord, s.ax0)) + 0.5)) * double(d_axis(voxel_size, s.ax0));

            double w0 = d_orient2d(x1, y1, x2, y2, px, py) * orient_sign;
            double w1 = d_orient2d(x2, y2, x0, y0, px, py) * orient_sign;
            double w2 = d_orient2d(x0, y0, x1, y1, px, py) * orient_sign;
            if (fabs(w0) <= eps || fabs(w1) <= eps || fabs(w2) <= eps) {
                float3 fallback_hits[4];
                const int fallback_mask = d_reference_scanline_edge_hits4_prepared(s, coord, voxel_size, grid_min, grid_max, fallback_hits);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (fallback_mask & (1 << i)) hits[i] = fallback_hits[i];
                }
                return fallback_mask;
            }
            if (w0 < 0.0 || w1 < 0.0 || w2 < 0.0) continue;

            const double inv_area = 1.0 / area;
            const double pz = (w0 * z0 + w1 * z1 + w2 * z2) * inv_area;
            const int z_idx = d_centered_grid_index(pz, d_axis(coord, s.axis), d_axis(voxel_size, s.axis));
            const int target_z = d_axis(coord, s.axis);
            if (z_idx != target_z || z_idx < d_axis(grid_min, s.axis) || z_idx >= d_axis(grid_max, s.axis)) continue;

            const int hit_id = 2 * off1 + off0;
            d_axis(hits[hit_id], s.ax0) = static_cast<float>(px);
            d_axis(hits[hit_id], s.ax1) = static_cast<float>(py);
            d_axis(hits[hit_id], s.axis) = static_cast<float>(pz);
            hit_mask |= 1 << hit_id;
        }
    }
    return hit_mask;
}

template <int STACK_SIZE>
__global__ void flexible_dual_grid_candidate_count_kernel(
    const int3* __restrict__ target_coords,
    int num_target_voxels,
    int3 grid_min,
    int3 grid_max,
    float3 voxel_size,
    float3 grid_origin,
    const BvhNode* __restrict__ nodes,
    const float3* __restrict__ prim_tri_verts,
    float query_eps,
    int* __restrict__ candidate_counts
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_target_voxels) return;

    const int3 coord = target_coords[tid];
    if (coord.x < grid_min.x || coord.x >= grid_max.x
     || coord.y < grid_min.y || coord.y >= grid_max.y
     || coord.z < grid_min.z || coord.z >= grid_max.z) {
        candidate_counts[tid] = 0;
        return;
    }

    const float3 box_min = make_float3(
        grid_origin.x + coord.x * voxel_size.x,
        grid_origin.y + coord.y * voxel_size.y,
        grid_origin.z + coord.z * voxel_size.z);
    const float3 box_max = make_float3(
        grid_origin.x + (coord.x + 1) * voxel_size.x,
        grid_origin.y + (coord.y + 1) * voxel_size.y,
        grid_origin.z + (coord.z + 1) * voxel_size.z);
    const float3 box_center_grid = make_float3(
        (coord.x + 0.5f) * voxel_size.x,
        (coord.y + 0.5f) * voxel_size.y,
        (coord.z + 0.5f) * voxel_size.z);
    const float linf_band = 0.5f * fmaxf(voxel_size.x, fmaxf(voxel_size.y, voxel_size.z));

    int count = 0;
    int stack[STACK_SIZE];
    int stack_size = 0;
    if (d_aabb_overlap(nodes[0].bb_min, nodes[0].bb_max, box_min, box_max, query_eps)) {
        stack[stack_size++] = 0;
    }
    while (stack_size > 0) {
        const int node_idx = stack[--stack_size];
        const BvhNode node = nodes[node_idx];
        if (node.is_leaf != 0) {
            for (int i = 0; i < node.count; ++i) {
                const int prim_idx = node.start + i;
                const float3 a = prim_tri_verts[3 * prim_idx + 0];
                const float3 b = prim_tri_verts[3 * prim_idx + 1];
                const float3 c = prim_tri_verts[3 * prim_idx + 2];
                const float3 al = d_sub3(a, grid_origin);
                const float3 bl = d_sub3(b, grid_origin);
                const float3 cl = d_sub3(c, grid_origin);
                if (d_triangle_linf_cube_overlap(box_center_grid, linf_band, al, bl, cl)) ++count;
            }
        } else {
            for (int i = 0; i < node.count; ++i) {
                const int child = node.start + i;
                if (d_aabb_overlap(nodes[child].bb_min, nodes[child].bb_max, box_min, box_max, query_eps)) {
                    if (stack_size < STACK_SIZE) stack[stack_size++] = child;
                }
            }
        }
    }
    candidate_counts[tid] = count;
}

__global__ void flexible_dual_grid_precompute_plane_kernel(
    const float3* __restrict__ prim_tri_verts,
    int num_prims,
    float3 grid_origin,
    float4* __restrict__ prim_planes
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_prims) return;
    const float3 aw = prim_tri_verts[3 * tid + 0];
    const float3 bw = prim_tri_verts[3 * tid + 1];
    const float3 cw = prim_tri_verts[3 * tid + 2];
    const float3 a = d_sub3(aw, grid_origin);
    const float3 b = d_sub3(bw, grid_origin);
    const float3 c = d_sub3(cw, grid_origin);
    const float3 e0 = d_sub3(b, a);
    const float3 e1 = d_sub3(c, b);
    const float3 n_raw = d_cross3(e0, e1);
    const float len = d_norm3(n_raw);
    if (!(len > 1e-20f)) {
        prim_planes[tid] = make_float4(0.0f, 0.0f, 0.0f, INFINITY);
        return;
    }
    const float3 n = d_mul3(n_raw, 1.0f / len);
    const float d_grid = -d_dot3(n, a);
    prim_planes[tid] = make_float4(n.x, n.y, n.z, d_grid);
}

template <int STACK_SIZE>
__global__ void flexible_dual_grid_candidate_fill_kernel(
    const int3* __restrict__ target_coords,
    int num_target_voxels,
    int3 grid_min,
    int3 grid_max,
    float3 voxel_size,
    float3 grid_origin,
    const BvhNode* __restrict__ nodes,
    const float3* __restrict__ prim_tri_verts,
    float query_eps,
    const int* __restrict__ candidate_offsets,
    int* __restrict__ candidate_prim_ids,
    int* __restrict__ candidate_voxel_ids
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_target_voxels) return;

    const int3 coord = target_coords[tid];
    if (coord.x < grid_min.x || coord.x >= grid_max.x
     || coord.y < grid_min.y || coord.y >= grid_max.y
     || coord.z < grid_min.z || coord.z >= grid_max.z) return;

    const float3 box_min = make_float3(
        grid_origin.x + coord.x * voxel_size.x,
        grid_origin.y + coord.y * voxel_size.y,
        grid_origin.z + coord.z * voxel_size.z);
    const float3 box_max = make_float3(
        grid_origin.x + (coord.x + 1) * voxel_size.x,
        grid_origin.y + (coord.y + 1) * voxel_size.y,
        grid_origin.z + (coord.z + 1) * voxel_size.z);
    const float3 box_center_grid = make_float3(
        (coord.x + 0.5f) * voxel_size.x,
        (coord.y + 0.5f) * voxel_size.y,
        (coord.z + 0.5f) * voxel_size.z);
    const float linf_band = 0.5f * fmaxf(voxel_size.x, fmaxf(voxel_size.y, voxel_size.z));

    int out = candidate_offsets[tid];
    int stack[STACK_SIZE];
    int stack_size = 0;
    if (d_aabb_overlap(nodes[0].bb_min, nodes[0].bb_max, box_min, box_max, query_eps)) {
        stack[stack_size++] = 0;
    }
    while (stack_size > 0) {
        const int node_idx = stack[--stack_size];
        const BvhNode node = nodes[node_idx];
        if (node.is_leaf != 0) {
            for (int i = 0; i < node.count; ++i) {
                const int prim_idx = node.start + i;
                const float3 a = prim_tri_verts[3 * prim_idx + 0];
                const float3 b = prim_tri_verts[3 * prim_idx + 1];
                const float3 c = prim_tri_verts[3 * prim_idx + 2];
                const float3 al = d_sub3(a, grid_origin);
                const float3 bl = d_sub3(b, grid_origin);
                const float3 cl = d_sub3(c, grid_origin);
                if (d_triangle_linf_cube_overlap(box_center_grid, linf_band, al, bl, cl)) {
                    if (candidate_voxel_ids != nullptr) candidate_voxel_ids[out] = tid;
                    candidate_prim_ids[out++] = prim_idx;
                }
            }
        } else {
            for (int i = 0; i < node.count; ++i) {
                const int child = node.start + i;
                if (d_aabb_overlap(nodes[child].bb_min, nodes[child].bb_max, box_min, box_max, query_eps)) {
                    if (stack_size < STACK_SIZE) stack[stack_size++] = child;
                }
            }
        }
    }
}

__global__ void flexible_dual_grid_csr_pair_accumulate_kernel(
    const int3* __restrict__ target_coords,
    int num_candidates,
    int3 grid_min,
    int3 grid_max,
    float3 voxel_size,
    float3 grid_origin,
    const int* __restrict__ candidate_prim_ids,
    const int* __restrict__ candidate_voxel_ids,
    const int* __restrict__ prim_face_ids,
    const float3* __restrict__ prim_tri_verts,
    const float4* __restrict__ prim_planes,
    const int3* __restrict__ face2edge,
    const int* __restrict__ edge2face_cnt,
    float face_weight,
    float boundary_weight,
    float query_eps,
    float* __restrict__ q_accum,
    float3* __restrict__ mean_accum,
    float* __restrict__ count_accum,
    int* __restrict__ flag_accum
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_candidates) return;

    const int voxel_id = candidate_voxel_ids[tid];
    const int prim_idx = candidate_prim_ids[tid];
    const int3 coord = target_coords[voxel_id];
    const float3 box_center_grid = make_float3(
        (coord.x + 0.5f) * voxel_size.x,
        (coord.y + 0.5f) * voxel_size.y,
        (coord.z + 0.5f) * voxel_size.z);
    const float3 box_center_world = d_add3(grid_origin, box_center_grid);
    const float3 box_min_center = make_float3(-0.5f * voxel_size.x, -0.5f * voxel_size.y, -0.5f * voxel_size.z);
    const float3 box_max_center = make_float3( 0.5f * voxel_size.x,  0.5f * voxel_size.y,  0.5f * voxel_size.z);

    const float3 aw = prim_tri_verts[3 * prim_idx + 0];
    const float3 bw = prim_tri_verts[3 * prim_idx + 1];
    const float3 cw = prim_tri_verts[3 * prim_idx + 2];
    const int face_id = prim_face_ids[prim_idx];

    const float3 a = d_sub3(aw, box_center_world);
    const float3 b = d_sub3(bw, box_center_world);
    const float3 c = d_sub3(cw, box_center_world);

    DeviceFdgQem tri_q;
    if (!d_plane_qem_from_grid_plane(prim_planes[prim_idx], box_center_grid, tri_q)) return;

    DeviceFdgQem q_local;
    d_qem_zero(q_local);
    float3 mean_local = make_float3(0.0f, 0.0f, 0.0f);
    float count_local = 0.0f;
    bool flag_x = false;
    bool flag_y = false;
    bool flag_z = false;

    if (face_weight > 0.0f
        && d_coord_in_reference_face_bbox_centered(coord, voxel_size, grid_min, grid_max, a, b, c)
        && d_triangle_voxel_overlap_reference_fast(box_min_center, voxel_size, a, b, c)) {
        d_qem_add(q_local, tri_q);
    }

    for (int axis = 0; axis < 3; ++axis) {
        const DeviceCenteredScanline scanline = d_prepare_centered_scanline(
            coord, axis, voxel_size, grid_min, grid_max, a, b, c);
        float3 hits[4];
        const int hit_mask = d_reference_bary_edge_hits4_prepared(
            scanline, coord, voxel_size, grid_min, grid_max, hits);
        for (int hit_id = 0; hit_id < 4; ++hit_id) {
            if ((hit_mask & (1 << hit_id)) == 0) continue;
            d_qem_add(q_local, tri_q);
            mean_local = d_add3(mean_local, hits[hit_id]);
            count_local += 1.0f;
            if (hit_id == 3) {
                if (axis == 0) flag_x = true;
                if (axis == 1) flag_y = true;
                if (axis == 2) flag_z = true;
            }
        }
    }

    if (boundary_weight > 0.0f) {
        const float3 edge_v0[3] = {a, b, c};
        const float3 edge_v1[3] = {b, c, a};
        const int3 face_edges = face2edge[face_id];
        const int edge_ids[3] = {face_edges.x, face_edges.y, face_edges.z};
        for (int local_edge = 0; local_edge < 3; ++local_edge) {
            const int edge_id = edge_ids[local_edge];
            if (edge_id < 0 || edge2face_cnt[edge_id] != 1) continue;
            if (!d_segment_box_overlap(edge_v0[local_edge], edge_v1[local_edge], box_min_center, box_max_center, query_eps)) continue;
            const float3 edge_dir = d_sub3(edge_v1[local_edge], edge_v0[local_edge]);
            const float edge_len = d_norm3(edge_dir);
            if (edge_len < 1e-6f) continue;
            d_qem_add_boundary(q_local, edge_v0[local_edge], d_mul3(edge_dir, 1.0f / edge_len), boundary_weight);
        }
    }

    float* q_dst = q_accum + 10 * voxel_id;
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        if (q_local.e[i] != 0.0f) atomicAdd(q_dst + i, q_local.e[i]);
    }
    if (count_local > 0.0f) {
        atomicAdd(&mean_accum[voxel_id].x, mean_local.x);
        atomicAdd(&mean_accum[voxel_id].y, mean_local.y);
        atomicAdd(&mean_accum[voxel_id].z, mean_local.z);
        atomicAdd(count_accum + voxel_id, count_local);
    }
    if (flag_x) flag_accum[3 * voxel_id + 0] = 1;
    if (flag_y) flag_accum[3 * voxel_id + 1] = 1;
    if (flag_z) flag_accum[3 * voxel_id + 2] = 1;
}

__global__ void flexible_dual_grid_csr_solve_kernel(
    const int3* __restrict__ target_coords,
    int num_target_voxels,
    float3 voxel_size,
    float regularization_weight,
    const float* __restrict__ q_accum,
    const float3* __restrict__ mean_accum,
    const float* __restrict__ count_accum,
    const int* __restrict__ flag_accum,
    int3* __restrict__ out_coords,
    float3* __restrict__ out_vertices,
    bool* __restrict__ out_intersected
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_target_voxels) return;

    const int3 coord = target_coords[tid];
    const float3 box_center_grid = make_float3(
        (coord.x + 0.5f) * voxel_size.x,
        (coord.y + 0.5f) * voxel_size.y,
        (coord.z + 0.5f) * voxel_size.z);
    const float3 box_min_center = make_float3(-0.5f * voxel_size.x, -0.5f * voxel_size.y, -0.5f * voxel_size.z);
    const float3 box_max_center = make_float3( 0.5f * voxel_size.x,  0.5f * voxel_size.y,  0.5f * voxel_size.z);

    DeviceFdgQem q;
    #pragma unroll
    for (int i = 0; i < 10; ++i) q.e[i] = q_accum[10 * tid + i];
    const float count = count_accum[tid];
    if (regularization_weight > 0.0f && count > 0.0f) {
        const float inv_count = 1.0f / count;
        const float3 p_mean = d_mul3(mean_accum[tid], inv_count);
        d_qem_add_regularization(q, p_mean, regularization_weight * count);
    }

    out_coords[tid] = coord;
    out_vertices[tid] = count > 0.0f
        ? d_add3(box_center_grid, d_solve_constrained_qem(q, box_min_center, box_max_center))
        : box_center_grid;
    out_intersected[3 * tid + 0] = flag_accum[3 * tid + 0] != 0;
    out_intersected[3 * tid + 1] = flag_accum[3 * tid + 1] != 0;
    out_intersected[3 * tid + 2] = flag_accum[3 * tid + 2] != 0;
}

static int fdg_round_stack_size(int required) {
    if (required <= 16) return 16;
    if (required <= 32) return 32;
    if (required <= 64) return 64;
    if (required <= 128) return 128;
    return 256;
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
CuMesh::flexible_dual_grid_cpu(
    const torch::Tensor& voxel_size,
    const torch::Tensor& grid_range,
    float face_weight,
    float boundary_weight,
    float regularization_weight,
    bool timing
) {
    CUMESH_REQUIRE_CPU();
    TORCH_CHECK(voxel_size.device().is_cpu(), "flexible_dual_grid_cpu voxel_size must be a CPU tensor");
    TORCH_CHECK(grid_range.device().is_cpu(), "flexible_dual_grid_cpu grid_range must be a CPU tensor");
    TORCH_CHECK(voxel_size.dtype() == torch::kFloat32, "flexible_dual_grid_cpu voxel_size must be float32");
    TORCH_CHECK(grid_range.dtype() == torch::kInt32, "flexible_dual_grid_cpu grid_range must be int32");
    TORCH_CHECK(voxel_size.dim() == 1 && voxel_size.size(0) == 3,
                "flexible_dual_grid_cpu voxel_size must have shape [3]");
    TORCH_CHECK((grid_range.dim() == 2 && grid_range.size(0) == 2 && grid_range.size(1) == 3)
             || (grid_range.dim() == 1 && grid_range.size(0) == 6),
                "flexible_dual_grid_cpu grid_range must have shape [2, 3] or [6]");
    TORCH_CHECK(face_weight >= 0.0f, "flexible_dual_grid_cpu face_weight must be non-negative");
    TORCH_CHECK(boundary_weight >= 0.0f, "flexible_dual_grid_cpu boundary_weight must be non-negative");
    TORCH_CHECK(regularization_weight >= 0.0f, "flexible_dual_grid_cpu regularization_weight must be non-negative");

    const torch::Tensor vs_t = voxel_size.contiguous();
    const torch::Tensor gr_t = grid_range.contiguous().view({6});
    const float* vs_ptr = vs_t.data_ptr<float>();
    const int* gr_ptr = gr_t.data_ptr<int>();
    const float3 vs = make_float3(vs_ptr[0], vs_ptr[1], vs_ptr[2]);
    TORCH_CHECK(vs.x > 0.0f && vs.y > 0.0f && vs.z > 0.0f,
                "flexible_dual_grid_cpu voxel sizes must be positive");
    const int3 grid_min = make_int3(gr_ptr[0], gr_ptr[1], gr_ptr[2]);
    const int3 grid_max = make_int3(gr_ptr[3], gr_ptr[4], gr_ptr[5]);
    TORCH_CHECK(grid_max.x > grid_min.x && grid_max.y > grid_min.y && grid_max.z > grid_min.z,
                "flexible_dual_grid_cpu grid_range max must be greater than min on every axis");

    const int F = static_cast<int>(this->faces.size);
    const float3* vertices_ptr = this->vertices.ptr;
    const int3* faces_ptr = this->faces.ptr;
    const auto edge_count = build_edge_counts(faces_ptr, F);

    using Clock = std::chrono::high_resolution_clock;
    const auto t0 = Clock::now();

    std::unordered_map<FdgCoord, size_t, FdgCoordHash, FdgCoordEq> hash_table;
    std::vector<int3> voxels;
    std::vector<float3> means;
    std::vector<float> cnt;
    std::vector<FdgBool3> intersected;
    std::vector<FdgQem> qefs;

    const int64_t grid_voxels = int64_t(grid_max.x - grid_min.x)
                              * int64_t(grid_max.y - grid_min.y)
                              * int64_t(grid_max.z - grid_min.z);
    const size_t reserve_hint = static_cast<size_t>(std::min<int64_t>(grid_voxels, int64_t(F) * 8 + 1024));
    hash_table.reserve(reserve_hint);
    voxels.reserve(reserve_hint);
    means.reserve(reserve_hint);
    cnt.reserve(reserve_hint);
    intersected.reserve(reserve_hint);
    qefs.reserve(reserve_hint);

    reference_intersect_qef(
        vertices_ptr, faces_ptr, F, vs, grid_min, grid_max,
        hash_table, voxels, means, cnt, intersected, qefs);

    const auto t_after_intersections = Clock::now();
    if (timing) {
        const double sec = std::chrono::duration<double>(t_after_intersections - t0).count();
        std::cout << "FDG intersect QEM took " << sec << " seconds." << std::endl;
    }

    if (face_weight > 0.0f) {
        reference_face_qef(vertices_ptr, faces_ptr, F, vs, grid_min, grid_max, hash_table, qefs);
    }

    const auto t_after_face = Clock::now();
    if (timing && face_weight > 0.0f) {
        const double sec = std::chrono::duration<double>(t_after_face - t_after_intersections).count();
        std::cout << "FDG face QEM took " << sec << " seconds." << std::endl;
    }

    if (boundary_weight > 0.0f) {
        reference_boundary_qef(
            vertices_ptr, faces_ptr, F, vs, grid_min, grid_max,
            boundary_weight, edge_count, hash_table, qefs);
    }

    const auto t_after_boundary = Clock::now();
    if (timing && boundary_weight > 0.0f) {
        const double sec = std::chrono::duration<double>(t_after_boundary - t_after_face).count();
        std::cout << "FDG boundary QEM took " << sec << " seconds." << std::endl;
    }

    std::vector<float3> dual_vertices(voxels.size());
    for (size_t i = 0; i < voxels.size(); ++i) {
        FdgQem q = qefs[i];
        if (regularization_weight > 0.0f) {
            const float inv_count = 1.0f / cnt[i];
            const float3 p = mul3h(means[i], inv_count);
            add_regularization(q, p, regularization_weight * cnt[i]);
        }
        dual_vertices[i] = solve_constrained_qem(q, voxels[i], vs);
    }

    const auto t_after_solve = Clock::now();
    if (timing) {
        const double sec = std::chrono::duration<double>(t_after_solve - t_after_boundary).count();
        std::cout << "FDG QEM solve took " << sec << " seconds." << std::endl;
    }

    const int64_t N = static_cast<int64_t>(voxels.size());
    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
    auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    auto opts_b = torch::TensorOptions().dtype(torch::kBool).device(torch::kCPU);
    torch::Tensor out_coords = torch::empty({N, 3}, opts_i);
    torch::Tensor out_vertices = torch::empty({N, 3}, opts_f);
    torch::Tensor out_intersected = torch::empty({N, 3}, opts_b);

    int* coords_ptr = out_coords.data_ptr<int>();
    float* verts_ptr = out_vertices.data_ptr<float>();
    bool* flags_ptr = out_intersected.data_ptr<bool>();
    for (int64_t i = 0; i < N; ++i) {
        coords_ptr[3 * i + 0] = voxels[i].x;
        coords_ptr[3 * i + 1] = voxels[i].y;
        coords_ptr[3 * i + 2] = voxels[i].z;
        verts_ptr[3 * i + 0] = dual_vertices[i].x;
        verts_ptr[3 * i + 1] = dual_vertices[i].y;
        verts_ptr[3 * i + 2] = dual_vertices[i].z;
        flags_ptr[3 * i + 0] = intersected[i].x;
        flags_ptr[3 * i + 1] = intersected[i].y;
        flags_ptr[3 * i + 2] = intersected[i].z;
    }

    return std::make_tuple(out_coords, out_vertices, out_intersected);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
CuMesh::flexible_dual_grid_cuda_raw(
    const torch::Tensor& target_coords,
    const torch::Tensor& voxel_size,
    const torch::Tensor& grid_range,
    const torch::Tensor& grid_origin,
    float face_weight,
    float boundary_weight,
    float regularization_weight,
    bool timing,
    int stack_size,
    int max_static_stack
) {
    CUMESH_REQUIRE_CUDA();
    TORCH_CHECK(target_coords.device() == this->device(),
                "flexible_dual_grid_cuda_raw target_coords must live on the same CUDA device as the mesh");
    TORCH_CHECK(target_coords.dtype() == torch::kInt32, "flexible_dual_grid_cuda_raw target_coords must be int32");
    TORCH_CHECK(target_coords.dim() == 2 && target_coords.size(1) == 3,
                "flexible_dual_grid_cuda_raw target_coords must have shape [N, 3]");
    TORCH_CHECK(voxel_size.dtype() == torch::kFloat32, "flexible_dual_grid_cuda_raw voxel_size must be float32");
    TORCH_CHECK(grid_range.dtype() == torch::kInt32, "flexible_dual_grid_cuda_raw grid_range must be int32");
    TORCH_CHECK(grid_origin.dtype() == torch::kFloat32, "flexible_dual_grid_cuda_raw grid_origin must be float32");
    TORCH_CHECK(voxel_size.dim() == 1 && voxel_size.size(0) == 3,
                "flexible_dual_grid_cuda_raw voxel_size must have shape [3]");
    TORCH_CHECK((grid_range.dim() == 2 && grid_range.size(0) == 2 && grid_range.size(1) == 3)
             || (grid_range.dim() == 1 && grid_range.size(0) == 6),
                "flexible_dual_grid_cuda_raw grid_range must have shape [2, 3] or [6]");
    TORCH_CHECK(grid_origin.dim() == 1 && grid_origin.size(0) == 3,
                "flexible_dual_grid_cuda_raw grid_origin must have shape [3]");
    TORCH_CHECK(face_weight >= 0.0f, "flexible_dual_grid_cuda_raw face_weight must be non-negative");
    TORCH_CHECK(boundary_weight >= 0.0f, "flexible_dual_grid_cuda_raw boundary_weight must be non-negative");
    TORCH_CHECK(regularization_weight >= 0.0f, "flexible_dual_grid_cuda_raw regularization_weight must be non-negative");
    TORCH_CHECK(max_static_stack > 0, "flexible_dual_grid_cuda_raw max_static_stack must be positive");

    if (!this->bvh_is_built || this->bvh_nodes.is_empty() || this->bvh_face_ids.is_empty()
        || this->bvh_triangle_verts.is_empty()) {
        this->build_bvh();
    }
    TORCH_CHECK(this->bvh_nodes.device().type() == c10::kCUDA
             && this->bvh_face_ids.device().type() == c10::kCUDA
             && this->bvh_triangle_verts.device().type() == c10::kCUDA,
                     "flexible_dual_grid_cuda_raw requires a CUDA-resident BVH; call build_bvh() on a CUDA mesh");
    if (boundary_weight > 0.0f && (this->face2edge.is_empty() || this->edge2face_cnt.is_empty())) {
        this->get_edge_face_adjacency();
    }

    const torch::Tensor vs_t = voxel_size.to(torch::kCPU).contiguous();
    const torch::Tensor gr_t = grid_range.to(torch::kCPU).contiguous().view({6});
    const torch::Tensor go_t = grid_origin.to(torch::kCPU).contiguous();
    const float* vs_ptr = vs_t.data_ptr<float>();
    const int* gr_ptr = gr_t.data_ptr<int>();
    const float* go_ptr = go_t.data_ptr<float>();
    const float3 vs = make_float3(vs_ptr[0], vs_ptr[1], vs_ptr[2]);
    const float3 origin = make_float3(go_ptr[0], go_ptr[1], go_ptr[2]);
    TORCH_CHECK(vs.x > 0.0f && vs.y > 0.0f && vs.z > 0.0f,
                "flexible_dual_grid_cuda_raw voxel sizes must be positive");
    const int3 grid_min = make_int3(gr_ptr[0], gr_ptr[1], gr_ptr[2]);
    const int3 grid_max = make_int3(gr_ptr[3], gr_ptr[4], gr_ptr[5]);
    TORCH_CHECK(grid_max.x > grid_min.x && grid_max.y > grid_min.y && grid_max.z > grid_min.z,
                "flexible_dual_grid_cuda_raw grid_range max must be greater than min on every axis");
    torch::Tensor target_coords_t = target_coords.contiguous();
    TORCH_CHECK(target_coords_t.size(0) <= std::numeric_limits<int>::max(),
                "flexible_dual_grid_cuda_raw currently supports at most INT_MAX target voxels per launch");
    const int num_target_voxels = static_cast<int>(target_coords_t.size(0));

    const c10::Device dev = this->device();
    auto opts_b = torch::TensorOptions().dtype(torch::kBool).device(dev);
    auto opts_i = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto opts_f = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    if (num_target_voxels == 0) {
        return std::make_tuple(
            torch::empty({0, 3}, opts_i),
            torch::empty({0, 3}, opts_f),
            torch::empty({0, 3}, opts_b));
    }

    const int required_stack = 1 + (this->bvh_stats_data.branching_factor - 1) * this->bvh_stats_data.max_depth_observed;
    int requested_stack = stack_size > 0 ? stack_size : this->bvh_stats_data.recommended_stack_size;
    TORCH_CHECK(requested_stack >= required_stack,
                "flexible_dual_grid_cuda_raw stack too small: requested ", requested_stack,
                ", required ", required_stack);
    const int dispatch_stack = fdg_round_stack_size(requested_stack);
    TORCH_CHECK(dispatch_stack <= max_static_stack && dispatch_stack <= 256,
                "flexible_dual_grid_cuda_raw dispatch stack ", dispatch_stack,
                " exceeds supported max ", std::min(max_static_stack, 256));

    cudaStream_t stream = current_stream();
    const float query_eps = 1e-6f * std::max(max_voxel_size(vs), 1.0f);
    const auto t0 = std::chrono::high_resolution_clock::now();

    torch::Tensor candidate_counts = torch::empty({int64_t(num_target_voxels) + 1}, opts_i);
    torch::Tensor candidate_offsets = torch::empty({int64_t(num_target_voxels) + 1}, opts_i);
    CUDA_CHECK(cudaMemsetAsync(candidate_counts.data_ptr<int>() + num_target_voxels, 0, sizeof(int), stream));

    #define CUMESH_DISPATCH_FDG_CSR_CANDIDATE_COUNT(STACK) \
        flexible_dual_grid_candidate_count_kernel<STACK><<<(num_target_voxels + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>( \
            reinterpret_cast<const int3*>(target_coords_t.data_ptr<int>()), num_target_voxels, grid_min, grid_max, vs, origin, \
            this->bvh_nodes.ptr, this->bvh_triangle_verts.ptr, query_eps, candidate_counts.data_ptr<int>())

    if (dispatch_stack <= 16) {
        CUMESH_DISPATCH_FDG_CSR_CANDIDATE_COUNT(16);
    } else if (dispatch_stack <= 32) {
        CUMESH_DISPATCH_FDG_CSR_CANDIDATE_COUNT(32);
    } else if (dispatch_stack <= 64) {
        CUMESH_DISPATCH_FDG_CSR_CANDIDATE_COUNT(64);
    } else if (dispatch_stack <= 128) {
        CUMESH_DISPATCH_FDG_CSR_CANDIDATE_COUNT(128);
    } else {
        CUMESH_DISPATCH_FDG_CSR_CANDIDATE_COUNT(256);
    }
    CUDA_CHECK(cudaGetLastError());
    #undef CUMESH_DISPATCH_FDG_CSR_CANDIDATE_COUNT

    size_t scan_temp_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, scan_temp_bytes,
        candidate_counts.data_ptr<int>(),
        candidate_offsets.data_ptr<int>(),
        num_target_voxels + 1,
        stream));
    torch::Tensor scan_temp = torch::empty({static_cast<int64_t>(scan_temp_bytes)},
        torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        scan_temp.data_ptr(), scan_temp_bytes,
        candidate_counts.data_ptr<int>(),
        candidate_offsets.data_ptr<int>(),
        num_target_voxels + 1,
        stream));
    int total_candidates = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &total_candidates,
        candidate_offsets.data_ptr<int>() + num_target_voxels,
        sizeof(int),
        cudaMemcpyDeviceToHost,
        stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    TORCH_CHECK(total_candidates >= 0, "flexible_dual_grid_cuda_raw candidate count overflow");
    const auto t_after_count = std::chrono::high_resolution_clock::now();

    torch::Tensor candidate_prim_ids = torch::empty({int64_t(total_candidates)}, opts_i);
    torch::Tensor candidate_voxel_ids = torch::empty({int64_t(total_candidates)}, opts_i);
    if (total_candidates > 0) {
        #define CUMESH_DISPATCH_FDG_CSR_CANDIDATE_FILL(STACK) \
            flexible_dual_grid_candidate_fill_kernel<STACK><<<(num_target_voxels + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>( \
                reinterpret_cast<const int3*>(target_coords_t.data_ptr<int>()), num_target_voxels, grid_min, grid_max, vs, origin, \
                this->bvh_nodes.ptr, this->bvh_triangle_verts.ptr, query_eps, \
                candidate_offsets.data_ptr<int>(), candidate_prim_ids.data_ptr<int>(), candidate_voxel_ids.data_ptr<int>())

        if (dispatch_stack <= 16) {
            CUMESH_DISPATCH_FDG_CSR_CANDIDATE_FILL(16);
        } else if (dispatch_stack <= 32) {
            CUMESH_DISPATCH_FDG_CSR_CANDIDATE_FILL(32);
        } else if (dispatch_stack <= 64) {
            CUMESH_DISPATCH_FDG_CSR_CANDIDATE_FILL(64);
        } else if (dispatch_stack <= 128) {
            CUMESH_DISPATCH_FDG_CSR_CANDIDATE_FILL(128);
        } else {
            CUMESH_DISPATCH_FDG_CSR_CANDIDATE_FILL(256);
        }
        CUDA_CHECK(cudaGetLastError());
        #undef CUMESH_DISPATCH_FDG_CSR_CANDIDATE_FILL
    }
    if (timing) CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t_after_fill = std::chrono::high_resolution_clock::now();

    const int num_prims = static_cast<int>(this->bvh_face_ids.size);
    torch::Tensor prim_planes = torch::empty({num_prims, 4}, opts_f);
    if (num_prims > 0) {
        flexible_dual_grid_precompute_plane_kernel<<<(num_prims + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
            this->bvh_triangle_verts.ptr,
            num_prims,
            origin,
            reinterpret_cast<float4*>(prim_planes.data_ptr<float>()));
        CUDA_CHECK(cudaGetLastError());
    }
    if (timing) CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t_after_plane = std::chrono::high_resolution_clock::now();

    torch::Tensor q_accum = torch::zeros({num_target_voxels, 10}, opts_f);
    torch::Tensor mean_accum = torch::zeros({num_target_voxels, 3}, opts_f);
    torch::Tensor count_accum = torch::zeros({num_target_voxels}, opts_f);
    torch::Tensor flag_accum = torch::zeros({num_target_voxels, 3}, opts_i);
    if (timing) CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t_after_init = std::chrono::high_resolution_clock::now();

    if (total_candidates > 0) {
        flexible_dual_grid_csr_pair_accumulate_kernel<<<(total_candidates + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
            reinterpret_cast<const int3*>(target_coords_t.data_ptr<int>()),
            total_candidates,
            grid_min,
            grid_max,
            vs,
            origin,
            candidate_prim_ids.data_ptr<int>(),
            candidate_voxel_ids.data_ptr<int>(),
            this->bvh_face_ids.ptr,
            this->bvh_triangle_verts.ptr,
            reinterpret_cast<const float4*>(prim_planes.data_ptr<float>()),
            this->face2edge.ptr,
            this->edge2face_cnt.ptr,
            face_weight,
            boundary_weight,
            query_eps,
            q_accum.data_ptr<float>(),
            reinterpret_cast<float3*>(mean_accum.data_ptr<float>()),
            count_accum.data_ptr<float>(),
            flag_accum.data_ptr<int>());
        CUDA_CHECK(cudaGetLastError());
    }
    if (timing) CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t_after_accum = std::chrono::high_resolution_clock::now();

    torch::Tensor coords_dense = torch::empty({num_target_voxels, 3}, opts_i);
    torch::Tensor vertices_dense = torch::empty({num_target_voxels, 3}, opts_f);
    torch::Tensor intersected_dense = torch::empty({num_target_voxels, 3}, opts_b);
    flexible_dual_grid_csr_solve_kernel<<<(num_target_voxels + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(
        reinterpret_cast<const int3*>(target_coords_t.data_ptr<int>()),
        num_target_voxels,
        vs,
        regularization_weight,
        q_accum.data_ptr<float>(),
        reinterpret_cast<const float3*>(mean_accum.data_ptr<float>()),
        count_accum.data_ptr<float>(),
        flag_accum.data_ptr<int>(),
        reinterpret_cast<int3*>(coords_dense.data_ptr<int>()),
        reinterpret_cast<float3*>(vertices_dense.data_ptr<float>()),
        intersected_dense.data_ptr<bool>());
    CUDA_CHECK(cudaGetLastError());
    if (timing) CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto t_after_solve = std::chrono::high_resolution_clock::now();

    if (timing) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto t1 = std::chrono::high_resolution_clock::now();
        const double count_ms = std::chrono::duration<double, std::milli>(t_after_count - t0).count();
        const double fill_ms = std::chrono::duration<double, std::milli>(t_after_fill - t_after_count).count();
        const double plane_ms = std::chrono::duration<double, std::milli>(t_after_plane - t_after_fill).count();
        const double init_ms = std::chrono::duration<double, std::milli>(t_after_init - t_after_plane).count();
        const double accum_ms = std::chrono::duration<double, std::milli>(t_after_accum - t_after_init).count();
        const double solve_ms = std::chrono::duration<double, std::milli>(t_after_solve - t_after_accum).count();
        const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::cout << "FDG CUDA CSR candidates=" << total_candidates
                  << " count+scan=" << count_ms
                  << " ms fill=" << fill_ms
                  << " ms plane=" << plane_ms
                  << " ms init=" << init_ms
                  << " ms accum=" << accum_ms
                  << " ms solve=" << solve_ms
                  << " ms total=" << total_ms << " ms." << std::endl;
    }

    return std::make_tuple(coords_dense, vertices_dense, intersected_dense);
}

} // namespace cumesh