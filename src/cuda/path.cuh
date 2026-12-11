#ifndef CUDA_PATH_CUH
#define CUDA_PATH_CUH

#include "bvh.cuh"

#include <cfloat>
#include <cstdint>

struct PathState {
    ray current_ray;
    color throughput;
    std::uint32_t random_state;
    int pixel_index;
    int remaining_depth;
};

RT_HOST_DEVICE inline std::uint32_t path_seed(std::uint32_t sample_id) {
    // Mix adjacent sample IDs and reserve zero, which would stall xorshift32.
    std::uint32_t seed = (sample_id + 1u) * 0x9e3779b9u;
    seed ^= seed >> 16;
    seed *= 0x85ebca6bu;
    seed ^= seed >> 13;
    return seed != 0 ? seed : 1u;
}

RT_HOST_DEVICE inline double path_random(std::uint32_t& state) {
    // Xorshift32 requires a nonzero seed.
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return static_cast<double>(state) * (1.0 / 4294967296.0);
}

RT_HOST_DEVICE inline vec3 random_unit_vector(std::uint32_t& state) {
    while (true) {
        const double x = 2.0 * path_random(state) - 1.0;
        const double y = 2.0 * path_random(state) - 1.0;
        const double z = 2.0 * path_random(state) - 1.0;
        const vec3 candidate(x, y, z);
        const double length_squared = candidate.length_squared();
        if (length_squared > 0.0 && length_squared <= 1.0) {
            return candidate / std::sqrt(length_squared);
        }
    }
}

RT_HOST_DEVICE inline color sky_color(const ray& r) {
    const vec3 direction = unit_vector(r.direction());
    const double t = 0.5 * (direction.y() + 1.0);
    return (1.0 - t) * color(1.0, 1.0, 1.0) + t * color(0.5, 0.7, 1.0);
}

RT_HOST_DEVICE inline bool scatter_surface(const Sphere& sphere, const vec3& incident,
                                            const vec3& normal, std::uint32_t& state,
                                            vec3& direction) {
    if (sphere.material == MaterialKind::metal) {
        direction = reflect(unit_vector(incident), normal);
        if (sphere.fuzz > 0.0) {
            direction += std::fmin(sphere.fuzz, 1.0) * random_unit_vector(state);
        }
        return dot(direction, normal) > 0.0;
    }

    direction = normal + random_unit_vector(state);
    if (direction.near_zero()) {
        direction = normal;
    }
    return true;
}

// Return true if the path scattered. On termination, write its sample contribution.
template <bool count_traversal = false>
RT_HOST_DEVICE inline bool advance_path(PathState& path, SceneView scene, BvhView bvh,
                                        color& contribution, TraversalCounts* counts = nullptr) {
    if (path.remaining_depth <= 0) {
        contribution = color();
        return false;
    }

    Hit hit;
    const ray& r = path.current_ray;
    const bool found = bvh.node_count == 0
        ? closest_hit<count_traversal>(r, scene, 0.001, DBL_MAX, hit, counts)
        : bvh_closest_hit<count_traversal>(r, scene, bvh, 0.001, DBL_MAX, hit, counts);
    if (!found) {
        contribution = path.throughput * sky_color(r);
        return false;
    }

    if (--path.remaining_depth == 0) {
        contribution = color();
        return false;
    }

    const Sphere& sphere = scene.spheres[hit.sphere_index];
    const point3 hit_point = r.at(hit.t);
    const vec3 outward_normal = (hit_point - sphere.center) / sphere.radius;
    const vec3 normal = dot(r.direction(), outward_normal) < 0 ? outward_normal : -outward_normal;
    vec3 scatter_direction;
    if (!scatter_surface(sphere, r.direction(), normal, path.random_state, scatter_direction)) {
        contribution = color();
        return false;
    }
    path.current_ray = ray(hit_point, scatter_direction);
    path.throughput = path.throughput * sphere.albedo;
    return true;
}

#endif
