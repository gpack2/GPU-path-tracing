#ifndef CUDA_SCENE_CUH
#define CUDA_SCENE_CUH

#include "../shared/sphere_intersection.h"

#include <array>

enum class MaterialKind { diffuse, metal };

struct Sphere {
    point3 center;
    double radius;
    color albedo;
    MaterialKind material = MaterialKind::diffuse;
    double fuzz = 0.0;
};

inline std::array<Sphere, 3> demo_spheres() {
    return {{
        {point3(0, 0, -1), 0.5, color(0.72, 0.30, 0.23)},
        {point3(0.85, 0.25, -2.0), 0.65, color(0.26, 0.53, 0.78)},
        {point3(0, -100.5, -1), 100.0, color(0.72, 0.72, 0.64)},
    }};
}

struct SceneView {
    const Sphere* spheres;
    int sphere_count;
};

struct Hit {
    double t;
    int sphere_index;
};

struct TraversalCounts {
    unsigned int box_tests;
    unsigned int sphere_tests;
};

template <bool count_traversal = false>
RT_HOST_DEVICE inline bool closest_hit(const ray& r, SceneView scene, double t_min,
                                       double t_max, Hit& hit, TraversalCounts* counts = nullptr) {
    bool found = false;
    for (int index = 0; index < scene.sphere_count; ++index) {
        const Sphere& sphere = scene.spheres[index];
        double t;
        if (count_traversal) {
            ++counts->sphere_tests;
        }
        if (intersect_sphere(r, sphere.center, sphere.radius, t_min, t_max, t)) {
            // Subsequent candidates must be closer than this hit.
            t_max = t;
            hit = Hit{t, index};
            found = true;
        }
    }
    return found;
}

#endif
