#ifndef CUDA_SCENE_CUH
#define CUDA_SCENE_CUH

#include "../shared/sphere_intersection.h"

struct Sphere {
    point3 center;
    double radius;
};

struct SceneView {
    const Sphere* spheres;
    int sphere_count;
};

struct Hit {
    double t;
    int sphere_index;
};

RT_HOST_DEVICE inline bool closest_hit(const ray& r, SceneView scene, double t_min,
                                       double t_max, Hit& hit) {
    bool found = false;
    for (int index = 0; index < scene.sphere_count; ++index) {
        const Sphere& sphere = scene.spheres[index];
        double t;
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
