#ifndef CUDA_BVH_CUH
#define CUDA_BVH_CUH

#include "scene.cuh"

#include <cstddef>

struct Aabb {
    point3 minimum;
    point3 maximum;

    RT_HOST_DEVICE bool hit(const ray& r, double t_min, double t_max) const {
        for (int axis = 0; axis < 3; ++axis) {
            const double origin = r.origin()[axis];
            const double direction = r.direction()[axis];
            if (direction == 0.0) {
                if (origin < minimum[axis] || origin > maximum[axis]) {
                    return false;
                }
                continue;
            }

            const double a = (minimum[axis] - origin) / direction;
            const double b = (maximum[axis] - origin) / direction;
            t_min = std::fmax(t_min, std::fmin(a, b));
            t_max = std::fmin(t_max, std::fmax(a, b));
            if (t_min > t_max) {
                return false;
            }
        }
        return true;
    }
};

struct BvhNode {
    Aabb bounds;
    std::size_t escape_index;  // First node after this subtree.
    int sphere_index;  // -1 for an internal node.
};

struct BvhView {
    const BvhNode* nodes;
    std::size_t node_count;
};

template <bool count_traversal = false>
RT_HOST_DEVICE inline bool bvh_closest_hit(const ray& r, SceneView scene, BvhView bvh,
                                           double t_min, double t_max, Hit& hit,
                                           TraversalCounts* counts = nullptr) {
    double closest_t = t_max;
    int closest_index = -1;
    std::size_t index = 0;
    while (index < bvh.node_count) {
        const BvhNode& node = bvh.nodes[index];
        if (count_traversal) {
            ++counts->box_tests;
        }
        if (!node.bounds.hit(r, t_min, closest_t)) {
            index = node.escape_index;
            continue;
        }

        if (node.sphere_index >= 0) {
            const Sphere& sphere = scene.spheres[node.sphere_index];
            double t;
            if (count_traversal) {
                ++counts->sphere_tests;
            }
            // Preserve scene order for equal-distance hits.
            if (intersect_sphere(r, sphere.center, sphere.radius, t_min, t_max, t) &&
                (t < closest_t || (t == closest_t && node.sphere_index < closest_index))) {
                closest_t = t;
                closest_index = node.sphere_index;
            }
        }

        // Preorder layout puts the first child immediately after its parent.
        ++index;
    }

    if (closest_index < 0) {
        return false;
    }

    hit = Hit{closest_t, closest_index};
    return true;
}

#endif
