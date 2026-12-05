#ifndef CUDA_BVH_BUILDER_H
#define CUDA_BVH_BUILDER_H

#include "bvh.cuh"

#include <algorithm>
#include <numeric>
#include <vector>

namespace bvh_detail {

inline Aabb sphere_bounds(const Sphere& sphere) {
    const double radius = std::fabs(sphere.radius);
    const vec3 extent(radius, radius, radius);
    Aabb bounds{sphere.center - extent, sphere.center + extent};
    // Round outward so bounds contain the sphere at floating-point boundaries.
    for (int axis = 0; axis < 3; ++axis) {
        bounds.minimum[axis] = std::nextafter(bounds.minimum[axis], -infinity);
        bounds.maximum[axis] = std::nextafter(bounds.maximum[axis], infinity);
    }
    return bounds;
}

inline Aabb merge_bounds(const Aabb& left, const Aabb& right) {
    Aabb bounds;
    for (int axis = 0; axis < 3; ++axis) {
        bounds.minimum[axis] = std::min(left.minimum[axis], right.minimum[axis]);
        bounds.maximum[axis] = std::max(left.maximum[axis], right.maximum[axis]);
    }
    return bounds;
}

using SphereIterator = std::vector<int>::iterator;

inline int longest_centroid_axis(const Sphere* spheres, SphereIterator begin, SphereIterator end) {
    point3 minimum = spheres[*begin].center;
    point3 maximum = minimum;
    for (auto it = begin + 1; it != end; ++it) {
        const point3& center = spheres[*it].center;
        for (int axis = 0; axis < 3; ++axis) {
            minimum[axis] = std::min(minimum[axis], center[axis]);
            maximum[axis] = std::max(maximum[axis], center[axis]);
        }
    }

    const vec3 span = maximum - minimum;
    int longest_axis = 0;
    for (int axis = 1; axis < 3; ++axis) {
        if (span[axis] > span[longest_axis]) {
            longest_axis = axis;
        }
    }
    return longest_axis;
}

inline std::size_t append_subtree(const Sphere* spheres, SphereIterator begin, SphereIterator end,
                                  std::vector<BvhNode>& nodes) {
    const std::size_t node_index = nodes.size();
    nodes.emplace_back();

    if (end - begin == 1) {
        const int sphere_index = *begin;
        nodes[node_index] = BvhNode{sphere_bounds(spheres[sphere_index]), nodes.size(), sphere_index};
        return node_index;
    }

    const int axis = longest_centroid_axis(spheres, begin, end);
    const auto middle = begin + (end - begin) / 2;
    std::nth_element(begin, middle, end, [spheres, axis](int left, int right) {
        const double a = spheres[left].center[axis];
        const double b = spheres[right].center[axis];
        return a < b || (a == b && left < right);
    });

    const auto left = append_subtree(spheres, begin, middle, nodes);
    const auto right = append_subtree(spheres, middle, end, nodes);
    const Aabb bounds = merge_bounds(nodes[left].bounds, nodes[right].bounds);
    nodes[node_index] = BvhNode{bounds, nodes.size(), -1};
    return node_index;
}

}  // namespace bvh_detail

inline std::vector<BvhNode> build_bvh(const Sphere* spheres, int sphere_count) {
    std::vector<BvhNode> nodes;
    if (sphere_count <= 0) {
        return nodes;
    }

    std::vector<int> indices(sphere_count);
    std::iota(indices.begin(), indices.end(), 0);
    nodes.reserve(2 * indices.size() - 1);
    bvh_detail::append_subtree(spheres, indices.begin(), indices.end(), nodes);
    return nodes;
}

#endif
