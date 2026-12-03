#ifndef SPHERE_INTERSECTION_H
#define SPHERE_INTERSECTION_H

#include "common.h"

RT_HOST_DEVICE inline bool intersect_sphere(const ray& r, const point3& center,
                                            double radius, double t_min, double t_max,
                                            double& hit_t) {
    const vec3 to_center = center - r.origin();
    const double a = r.direction().length_squared();
    const double h = dot(r.direction(), to_center);
    const double c = to_center.length_squared() - radius * radius;

    const double discriminant = h * h - a * c;
    if (discriminant < 0) {
        return false;
    }

    const double root_offset = std::sqrt(discriminant);
    // Try the nearer intersection first.
    double root = (h - root_offset) / a;
    if (!(t_min < root && root < t_max)) {
        root = (h + root_offset) / a;
        if (!(t_min < root && root < t_max)) {
            return false;
        }
    }

    hit_t = root;
    return true;
}

#endif
