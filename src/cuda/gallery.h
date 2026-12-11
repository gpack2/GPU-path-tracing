#ifndef CUDA_GALLERY_H
#define CUDA_GALLERY_H

#include "camera.h"
#include "scene.cuh"

#include <vector>

inline std::vector<Sphere> gallery_spheres() {
    constexpr double ground_radius = 200.0;
    const point3 ground_center(0, -ground_radius, -2.5);
    std::vector<Sphere> spheres{{ground_center, ground_radius, color(0.63, 0.60, 0.54)}};

    auto place = [&](double x, double z, double radius, const color& albedo,
                     MaterialKind material = MaterialKind::diffuse) {
        for (auto it = spheres.begin() + 1; it != spheres.end(); ++it) {
            const double dx = x - it->center.x();
            const double dz = z - it->center.z();
            const double clearance = radius + it->radius + 0.09;
            if (dx * dx + dz * dz < clearance * clearance) {
                return;
            }
        }
        const vec3 horizontal(x, 0, z - ground_center.z());
        const double height = ground_center.y()
                            + std::sqrt((ground_radius + radius) * (ground_radius + radius)
                                        - horizontal.length_squared());
        spheres.push_back({point3(x, height, z), radius, albedo, material});
    };

    place(0.0, -1.75, 1.25, color(0.92, 0.93, 0.95), MaterialKind::metal);
    place(1.95, -2.60, 0.88, color(0.13, 0.52, 0.52));
    place(-1.95, -0.75, 0.73, color(0.83, 0.58, 0.17));
    place(0.20, -4.40, 0.64, color(0.39, 0.31, 0.62));
    place(2.70, -0.60, 0.44, color(0.74, 0.42, 0.25));
    place(-0.45, 0.30, 0.37, color(0.14, 0.34, 0.64));
    place(-3.45, 0.05, 0.38, color(0.37, 0.54, 0.29));

    const color palette[] = {
        color(0.62, 0.35, 0.28), color(0.23, 0.49, 0.50), color(0.65, 0.52, 0.25),
        color(0.42, 0.36, 0.59), color(0.40, 0.54, 0.33), color(0.67, 0.61, 0.50),
    };
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 7; ++col) {
            const double x = -4.1 + 1.34 * col + 0.38 * (row % 2);
            const double z = -3.65 - 1.35 * row + 0.09 * ((col * 3 + row) % 5);
            const double radius = 0.24 + 0.055 * ((col * 7 + row * 3) % 5);
            place(x, z, radius, palette[(col + 2 * row) % 6]);
        }
    }
    return spheres;
}

inline Camera gallery_camera(RenderSettings settings) {
    const point3 center(5.9, 3.35, 6.5);
    const point3 target(0, 0.73, -2.35);
    const vec3 w = unit_vector(center - target);
    const vec3 u = unit_vector(cross(vec3(0, 1, 0), w));
    const vec3 v = cross(w, u);
    const double viewport_height = 2 * std::tan(degrees_to_radians(35.0) / 2.0);
    const vec3 viewport_u = (viewport_height * settings.width / settings.height) * u;
    const vec3 viewport_v = -viewport_height * v;
    const vec3 pixel_u = viewport_u / settings.width;
    const vec3 pixel_v = viewport_v / settings.height;
    const point3 first = center - w - viewport_u / 2 - viewport_v / 2 + 0.5 * (pixel_u + pixel_v);
    return Camera{center, first, pixel_u, pixel_v};
}

#endif
