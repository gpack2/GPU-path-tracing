#ifndef CUDA_CAMERA_H
#define CUDA_CAMERA_H

#include "../shared/common.h"

struct Camera {
    point3 center;
    point3 pixel00_loc;
    vec3 pixel_delta_u;
    vec3 pixel_delta_v;
};

struct RenderSettings {
    int width;
    int height;
    int samples_per_pixel;
    int max_depth;
};

inline Camera make_camera(RenderSettings settings) {
    const double focal_length = 1.0;
    const double viewport_height = 2.0;
    const double viewport_width = viewport_height * settings.width / settings.height;
    const point3 camera_center(0, 0, 0);
    const vec3 viewport_u(viewport_width, 0, 0);
    const vec3 viewport_v(0, -viewport_height, 0);
    const vec3 pixel_delta_u = viewport_u / settings.width;
    const vec3 pixel_delta_v = viewport_v / settings.height;

    const point3 viewport_upper_left = camera_center - vec3(0, 0, focal_length)
                                      - viewport_u / 2 - viewport_v / 2;
    const point3 pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v);
    return Camera{camera_center, pixel00_loc, pixel_delta_u, pixel_delta_v};
}

inline Camera look_at_camera(RenderSettings settings, const point3& center, const point3& target,
                             double vertical_fov) {
    const vec3 w = unit_vector(center - target);
    const vec3 u = unit_vector(cross(vec3(0, 1, 0), w));
    const vec3 v = cross(w, u);
    const double viewport_height = 2 * std::tan(degrees_to_radians(vertical_fov) / 2.0);
    const vec3 viewport_u = (viewport_height * settings.width / settings.height) * u;
    const vec3 viewport_v = -viewport_height * v;
    const vec3 pixel_u = viewport_u / settings.width;
    const vec3 pixel_v = viewport_v / settings.height;
    const point3 first = center - w - viewport_u / 2 - viewport_v / 2 + 0.5 * (pixel_u + pixel_v);
    return Camera{center, first, pixel_u, pixel_v};
}

#endif
