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

#endif
