#ifndef CUDA_RENDER_CUH
#define CUDA_RENDER_CUH

#include <cuda_runtime.h>

#include "path.cuh"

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

struct TraversalTotals {
    unsigned long long box_tests;
    unsigned long long sphere_tests;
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

__device__ inline ray sample_camera_ray(const Camera& camera, int x, int y, std::uint32_t& state) {
    const double sample_x = x + path_random(state) - 0.5;
    const double sample_y = y + path_random(state) - 0.5;
    const point3 pixel_sample = camera.pixel00_loc
                              + sample_x * camera.pixel_delta_u
                              + sample_y * camera.pixel_delta_v;
    return ray(camera.center, pixel_sample - camera.center);
}

__device__ inline uchar3 to_rgb_bytes(const color& pixel) {
    return make_uchar3(color_to_byte(pixel.x()), color_to_byte(pixel.y()), color_to_byte(pixel.z()));
}

__device__ inline PathState start_path(const Camera& camera, int x, int y, int pixel_index,
                                       std::uint32_t sample_id, int max_depth) {
    auto state = path_seed(sample_id);
    const ray r = sample_camera_ray(camera, x, y, state);
    return PathState{r, color(1, 1, 1), state, pixel_index, max_depth};
}

template <bool collect_stats>
__global__ void render_scene(uchar3* pixels, RenderSettings settings, Camera camera,
                             SceneView scene, BvhView bvh, unsigned int* active_paths,
                             TraversalTotals* traversal_totals) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel_count = settings.width * settings.height;
    if (index >= pixel_count) {
        return;
    }

    const int x = index % settings.width;
    const int y = index / settings.width;
    TraversalCounts traversal{};

    color sum;
    for (int sample = 0; sample < settings.samples_per_pixel; ++sample) {
        const auto sample_id = static_cast<std::uint32_t>(sample) * pixel_count + index;
        PathState path = start_path(camera, x, y, index, sample_id, settings.max_depth);

        color contribution;
        while (true) {
            if (collect_stats) {
                const int depth = settings.max_depth - path.remaining_depth;
                atomicAdd(&active_paths[depth], 1u);
            }
            if (!advance_path<collect_stats>(path, scene, bvh, contribution, &traversal)) {
                break;
            }
        }
        sum += contribution;
    }
    pixels[index] = to_rgb_bytes(sum / settings.samples_per_pixel);
    if (collect_stats) {
        atomicAdd(&traversal_totals->box_tests, static_cast<unsigned long long>(traversal.box_tests));
        atomicAdd(&traversal_totals->sphere_tests, static_cast<unsigned long long>(traversal.sphere_tests));
    }
}

template <bool collect_stats = false>
inline void launch_render(uchar3* pixels, RenderSettings settings, const Camera& camera,
                          SceneView scene, BvhView bvh, unsigned int* active_paths = nullptr,
                          TraversalTotals* traversal_totals = nullptr) {
    constexpr int threads_per_block = 128;
    const int blocks = (settings.width * settings.height + threads_per_block - 1) / threads_per_block;
    render_scene<collect_stats><<<blocks, threads_per_block>>>(pixels, settings, camera,
                                                              scene, bvh, active_paths, traversal_totals);
}

#endif
