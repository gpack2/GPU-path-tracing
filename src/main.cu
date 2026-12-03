#include <cuda_runtime.h>

#include "cuda/scene.cuh"
#include "shared/common.h"

#include <cfloat>
#include <vector>

struct Camera {
    point3 center;
    point3 pixel00_loc;
    vec3 pixel_delta_u;
    vec3 pixel_delta_v;
};

__device__ color ray_color(const ray& r, SceneView scene) {
    Hit hit;
    if (closest_hit(r, scene, 0.001, DBL_MAX, hit)) {
        const Sphere& sphere = scene.spheres[hit.sphere_index];
        const point3 hit_point = r.at(hit.t);
        const vec3 normal = (hit_point - sphere.center) / sphere.radius;
        return 0.5 * (normal + color(1.0, 1.0, 1.0));
    }

    const vec3 unit_direction = unit_vector(r.direction());
    const double t = 0.5 * (unit_direction.y() + 1.0);
    return (1.0 - t) * color(1.0, 1.0, 1.0) + t * color(0.5, 0.7, 1.0);
}

__device__ uchar3 to_rgb_bytes(const color& pixel) {
    return make_uchar3(
        static_cast<unsigned char>(round(255.0 * pixel.x())),
        static_cast<unsigned char>(round(255.0 * pixel.y())),
        static_cast<unsigned char>(round(255.0 * pixel.z()))
    );
}

__global__ void render_scene(uchar3* pixels, int width, int height, Camera camera, SceneView scene) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= width * height) {
        return;
    }

    const int x = index % width;
    const int y = index / width;

    const point3 pixel_center = camera.pixel00_loc
                              + x * camera.pixel_delta_u
                              + y * camera.pixel_delta_v;
    const ray r(camera.center, pixel_center - camera.center);
    pixels[index] = to_rgb_bytes(ray_color(r, scene));
}

bool check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return true;
    }

    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    return false;
}

bool render_frame(std::vector<uchar3>& pixels, int width, int height,
                  const Camera& camera, SceneView scene) {
    constexpr int threads_per_block = 128;
    const int blocks = (width * height + threads_per_block - 1) / threads_per_block;
    const auto framebuffer_bytes = pixels.size() * sizeof(uchar3);
    uchar3* device_pixels = nullptr;
    if (!check_cuda(cudaMalloc(&device_pixels, framebuffer_bytes), "Allocate framebuffer")) {
        return false;
    }

    render_scene<<<blocks, threads_per_block>>>(device_pixels, width, height, camera, scene);
    // The blocking copy waits for the kernel to finish before reading the pixels.
    const bool rendered = check_cuda(cudaGetLastError(), "Launch render kernel") &&
        check_cuda(cudaMemcpy(pixels.data(), device_pixels, framebuffer_bytes,
                              cudaMemcpyDeviceToHost), "Copy framebuffer");
    const bool freed = check_cuda(cudaFree(device_pixels), "Free framebuffer");
    return rendered && freed;
}

int main() {
    constexpr int width = 160;
    constexpr int height = 90;

    constexpr double focal_length = 1.0;
    constexpr double viewport_height = 2.0;
    constexpr double viewport_width = viewport_height * width / height;
    const point3 camera_center(0, 0, 0);
    const vec3 viewport_u(viewport_width, 0, 0);
    const vec3 viewport_v(0, -viewport_height, 0);
    const vec3 pixel_delta_u = viewport_u / width;
    const vec3 pixel_delta_v = viewport_v / height;

    const point3 viewport_upper_left = camera_center - vec3(0, 0, focal_length)
                                      - viewport_u / 2 - viewport_v / 2;
    const point3 pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v);
    const Camera camera{camera_center, pixel00_loc, pixel_delta_u, pixel_delta_v};
    const Sphere spheres[] = {
        {point3(0, 0, -1), 0.5},
        {point3(0.85, 0.25, -2.0), 0.65},
    };
    constexpr int sphere_count = sizeof(spheres) / sizeof(spheres[0]);

    std::vector<uchar3> pixels(width * height);
    Sphere* device_spheres = nullptr;
    if (!check_cuda(cudaMalloc(&device_spheres, sizeof(spheres)), "Allocate scene")) {
        return 1;
    }

    const SceneView scene{device_spheres, sphere_count};
    const bool rendered = check_cuda(cudaMemcpy(device_spheres, spheres, sizeof(spheres),
                                                 cudaMemcpyHostToDevice), "Upload scene") &&
        render_frame(pixels, width, height, camera, scene);
    const bool freed = check_cuda(cudaFree(device_spheres), "Free scene");
    if (!rendered || !freed) {
        return 1;
    }

    std::cout << "P3\n" << width << ' ' << height << "\n255\n";
    for (const auto& pixel : pixels) {
        std::cout << static_cast<int>(pixel.x) << ' '
                  << static_cast<int>(pixel.y) << ' '
                  << static_cast<int>(pixel.z) << '\n';
    }
    return std::cout ? 0 : 1;
}
