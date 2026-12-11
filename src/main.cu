#include <cuda_runtime.h>

#include "cuda/bvh_builder.h"
#include "cuda/compaction.cuh"
#include "cuda/gallery.h"
#include "cuda/render.cuh"
#include "cuda/scene.cuh"
#include "shared/common.h"

#include <cstring>
#include <vector>

bool check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return true;
    }

    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    return false;
}

bool render_frame(std::vector<uchar3>& pixels, RenderSettings settings,
                  const Camera& camera, SceneView scene, BvhView bvh,
                  const CompactionWorkspace* compaction) {
    const auto framebuffer_bytes = pixels.size() * sizeof(uchar3);
    uchar3* device_pixels = nullptr;
    if (!check_cuda(cudaMalloc(&device_pixels, framebuffer_bytes), "Allocate framebuffer")) {
        return false;
    }

    cudaError_t status;
    if (compaction) {
        status = compaction->render(device_pixels, settings, camera, scene, bvh);
    } else {
        launch_render(device_pixels, settings, camera, scene, bvh);
        status = cudaGetLastError();
    }
    // The blocking copy waits for the kernel to finish before reading the pixels.
    const bool rendered = check_cuda(status, "Render frame") &&
        check_cuda(cudaMemcpy(pixels.data(), device_pixels, framebuffer_bytes,
                              cudaMemcpyDeviceToHost), "Copy framebuffer");
    const bool freed = check_cuda(cudaFree(device_pixels), "Free framebuffer");
    return rendered && freed;
}

bool render_with_bvh(std::vector<uchar3>& pixels, RenderSettings settings,
                     const Camera& camera, SceneView scene, const std::vector<BvhNode>& nodes,
                     const CompactionWorkspace* compaction) {
    if (nodes.empty()) {
        return render_frame(pixels, settings, camera, scene, BvhView{nullptr, 0}, compaction);
    }

    const auto bvh_bytes = nodes.size() * sizeof(BvhNode);
    BvhNode* device_nodes = nullptr;
    if (!check_cuda(cudaMalloc(&device_nodes, bvh_bytes), "Allocate BVH")) {
        return false;
    }

    const BvhView bvh{device_nodes, nodes.size()};
    const bool rendered = check_cuda(cudaMemcpy(device_nodes, nodes.data(), bvh_bytes,
                                                 cudaMemcpyHostToDevice), "Upload BVH") &&
        render_frame(pixels, settings, camera, scene, bvh, compaction);
    const bool freed = check_cuda(cudaFree(device_nodes), "Free BVH");
    return rendered && freed;
}

int main(int argc, char* argv[]) {
    bool use_bvh = true;
    bool compacted = false;
    bool gallery = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--brute-force") == 0) {
            use_bvh = false;
        } else if (std::strcmp(argv[i], "--compacted") == 0) {
            compacted = true;
        } else if (std::strcmp(argv[i], "--gallery") == 0) {
            gallery = true;
        } else {
            std::cerr << "Usage: " << argv[0] << " [--gallery] [--brute-force] [--compacted]\n";
            return 1;
        }
    }

    constexpr RenderSettings settings{160, 90, 32, 8};

    const Camera camera = gallery ? gallery_camera(settings) : make_camera(settings);
    const auto demo = demo_spheres();
    const auto spheres = gallery ? gallery_spheres() : std::vector<Sphere>(demo.begin(), demo.end());
    const int sphere_count = static_cast<int>(spheres.size());
    const auto scene_bytes = spheres.size() * sizeof(Sphere);
    const auto nodes = use_bvh ? build_bvh(spheres.data(), sphere_count) : std::vector<BvhNode>{};
    CompactionWorkspace workspace;
    if (compacted && !check_cuda(workspace.allocate(settings), "Allocate compaction workspace")) {
        return 1;
    }

    std::vector<uchar3> pixels(settings.width * settings.height);
    Sphere* device_spheres = nullptr;
    if (!check_cuda(cudaMalloc(&device_spheres, scene_bytes), "Allocate scene")) {
        return 1;
    }

    const SceneView scene{device_spheres, sphere_count};
    const bool rendered = check_cuda(cudaMemcpy(device_spheres, spheres.data(), scene_bytes,
                                                 cudaMemcpyHostToDevice), "Upload scene") &&
        render_with_bvh(pixels, settings, camera, scene, nodes, compacted ? &workspace : nullptr);
    const bool freed = check_cuda(cudaFree(device_spheres), "Free scene");
    if (!rendered || !freed) {
        return 1;
    }

    std::cout << "P3\n" << settings.width << ' ' << settings.height << "\n255\n";
    for (const auto& pixel : pixels) {
        std::cout << static_cast<int>(pixel.x) << ' '
                  << static_cast<int>(pixel.y) << ' '
                  << static_cast<int>(pixel.z) << '\n';
    }
    return std::cout ? 0 : 1;
}
