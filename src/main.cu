#include <cuda_runtime.h>

#include "cuda/bvh_builder.h"
#include "cuda/compaction.cuh"
#include "cuda/gallery.h"
#include "cuda/render.cuh"
#include "cuda/scene.cuh"
#include "shared/common.h"

#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <vector>

bool check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return true;
    }

    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    return false;
}

bool render_frame(std::vector<uchar3>& pixels, uchar3* device_pixels, RenderSettings settings,
                  const Camera& camera, SceneView scene, BvhView bvh,
                  const CompactionWorkspace* compaction) {
    cudaError_t status;
    if (compaction) {
        status = compaction->render(device_pixels, settings, camera, scene, bvh);
    } else {
        launch_render(device_pixels, settings, camera, scene, bvh);
        status = cudaGetLastError();
    }
    // The blocking copy waits for the kernel to finish before reading the pixels.
    return check_cuda(status, "Render frame") &&
        check_cuda(cudaMemcpy(pixels.data(), device_pixels, pixels.size() * sizeof(uchar3),
                              cudaMemcpyDeviceToHost), "Copy framebuffer");
}

template <typename CameraForFrame>
bool render_frames(std::vector<uchar3>& pixels, RenderSettings settings,
                   CameraForFrame camera_for_frame, int orbit_frames, SceneView scene, BvhView bvh,
                   const CompactionWorkspace* compaction) {
    uchar3* device_pixels = nullptr;
    const auto framebuffer_bytes = pixels.size() * sizeof(uchar3);
    if (!check_cuda(cudaMalloc(&device_pixels, framebuffer_bytes), "Allocate framebuffer")) {
        return false;
    }

    bool rendered = true;
    const int frame_count = orbit_frames > 0 ? orbit_frames : 1;
    for (int frame = 0; frame < frame_count && rendered; ++frame) {
        rendered = render_frame(pixels, device_pixels, settings, camera_for_frame(frame),
                                scene, bvh, compaction);
        if (rendered && orbit_frames > 0) {
            // A sequence of binary PPM images can be piped directly to an encoder.
            static_assert(sizeof(uchar3) == 3, "PPM output requires packed RGB pixels");
            std::cout << "P6\n" << settings.width << ' ' << settings.height << "\n255\n";
            std::cout.write(reinterpret_cast<const char*>(pixels.data()), framebuffer_bytes);
            rendered = static_cast<bool>(std::cout);
        }
    }

    const bool freed = check_cuda(cudaFree(device_pixels), "Free framebuffer");
    return rendered && freed;
}

template <typename CameraForFrame>
bool render_with_bvh(std::vector<uchar3>& pixels, RenderSettings settings,
                     CameraForFrame camera_for_frame, int orbit_frames, SceneView scene,
                     const std::vector<BvhNode>& nodes, const CompactionWorkspace* compaction) {
    if (nodes.empty()) {
        return render_frames(pixels, settings, camera_for_frame, orbit_frames, scene,
                             BvhView{nullptr, 0}, compaction);
    }

    const auto bvh_bytes = nodes.size() * sizeof(BvhNode);
    BvhNode* device_nodes = nullptr;
    if (!check_cuda(cudaMalloc(&device_nodes, bvh_bytes), "Allocate BVH")) {
        return false;
    }

    const BvhView bvh{device_nodes, nodes.size()};
    const bool rendered = check_cuda(cudaMemcpy(device_nodes, nodes.data(), bvh_bytes,
                                                 cudaMemcpyHostToDevice), "Upload BVH") &&
        render_frames(pixels, settings, camera_for_frame, orbit_frames, scene, bvh, compaction);
    const bool freed = check_cuda(cudaFree(device_nodes), "Free BVH");
    return rendered && freed;
}

int main(int argc, char* argv[]) {
    bool use_bvh = true;
    bool compacted = false;
    bool gallery = false;
    int orbit_frames = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--brute-force") == 0) {
            use_bvh = false;
        } else if (std::strcmp(argv[i], "--compacted") == 0) {
            compacted = true;
        } else if (std::strcmp(argv[i], "--gallery") == 0) {
            gallery = true;
        } else if (std::strcmp(argv[i], "--orbit") == 0 && i + 1 < argc) {
            char* end = nullptr;
            errno = 0;
            const long frames = std::strtol(argv[++i], &end, 10);
            if (*end != '\0' || errno == ERANGE || frames < 2 || frames > INT_MAX) {
                std::cerr << "--orbit requires a frame count of at least 2\n";
                return 1;
            }
            orbit_frames = static_cast<int>(frames);
            gallery = true;
        } else {
            std::cerr << "Usage: " << argv[0]
                      << " [--gallery] [--orbit frames] [--brute-force] [--compacted]\n";
            return 1;
        }
    }

    const RenderSettings settings = orbit_frames > 0
        ? RenderSettings{640, 360, 96, 10}
        : RenderSettings{160, 90, 32, 8};

    const Camera camera = gallery ? gallery_camera(settings) : make_camera(settings);
    const auto demo = demo_spheres();
    const auto spheres = gallery ? gallery_spheres() : std::vector<Sphere>(demo.begin(), demo.end());
    const auto camera_for_frame = [&](int frame) {
        return orbit_frames > 0
            ? gallery_orbit_camera(settings, spheres[gallery_mirror_index].center, frame, orbit_frames)
            : camera;
    };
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
        render_with_bvh(pixels, settings, camera_for_frame, orbit_frames, scene, nodes,
                        compacted ? &workspace : nullptr);
    const bool freed = check_cuda(cudaFree(device_spheres), "Free scene");
    if (!rendered || !freed) {
        return 1;
    }
    if (orbit_frames > 0) {
        return std::cout.flush() ? 0 : 1;
    }

    std::cout << "P3\n" << settings.width << ' ' << settings.height << "\n255\n";
    for (const auto& pixel : pixels) {
        std::cout << static_cast<int>(pixel.x) << ' '
                  << static_cast<int>(pixel.y) << ' '
                  << static_cast<int>(pixel.z) << '\n';
    }
    return std::cout ? 0 : 1;
}
