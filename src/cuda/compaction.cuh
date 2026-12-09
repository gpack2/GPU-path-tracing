#ifndef CUDA_COMPACTION_CUH
#define CUDA_COMPACTION_CUH

#include "render.cuh"

#include <limits>
#include <utility>

namespace compaction_detail {

constexpr unsigned int block_size = 128;
constexpr int initial_steps = 2;

struct QueuedPath {
    PathState path;
    unsigned int sample_offset;  // First pixel of this sample's contribution plane.
};

// All lanes reach the ballot, including inactive entries at the end of the grid.
__device__ inline void append_active(const QueuedPath& entry, bool alive, QueuedPath* queue,
                                      unsigned int* count) {
    const unsigned int mask = __ballot_sync(0xffffffffu, alive);
    if (alive) {
        const unsigned int lane = threadIdx.x % warpSize;
        const int leader = __ffs(mask) - 1;
        unsigned int first = 0;
        if (lane == static_cast<unsigned int>(leader)) {
            first = atomicAdd(count, __popc(mask));
        }
        first = __shfl_sync(mask, first, leader);
        const unsigned int preceding_lanes = (1u << lane) - 1u;
        queue[first + __popc(mask & preceding_lanes)] = entry;
    }
}

__global__ void start_paths(color* contributions, unsigned int sample_count, RenderSettings settings,
                            Camera camera, SceneView scene, BvhView bvh, QueuedPath* queue,
                            unsigned int* count) {
    const unsigned int sample_id = blockIdx.x * blockDim.x + threadIdx.x;
    QueuedPath entry{};
    bool alive = sample_id < sample_count;
    if (alive) {
        const int pixel = sample_id % (settings.width * settings.height);
        const int x = pixel % settings.width;
        const int y = pixel / settings.width;
        entry = QueuedPath{start_path(camera, x, y, pixel, sample_id, settings.max_depth),
                           sample_id - pixel};
        color contribution;
        for (int step = 0; step < initial_steps && alive; ++step) {
            alive = advance_path(entry.path, scene, bvh, contribution);
        }
        if (!alive) {
            contributions[sample_id] = contribution;
        }
    }
    append_active(entry, alive, queue, count);
}

__global__ void advance_queue(color* contributions, const QueuedPath* active,
                              unsigned int active_count, SceneView scene, BvhView bvh,
                              QueuedPath* next, unsigned int* next_count) {
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    QueuedPath entry{};
    bool alive = index < active_count;
    if (alive) {
        entry = active[index];
        color contribution;
        alive = advance_path(entry.path, scene, bvh, contribution);
        if (!alive) {
            contributions[entry.sample_offset + entry.path.pixel_index] = contribution;
        }
    }
    append_active(entry, alive, next, next_count);
}

__global__ void resolve_samples(uchar3* pixels, const color* contributions, RenderSettings settings) {
    const unsigned int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixel_count = settings.width * settings.height;
    if (pixel >= static_cast<unsigned int>(pixel_count)) {
        return;
    }

    color sum;
    // Preserve the fused renderer's floating-point addition order for each pixel.
    for (int sample = 0; sample < settings.samples_per_pixel; ++sample) {
        sum += contributions[static_cast<unsigned int>(sample) * pixel_count + pixel];
    }
    pixels[pixel] = to_rgb_bytes(sum / settings.samples_per_pixel);
}

inline unsigned int blocks_for(unsigned int count) {
    return (count - 1) / block_size + 1;
}

}  // namespace compaction_detail

class CompactionWorkspace {
public:
    CompactionWorkspace() = default;
    CompactionWorkspace(const CompactionWorkspace&) = delete;
    CompactionWorkspace& operator=(const CompactionWorkspace&) = delete;

    ~CompactionWorkspace() {
        cudaFree(first_queue);
        cudaFree(second_queue);
        cudaFree(contributions);
        cudaFree(count);
    }

    cudaError_t allocate(RenderSettings settings) {
        const auto samples = samples_in(settings);
        if (samples == 0 || first_queue) {
            return cudaErrorInvalidValue;
        }

        const auto queue_bytes = samples * sizeof(compaction_detail::QueuedPath);
        auto status = cudaMalloc(&first_queue, queue_bytes);
        if (status != cudaSuccess) return status;
        status = cudaMalloc(&second_queue, queue_bytes);
        if (status != cudaSuccess) return status;
        status = cudaMalloc(&contributions, samples * sizeof(color));
        if (status != cudaSuccess) return status;
        status = cudaMalloc(&count, sizeof(*count));
        if (status == cudaSuccess) capacity = samples;
        return status;
    }

    std::size_t bytes() const {
        return capacity * (2 * sizeof(compaction_detail::QueuedPath) + sizeof(color)) + sizeof(*count);
    }

    cudaError_t render(uchar3* pixels, RenderSettings settings, const Camera& camera,
                       SceneView scene, BvhView bvh) const {
        const auto samples = samples_in(settings);
        if (samples == 0 || samples > capacity) {
            return cudaErrorInvalidValue;
        }

        auto status = cudaMemset(count, 0, sizeof(*count));
        if (status != cudaSuccess) return status;

        using namespace compaction_detail;
        const auto sample_count = static_cast<unsigned int>(samples);
        auto* active = first_queue;
        auto* next = second_queue;
        start_paths<<<blocks_for(sample_count), block_size>>>(
            contributions, sample_count, settings, camera, scene, bvh, active, count);

        while (true) {
            status = cudaGetLastError();
            if (status != cudaSuccess) return status;
            unsigned int active_count = 0;
            status = cudaMemcpy(&active_count, count, sizeof(active_count), cudaMemcpyDeviceToHost);
            if (status != cudaSuccess) return status;
            if (active_count == 0) break;

            status = cudaMemset(count, 0, sizeof(*count));
            if (status != cudaSuccess) return status;
            advance_queue<<<blocks_for(active_count), block_size>>>(
                contributions, active, active_count, scene, bvh, next, count);
            std::swap(active, next);
        }

        const auto pixel_count = static_cast<unsigned int>(settings.width * settings.height);
        resolve_samples<<<blocks_for(pixel_count), block_size>>>(pixels, contributions, settings);
        return cudaGetLastError();
    }

private:
    static std::size_t samples_in(RenderSettings settings) {
        if (settings.width <= 0 || settings.height <= 0 || settings.samples_per_pixel <= 0) {
            return 0;
        }
        const auto pixels = static_cast<std::size_t>(settings.width) * settings.height;
        const auto samples_per_pixel = static_cast<std::size_t>(settings.samples_per_pixel);
        if (pixels > std::numeric_limits<int>::max() ||
            samples_per_pixel > std::numeric_limits<unsigned int>::max() / pixels) {
            return 0;
        }
        return pixels * samples_per_pixel;
    }

    compaction_detail::QueuedPath* first_queue = nullptr;
    compaction_detail::QueuedPath* second_queue = nullptr;
    color* contributions = nullptr;
    unsigned int* count = nullptr;
    std::size_t capacity = 0;
};

#endif
