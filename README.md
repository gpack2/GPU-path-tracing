# CUDA Path Tracer

![Two mirrored spheres surrounded by a field of smaller, colorful spheres](assets/final-report/gpu-dense-gallery.png)

A C++ and CUDA renderer that traces light as it bounces between diffuse and mirrored spheres. I built it for Carnegie Mellon's 15-418 parallel computing course to study how scene geometry and ray scheduling affect GPU performance.

[Final report (HTML)](https://gpack2.github.io/GPU-path-tracing/) · [Final report (PDF)](https://gpack2.github.io/GPU-path-tracing/final-report.pdf)

## How it works

- **One thread per pixel.** The default CUDA kernel generates camera rays, traces their bounces, and averages the samples for one pixel. [Render kernel](src/cuda/render.cuh)
- **Skip groups of spheres.** The CPU builds a bounding volume hierarchy (BVH) and uploads it as a flat array. When a ray misses a bounding box, the GPU jumps past the entire subtree without a traversal stack. [BVH builder](src/cuda/bvh_builder.h) · [GPU traversal](src/cuda/bvh.cuh)
- **Keep surviving rays together.** In compacted mode, each GPU thread starts with one sample. After two ray segments, threads pack the unfinished paths into a queue so the next kernel processes only rays that still have work. [Compaction kernels](src/cuda/compaction.cuh)

## Build and run

Run these commands from the repository root. Both renderers write a PPM image to standard output.

### CUDA gallery

Requires an NVIDIA GPU, the CUDA Toolkit (`nvcc`), and a compatible C++ host compiler. The command targets the RTX 2080. Adjust `-arch` for your GPU.

```sh
mkdir -p build
nvcc -O3 -std=c++17 -arch=sm_75 src/main.cu -o build/path-tracer
./build/path-tracer --gallery --compacted > build/gallery.ppm
```

Omit `--compacted` to use the one-thread-per-pixel kernel. Add `--brute-force` to test every sphere. To render an animation, `--orbit N` writes a sequence of `N` binary PPM frames around the gallery's mirror sphere (`N` ≥ 2).

### CPU renderer

With CMake 3.16+ and a C++20 compiler, you can render the standalone CPU scene, which includes glass spheres and depth of field.

```sh
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpu
./build/cpu/GPU-path-tracing > build/cpu/spheres.ppm
```
