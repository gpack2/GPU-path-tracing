#include <stdio.h>
#include <cuda_runtime.h>

__global__ void pathtrace() {
    printf("Hello from block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

int main() {
    pathtrace<<<2, 4>>>();
    return 0;
}