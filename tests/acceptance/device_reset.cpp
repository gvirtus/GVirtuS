/**
 * Large copies before and after everything that a process had on the GPU is released, with both functions that do it.
 * The blocks that the server uses for copies go with the rest. GPU-BLAST does this for each part of its database.
 * Prints "ok", or the first error. Build: nvcc -cudart shared device_reset.cpp
 */
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

static bool failed(cudaError_t error, const char *what) {
    if (error != cudaSuccess) printf("%s: %s\n", what, cudaGetErrorName(error));
    return error != cudaSuccess;
}
#define CALL(call) \
    if (failed(call, #call)) return 1

int main() {
    const size_t sizes[] = {1000, 1000000, 50000000, 130000000};
    for (int round = 0; round < 6; round++) {
        for (const size_t size : sizes) {
            std::vector<char> from(size), back(size);
            for (size_t i = 0; i < size; i++) from[i] = static_cast<char>(i * 31 + i / 1021 + round);
            void *device;
            CALL(cudaMalloc(&device, size));
            CALL(cudaMemcpy(device, from.data(), size, cudaMemcpyHostToDevice));
            CALL(cudaMemcpy(back.data(), device, size, cudaMemcpyDeviceToHost));
            if (from != back) return printf("round %d, %zu bytes: wrong content\n", round, size), 1;
            if (round % 3 == 0) CALL(cudaFree(device));  // otherwise it goes with the rest
        }
        CALL(round % 2 == 0 ? cudaThreadExit() : cudaDeviceReset());
    }
    puts("ok");
}
