/**
 * Kernels, copies and pinned memory: every check must be right at once, without waiting for the device more than here.
 *
 * A kernel must receive the numbers and the addresses that the program passes. An address of pinned memory is valid
 * for kernels as it is, and nothing tells it from a number with the same value: POT3D has a stride of 42279071, which
 * sometimes was also an address of its heap that the MPI library had registered. The output is the same natively.
 *
 *   nvcc -std=c++17 -o kernel_numbers kernel_numbers.cu -lcuda        and with -no-pie, as many programs are
 */
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Both {
    std::uint64_t number;
    int *pointer;
    int a, b;
};
__global__ void echo(std::uint64_t number, std::uint64_t *out) { *out = number; }
__global__ void structure(Both both, std::uint64_t *out) {
    out[0] = both.number;
    out[1] = *both.pointer;
    out[2] = both.a, out[3] = both.b;
    both.pointer[1] = 77;
}
__global__ void increment(int *data, int n) {
    for (int i = 0; i < n; i++) data[i]++;
}

static int failures = 0;
static void check(const char *block, const char *what, bool good) {
    printf("%-28s %-44s %s\n", block, what, good ? "ok" : "WRONG");
    if (!good) failures++;
}
static void must(cudaError_t error, const char *what) {
    if (error == cudaSuccess) return;
    printf("%s: %s\n", what, cudaGetErrorName(error));
    exit(2);
}

static void launch_packed(std::uint64_t number, std::uint64_t *out) {  // as the runtime of OpenACC does
    cudaFunction_t function;
    must(cudaGetFuncBySymbol(&function, reinterpret_cast<const void *>(echo)), "cudaGetFuncBySymbol");
    std::uint64_t arguments[2] = {number, reinterpret_cast<std::uint64_t>(out)};
    size_t size = sizeof(arguments);
    void *extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, arguments, CU_LAUNCH_PARAM_BUFFER_SIZE, &size,
                     CU_LAUNCH_PARAM_END};
    if (cuLaunchKernel(function, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, extra) != CUDA_SUCCESS) failures++;
}

/** The block has at least 64 integers. */
static void use(const char *name, int *block, size_t count, std::uint64_t *device) {
    std::uint64_t result[4];
    for (size_t i = 0; i < count; i++) block[i] = static_cast<int>(i);
    const auto inside = reinterpret_cast<std::uint64_t>(block) + 13;  // no address of an integer

    echo<<<1, 1>>>(inside, device);
    must(cudaMemcpy(result, device, 8, cudaMemcpyDeviceToHost), "copy");
    check(name, "number, first use", result[0] == inside);
    launch_packed(inside + 1, device);
    must(cudaMemcpy(result, device, 8, cudaMemcpyDeviceToHost), "copy");
    check(name, "number, packed by the program", result[0] == inside + 1);

    increment<<<1, 1>>>(block + 1, 62);
    must(cudaDeviceSynchronize(), "synchronize");
    check(name, "pointer", block[0] == 0 && block[1] == 2 && block[62] == 63 && block[63] == 63);
    echo<<<1, 1>>>(inside, device);
    must(cudaMemcpy(result, device, 8, cudaMemcpyDeviceToHost), "copy");
    check(name, "number, after the use as a pointer", result[0] == inside);

    block[8] = 1234;
    structure<<<1, 1>>>(Both{inside, block + 8, 5, 6}, device);
    must(cudaMemcpy(result, device, 32, cudaMemcpyDeviceToHost), "copy");
    check(name, "number and pointer in a structure",
          result[0] == inside && result[1] == 1234 && result[2] == 5 && result[3] == 6 && block[9] == 77);

    must(cudaDeviceSynchronize(), "synchronize");
    void *alias = nullptr;
    must(cudaHostGetDevicePointer(&alias, block, 0), "cudaHostGetDevicePointer");
    increment<<<1, 1>>>(static_cast<int *>(alias), 1);
    must(cudaDeviceSynchronize(), "synchronize");
    check(name, "address given by cudaHostGetDevicePointer", block[0] == 1);
    must(cudaMemcpy(device + 8, alias, 64, cudaMemcpyDefault), "copy");
    must(cudaMemcpy(block + 32, device + 8, 64, cudaMemcpyDefault), "copy");
    check(name, "copies from and to it", memcmp(block, block + 32, 64) == 0);
    must(cudaMemset(block + 32, 1, 64), "cudaMemset");
    check(name, "cudaMemset", block[31] == 32 && block[32] == 0x01010101 && block[48] == 49);
    must(cudaMemcpy2D(block + 32, 32, device + 8, 16, 16, 2, cudaMemcpyDeviceToDevice), "cudaMemcpy2D");
    check(name, "cudaMemcpy2D", block[32] == block[0] && block[36] == 0x01010101 && block[40] == block[4]);
    const auto address = reinterpret_cast<CUdeviceptr>(block);
    if (cuMemsetD32(address + 160, 5, 4) != CUDA_SUCCESS) failures++;
    check(name, "cuMemsetD32", block[40] == 5 && block[43] == 5 && block[44] == 0x01010101);
    if (cuMemcpy(address + 128, reinterpret_cast<CUdeviceptr>(device + 8), 64) != CUDA_SUCCESS) failures++;
    check(name, "cuMemcpy", memcmp(block, block + 32, 64) == 0);
}

int main() {
    std::uint64_t *device;
    must(cudaMalloc(reinterpret_cast<void **>(&device), 4096), "cudaMalloc");

    int *pinned;
    must(cudaMallocHost(reinterpret_cast<void **>(&pinned), 1 << 20), "cudaMallocHost");
    use("cudaMallocHost", pinned, 1 << 18, device);

    // In the heap, two blocks that have a page in common, and data of malloc around them.
    std::vector<int *> parts;
    for (int i = 0; i < 4; i++) parts.push_back(static_cast<int *>(malloc(10000)));
    must(cudaHostRegister(parts[1], 10000, 0), "cudaHostRegister");
    use("registered, in the heap", parts[1], 2500, device);
    must(cudaHostRegister(parts[2], 10000, 0), "cudaHostRegister");
    use("registered, its neighbour", parts[2], 2500, device);
    use("the first one again", parts[1], 2500, device);

    for (int round = 0; round < 3; round++) {
        must(cudaHostUnregister(parts[1]), "cudaHostUnregister");
        must(cudaHostRegister(parts[1], 10000, 0), "cudaHostRegister");
        use("registered again", parts[1], 2500, device);
    }
    must(cudaHostUnregister(parts[1]), "cudaHostUnregister");
    use("neighbour of a released one", parts[2], 2500, device);
    must(cudaHostUnregister(parts[2]), "cudaHostUnregister");
    for (int *part : parts) free(part);

    must(cudaFreeHost(pinned), "cudaFreeHost");
    must(cudaMallocHost(reinterpret_cast<void **>(&pinned), 1 << 20), "cudaMallocHost");
    use("cudaMallocHost again", pinned, 1 << 18, device);

    must(cudaDeviceReset(), "cudaDeviceReset");
    must(cudaMalloc(reinterpret_cast<void **>(&device), 4096), "cudaMalloc");
    must(cudaMallocHost(reinterpret_cast<void **>(&pinned), 1 << 20), "cudaMallocHost");
    use("after cudaDeviceReset", pinned, 1 << 18, device);
    printf("%d wrong\n", failures);
    return failures != 0;
}
