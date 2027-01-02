// Copies of the driver that do not say the direction, between memory of the device and pinned memory that the device
// has already used: the libraries of MPI do them, with a pool of registered buffers. Several threads at the same time.
// The output must be that of the native execution.
//
//     g++ -O1 mapped_copies.cpp -I$CUDA/include -L$CUDA/lib64 -lcuda -lpthread -o mapped_copies
#include <cuda.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static std::atomic<unsigned long> errors{0};
#define CHECK(call)                                                          \
    do {                                                                     \
        const CUresult error = call;                                         \
        if (error != CUDA_SUCCESS) {                                         \
            printf("line %d: error %d\n", __LINE__, static_cast<int>(error)); \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

static CUdeviceptr unified(void *host) { return reinterpret_cast<CUdeviceptr>(host); }
static void compare(int line, const unsigned char *data, int value, size_t size) {
    unsigned long wrong = 0;
    for (size_t i = 0; i < size; i++) wrong += data[i] != static_cast<unsigned char>(value);
    if (wrong > 0 && errors.fetch_add(wrong) == 0) printf("line %d: the first of the errors\n", line);
}

static void copies(CUcontext context, int id, bool registered, size_t size) {
    CHECK(cuCtxSetCurrent(context));
    void *host;
    if (registered) {
        if (posix_memalign(&host, 4096, size) != 0) exit(1);
        CHECK(cuMemHostRegister(host, size, 0));
    } else {
        CHECK(cuMemAllocHost(&host, size));
    }
    auto *const bytes = static_cast<unsigned char *>(host);
    CUdeviceptr seen, memory;
    CUstream stream;
    CUevent event;
    CHECK(cuStreamCreate(&stream, 0));
    CHECK(cuEventCreate(&event, 0));
    CHECK(cuMemAlloc(&memory, size));
    CUdeviceptr base = 0;
    size_t length = 0;
    CHECK(cuMemGetAddressRange(&base, &length, unified(host)));
    errors += base != unified(host) || length < size;
    CUmemGenericAllocationHandle handle;
    errors += cuMemRetainAllocationHandle(&handle, host) != CUDA_ERROR_INVALID_VALUE;
    CHECK(cuMemHostGetDevicePointer(&seen, host, 0));
    CHECK(cuMemsetD8Async(seen, 1 + id, size, stream));
    CHECK(cuStreamSynchronize(stream));
    compare(__LINE__, bytes, 1 + id, size);
    for (int round = 0; round < 20; round++) {
        const int value = 7 * round + id;
        memset(bytes, value, size);
        CHECK(cuMemcpyAsync(memory, unified(host), size, stream));  // up
        CHECK(cuStreamSynchronize(stream));
        memset(bytes, 255, size);
        CHECK(cuMemcpyAsync(unified(host), memory, size, stream));  // and down again
        CHECK(cuEventRecord(event, stream));
        while (cuEventQuery(event) == CUDA_ERROR_NOT_READY) {
        }
        compare(__LINE__, bytes, value, size);
        CHECK(cuMemsetD8(memory, value + 1, size));
        CHECK(cuMemcpy(unified(host), memory, size));
        compare(__LINE__, bytes, value + 1, size);
        CHECK(cuMemsetD8(seen, value + 3, size));
        compare(__LINE__, bytes, value + 3, size);
        memset(bytes, value + 2, size);
        CHECK(cuMemcpy(memory, unified(host), size));
        std::vector<unsigned char> back(size);
        CHECK(cuMemcpyDtoH(back.data(), memory, size));
        compare(__LINE__, back.data(), value + 2, size);
    }
    CHECK(cuMemFree(memory));
    CHECK(cuEventDestroy(event));
    CHECK(cuStreamDestroy(stream));
    if (registered) {
        CHECK(cuMemHostUnregister(host));
        free(host);
    } else {
        CHECK(cuMemFreeHost(host));
    }
}

int main() {
    alarm(100);
    CUdevice device;
    CUcontext context;
    CHECK(cuInit(0));
    CHECK(cuDeviceGet(&device, 0));
    CHECK(cuCtxCreate(&context, 0, device));
    for (size_t size : {size_t{100}, size_t{100000}, size_t{524288}, size_t{3} << 20}) {
        for (bool registered : {false, true}) {
            std::vector<std::thread> threads;
            for (int id = 0; id < 4; id++) threads.emplace_back(copies, context, id, registered, size);
            for (auto &t : threads) t.join();
            printf("%s, %zu bytes: %lu errors\n", registered ? "registered" : "allocated", size, errors.load());
        }
    }
    CHECK(cuCtxDestroy(context));
    return errors != 0;
}
